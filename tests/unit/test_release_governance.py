"""Unit tests for CI workflow, branch protection config, and release governance verification."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
BRANCH_RULESET_CONFIG = REPO_ROOT / ".github" / "branch-protection-main.json"
TAG_RULESET_CONFIG = REPO_ROOT / ".github" / "tag-protection-release.json"
RELEASE_DOC = REPO_ROOT / "RELEASE.md"
RELEASE_VERIFY_SCRIPT = REPO_ROOT / "scripts" / "release_verify.py"


def _load_release_verify():
    if "release_verify" in sys.modules:
        return sys.modules["release_verify"]
    spec = importlib.util.spec_from_file_location("release_verify", RELEASE_VERIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["release_verify"] = mod
    spec.loader.exec_module(mod)
    return mod


def _basic_yaml_sanity_check(text: str) -> None:
    """Validate workflow YAML structurally without requiring third-party PyYAML."""
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        assert isinstance(loaded, dict)
        return
    except ImportError:
        pass

    lines = text.splitlines()
    for idx, line in enumerate(lines, start=1):
        if "\t" in line:
            raise AssertionError(f"Tab indentation detected in YAML line {idx}: {line!r}")
    top_keys = [line.split(":", 1)[0] for line in lines if re.match(r"^[A-Za-z0-9_-]+\s*:", line)]
    for required in ("name", "on", "permissions", "concurrency", "jobs"):
        if required not in top_keys:
            raise AssertionError(f"Missing top-level YAML key '{required}'. Found: {top_keys}")


class TestWorkflowAndGovernanceConfigs(unittest.TestCase):
    """Validate CI workflow, release workflow, branch ruleset JSON, and RELEASE.md."""

    def test_ci_workflow_security_pinning_and_gate(self) -> None:
        text = CI_WORKFLOW.read_text(encoding="utf-8")
        _basic_yaml_sanity_check(text)

        # Must preserve PR and push to main triggers and 4 Python versions
        for ver in ('"3.10"', '"3.11"', '"3.12"', '"3.13"'):
            self.assertIn(ver, text)
        self.assertIn("permissions:\n  contents: read", text)
        self.assertIn("concurrency:", text)

        # Every uses: must pin to a full 40-char commit SHA
        uses_targets = re.findall(r"uses:\s*([^\s#]+)", text)
        self.assertGreaterEqual(len(uses_targets), 3)
        for ref in uses_targets:
            self.assertRegex(
                ref,
                r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$",
                f"Unpinned GitHub Action reference in ci.yml: {ref}",
            )

        # Pinned external ai-evaluation commit SHA & immutability check
        self.assertIn('AI_EVALUATION_COMMIT: "69fdf14e9dad7806f4643eaa37cd58b1addd58b6"', text)
        self.assertIn("git -C ../ai-evaluation checkout --detach", text)
        self.assertIn("test_repair_adversarial.py", text)
        self.assertIn("scripts/package_skill.py", text)
        self.assertIn("--fail-under", text)
        self.assertIn("name: CI Quality Gate", text)

    def test_ci_aggregate_gate_fails_on_non_success_matrix_results(self) -> None:
        """Execute ci-gate logic directly against success, failure, cancelled, and skipped outcomes."""
        text = CI_WORKFLOW.read_text(encoding="utf-8")
        gate_section = text.split("ci-gate:", 1)[1]
        self.assertIn("needs: [test]", gate_section)
        self.assertIn("if: always()", gate_section)
        run_block = gate_section.split("run: |", 1)[1]

        for outcome, expected_rc in (
            ("success", 0),
            ("failure", 1),
            ("cancelled", 1),
            ("skipped", 1),
        ):
            rendered_script = run_block.replace("${{ needs.test.result }}", outcome)
            # Strip common YAML step indentation cleanly
            script_lines = [
                line[10:] if line.startswith(" " * 10) else line
                for line in rendered_script.splitlines()
            ]
            proc = subprocess.run(
                ["bash", "-c", "\n".join(script_lines)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                expected_rc,
                f"CI Quality Gate returned {proc.returncode} for matrix result '{outcome}': {proc.stdout} {proc.stderr}",
            )

    def test_release_workflow_security_validation_and_no_auto_external_publish(self) -> None:
        text = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        _basic_yaml_sanity_check(text)

        self.assertIn('tags:\n      - "v*"', text)
        self.assertIn("permissions:\n  contents: read", text)
        self.assertIn("concurrency:", text)
        self.assertIn("cancel-in-progress: false", text)
        self.assertIn("fetch-depth: 0", text)
        self.assertIn("git fetch origin main:refs/remotes/origin/main", text)
        self.assertIn('--tag-ref "${GITHUB_REF}"', text)

        # Ensure validate-and-build remains strictly read-only while only publish-github-release elevates write
        build_job, publish_job = text.split("publish-github-release:", 1)
        self.assertNotIn("contents: write", build_job)
        self.assertIn("permissions:\n      contents: write", publish_job)

        uses_targets = re.findall(r"uses:\s*([^\s#]+)", text)
        self.assertGreaterEqual(len(uses_targets), 4)
        for ref in uses_targets:
            self.assertRegex(
                ref,
                r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$",
                f"Unpinned GitHub Action reference in release.yml: {ref}",
            )

        self.assertIn("scripts/release_verify.py verify-tag", text)
        self.assertIn("scripts/release_verify.py build-artifacts", text)
        self.assertIn("sha256sum -c SHA256SUMS.txt", text)
        self.assertIn("gh release create", text)

        # Must never auto-publish to PyPI or Agensi.io
        lower = text.lower()
        self.assertNotIn("twine upload", lower)
        self.assertNotIn("pypi.org/legacy", lower)
        self.assertNotIn("agensi.io/api", lower)

    def test_branch_protection_ruleset_config(self) -> None:
        data = json.loads(BRANCH_RULESET_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(data["target"], "branch")
        self.assertEqual(data["enforcement"], "active")
        self.assertEqual(data["bypass_actors"], [])
        self.assertIn("refs/heads/main", data["conditions"]["ref_name"]["include"])

        rules_by_type = {r["type"]: r for r in data["rules"]}
        self.assertIn("deletion", rules_by_type)
        self.assertIn("non_fast_forward", rules_by_type)
        pr_params = rules_by_type["pull_request"]["parameters"]
        self.assertEqual(pr_params["required_approving_review_count"], 0)
        self.assertTrue(pr_params["required_review_thread_resolution"])
        status_params = rules_by_type["required_status_checks"]["parameters"]
        self.assertTrue(status_params["strict_required_status_checks_policy"])
        contexts = [c["context"] for c in status_params["required_status_checks"]]
        self.assertEqual(contexts, ["CI Quality Gate"])

    def test_release_tag_protection_ruleset_config(self) -> None:
        data = json.loads(TAG_RULESET_CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(data["target"], "tag")
        self.assertEqual(data["enforcement"], "active")
        self.assertEqual(data["bypass_actors"], [])
        self.assertIn("refs/tags/v*", data["conditions"]["ref_name"]["include"])

        rule_types = {r["type"] for r in data["rules"]}
        self.assertIn("update", rule_types)
        self.assertIn("deletion", rule_types)
        self.assertIn("non_fast_forward", rule_types)
        self.assertNotIn("creation", rule_types)

    def test_release_documentation_covers_required_policies(self) -> None:
        doc = RELEASE_DOC.read_text(encoding="utf-8")
        for needle in (
            "v0.2.0",
            "CI Quality Gate",
            "Semantic Versioning",
            "Rollback",
            "PyPI",
            "Agensi.io",
            "required_approving_review_count",
            "tag-protection-release.json",
        ):
            self.assertIn(needle, doc)


class TestReleaseVerificationScript(unittest.TestCase):
    """Test SemVer checks, version matching, ancestry checks, and artifact checksums."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rv = _load_release_verify()

    def test_semver_tag_validation(self) -> None:
        self.assertEqual(self.rv.parse_semver_tag("v0.2.0"), "0.2.0")
        self.assertEqual(self.rv.parse_semver_tag("v1.12.3"), "1.12.3")
        self.assertEqual(self.rv.parse_semver_tag("v1.0.0-rc.1"), "1.0.0-rc.1")

        for bad in ("0.2.0", "v02.0.0", "v0.2", "v1.0.0+build1", "release-0.2.0", ""):
            with self.assertRaises(ValueError, msg=f"Should reject tag: {bad}"):
                self.rv.parse_semver_tag(bad)

    def test_live_repo_version_consistency(self) -> None:
        current_ver = self.rv.read_pyproject_version(REPO_ROOT)
        res = self.rv.verify_version_consistency(f"v{current_ver}", REPO_ROOT)
        self.assertEqual(res["expected"], current_ver)
        self.assertEqual(res["pyproject"], current_ver)
        self.assertEqual(res["init"], current_ver)
        self.assertEqual(res["cli"], current_ver)

    def test_version_consistency_rejects_mismatch(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self.rv.verify_version_consistency("v0.2.1", REPO_ROOT)
        self.assertIn("mismatches", str(ctx.exception))

    def test_tag_reachability_on_main_vs_unmerged_branch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            env_git = {
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }

            def _git(*args):
                import os

                merged_env = dict(os.environ)
                merged_env.update(env_git)
                return subprocess.run(
                    ["git", *args],
                    cwd=str(repo),
                    env=merged_env,
                    capture_output=True,
                    text=True,
                    check=True,
                )

            _git("init", "-b", "main")
            (repo / "README.md").write_text("v1\n", encoding="utf-8")
            _git("add", "README.md")
            _git("commit", "-m", "initial on main")
            _git("tag", "-a", "v0.2.0", "-m", "release on main")

            # Merged tag on main passes
            tag_sha, main_sha = self.rv.verify_tag_reachability(
                repo, tag_ref="v0.2.0", main_ref="main"
            )
            self.assertEqual(tag_sha, main_sha)

            # Unmerged side branch tag fails
            _git("checkout", "-b", "side-feature")
            (repo / "side.txt").write_text("unmerged\n", encoding="utf-8")
            _git("add", "side.txt")
            _git("commit", "-m", "unmerged feature")
            _git("tag", "-a", "v0.2.1", "-m", "bad unmerged tag")

            with self.assertRaises(RuntimeError) as ctx:
                self.rv.verify_tag_reachability(repo, tag_ref="v0.2.1", main_ref="main")
            self.assertIn("NOT reachable from main", str(ctx.exception))

    def test_build_release_artifacts_checksums_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "artifacts"
            notes_path = Path(tmp) / "RELEASE_NOTES.md"

            def _fake_subprocess_run(cmd, **kwargs):
                if len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "build":
                    target_out = Path(cmd[cmd.index("--outdir") + 1])
                    target_out.mkdir(parents=True, exist_ok=True)
                    (target_out / "codebase_assistant-0.2.0-py3-none-any.whl").write_bytes(
                        b"wheel-bytes"
                    )
                    (target_out / "codebase_assistant-0.2.0.tar.gz").write_bytes(b"sdist-bytes")
                    return subprocess.CompletedProcess(cmd, 0, stdout="Built ok", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="41888989\n", stderr="")

            with patch.object(self.rv.subprocess, "run", side_effect=_fake_subprocess_run):
                sums = self.rv.build_release_artifacts(
                    tag="v0.2.0",
                    repo_root=REPO_ROOT,
                    output_dir=out_dir,
                    notes_file=notes_path,
                )

            self.assertIn("repository-qa.zip", sums)
            self.assertIn("codebase_assistant-0.2.0-py3-none-any.whl", sums)
            self.assertIn("codebase_assistant-0.2.0.tar.gz", sums)

            manifest = out_dir / "SHA256SUMS.txt"
            self.assertTrue(manifest.is_file())
            verified = self.rv.verify_checksum_manifest(manifest)
            self.assertEqual(verified, sums)

            notes_text = notes_path.read_text(encoding="utf-8")
            self.assertIn("Release v0.2.0", notes_text)
            self.assertIn(sums["repository-qa.zip"], notes_text)

            # Corrupting an artifact must fail checksum verification
            (out_dir / "repository-qa.zip").write_bytes(b"corrupted")
            with self.assertRaises(ValueError) as ctx:
                self.rv.verify_checksum_manifest(manifest)
            self.assertIn("Checksum mismatch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
