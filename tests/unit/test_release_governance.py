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
        self.assertIn("scripts/release_verify.py publish-release", text)
        self.assertNotIn("--clobber", text)
        self.assertNotIn("--clobber", RELEASE_VERIFY_SCRIPT.read_text(encoding="utf-8"))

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
            self.rv.verify_version_consistency("v99.99.99", REPO_ROOT)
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


class _FakeGitHubReleaseBackend:
    """In-memory state machine simulating `gh release` CLI subcommands cleanly."""

    def __init__(self) -> None:
        self.release: dict | None = None
        self.remote_assets: dict[str, bytes] = {}
        self.duplicate_asset_names: list[str] = []
        self.commands: list[list[str]] = []
        self.fail_on_view: str | None = None
        self.fail_on_edit: str | None = None
        self.fail_upload_after_count: int | None = None
        self._upload_calls = 0

    def handle_subprocess(self, cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        self.commands.append(list(cmd))
        # Guard: --clobber and release delete must NEVER be invoked
        assert "--clobber" not in cmd, f"Forbidden --clobber in gh command: {cmd}"
        assert cmd[:3] != ["gh", "release", "delete"], f"Forbidden release delete: {cmd}"

        if cmd[:3] == ["gh", "release", "view"]:
            if self.fail_on_view:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=self.fail_on_view)
            if self.release is None:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="release not found")
            asset_names = list(self.remote_assets.keys()) + list(self.duplicate_asset_names)
            payload = {
                "tagName": self.release["tagName"],
                "isDraft": self.release["isDraft"],
                "isPrerelease": self.release["isPrerelease"],
                "name": self.release["name"],
                "url": self.release["url"],
                "assets": [{"name": n} for n in asset_names],
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

        if cmd[:3] == ["gh", "release", "download"]:
            pattern = cmd[cmd.index("-p") + 1]
            out_file = Path(cmd[cmd.index("-O") + 1])
            if pattern not in self.remote_assets:
                return subprocess.CompletedProcess(
                    cmd, 1, stdout="", stderr=f"asset '{pattern}' not found"
                )
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(self.remote_assets[pattern])
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        if cmd[:3] == ["gh", "release", "create"]:
            tag = cmd[3]
            skip_next = False
            files: list[Path] = []
            for arg in cmd[4:]:
                if skip_next:
                    skip_next = False
                    continue
                if arg in ("--title", "--notes-file", "--notes"):
                    skip_next = True
                    continue
                if arg.startswith("-"):
                    continue
                candidate = Path(arg)
                if candidate.is_file():
                    files.append(candidate)
            self.release = {
                "tagName": tag,
                "isDraft": "--draft" in cmd,
                "isPrerelease": "--prerelease" in cmd,
                "name": f"Release {tag}",
                "url": f"https://github.com/phaniranjan/codebase-assistant/releases/tag/{tag}",
            }
            for f in files:
                self.remote_assets[f.name] = f.read_bytes()
            return subprocess.CompletedProcess(cmd, 0, stdout=self.release["url"], stderr="")

        if cmd[:3] == ["gh", "release", "upload"]:
            self._upload_calls += 1
            files = [Path(a) for a in cmd[4:] if not a.startswith("-")]
            for idx, f in enumerate(files):
                if self.fail_upload_after_count is not None and idx >= self.fail_upload_after_count:
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout="", stderr="HTTP 502 Bad Gateway during upload"
                    )
                assert (
                    f.name not in self.remote_assets
                ), f"Attempted overwrite of existing asset '{f.name}'"
                self.remote_assets[f.name] = f.read_bytes()
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        if cmd[:3] == ["gh", "release", "edit"]:
            assert self.release is not None
            if self.fail_on_edit:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=self.fail_on_edit)
            if "--draft=false" in cmd:
                self.release["isDraft"] = False
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        raise AssertionError(f"Unexpected command invoked in test: {cmd}")


class TestReleasePublicationRecovery(unittest.TestCase):
    """TDD suite verifying idempotent preflight, asset checksum recovery, and safety invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rv = _load_release_verify()

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.artifacts_dir = self.root / "artifacts"
        self.artifacts_dir.mkdir()
        self.notes_file = self.root / "RELEASE_NOTES.md"
        self.notes_file.write_text("## Release v0.3.0\n", encoding="utf-8")

        self.wheel = self.artifacts_dir / "codebase_assistant-0.3.0-py3-none-any.whl"
        self.sdist = self.artifacts_dir / "codebase_assistant-0.3.0.tar.gz"
        self.zip_pkg = self.artifacts_dir / "repository-qa.zip"
        self.wheel.write_bytes(b"wheel-content-v030")
        self.sdist.write_bytes(b"sdist-content-v030")
        self.zip_pkg.write_bytes(b"skill-zip-content-v030")

        self.sums_file = self.artifacts_dir / "SHA256SUMS.txt"
        self.rv.write_checksum_manifest([self.wheel, self.sdist, self.zip_pkg], self.sums_file)

        self.backend = _FakeGitHubReleaseBackend()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _run_publish(self, tag: str = "v0.3.0") -> dict:
        with patch.object(self.rv.subprocess, "run", side_effect=self.backend.handle_subprocess):
            return self.rv.publish_or_recover_release(
                tag=tag,
                artifacts_dir=self.artifacts_dir,
                notes_file=self.notes_file,
            )

    def test_1_no_existing_release_creates_draft_verifies_then_publishes(self) -> None:
        result = self._run_publish()
        self.assertEqual(result["status"], "created")
        self.assertIsNotNone(self.backend.release)
        assert self.backend.release is not None
        self.assertFalse(self.backend.release["isDraft"])
        self.assertEqual(
            set(self.backend.remote_assets.keys()),
            {self.wheel.name, self.sdist.name, self.zip_pkg.name, "SHA256SUMS.txt"},
        )
        create_cmds = [c for c in self.backend.commands if c[:3] == ["gh", "release", "create"]]
        self.assertEqual(len(create_cmds), 1)
        self.assertIn("--draft", create_cmds[0])
        self.assertIn("--verify-tag", create_cmds[0])

        # Publish step (--draft=false) must happen strictly AFTER upload, re-fetch view, and download verification
        cmd_prefixes = [c[:3] for c in self.backend.commands]
        idx_create = cmd_prefixes.index(["gh", "release", "create"])
        idx_upload = cmd_prefixes.index(["gh", "release", "upload"])
        idx_last_download = (
            len(cmd_prefixes) - 1 - cmd_prefixes[::-1].index(["gh", "release", "download"])
        )
        idx_edit = cmd_prefixes.index(["gh", "release", "edit"])
        self.assertLess(idx_create, idx_upload)
        self.assertLess(idx_upload, idx_last_download)
        self.assertLess(idx_last_download, idx_edit)

    def test_2_existing_draft_with_no_assets_uploads_and_publishes(self) -> None:
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        result = self._run_publish()
        self.assertEqual(result["status"], "recovered_draft_published")
        self.assertFalse(self.backend.release["isDraft"])
        self.assertEqual(len(result["uploaded_assets"]), 4)
        self.assertEqual(result["verified_existing_assets"], [])

    def test_3_existing_draft_with_partial_matching_assets_uploads_only_missing(self) -> None:
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        self.backend.remote_assets[self.wheel.name] = self.wheel.read_bytes()
        self.backend.remote_assets[self.sdist.name] = self.sdist.read_bytes()

        result = self._run_publish()
        self.assertEqual(result["status"], "recovered_draft_published")
        self.assertEqual(
            sorted(result["verified_existing_assets"]),
            sorted([self.sdist.name, self.wheel.name]),
        )
        self.assertEqual(sorted(result["uploaded_assets"]), ["SHA256SUMS.txt", self.zip_pkg.name])
        upload_cmds = [c for c in self.backend.commands if c[:3] == ["gh", "release", "upload"]]
        self.assertEqual(len(upload_cmds), 1)
        uploaded_basenames = {
            Path(arg).name for arg in upload_cmds[0][4:] if not arg.startswith("-")
        }
        self.assertEqual(uploaded_basenames, {"SHA256SUMS.txt", self.zip_pkg.name})
        self.assertFalse(self.backend.release["isDraft"])

    def test_4_existing_published_release_with_matching_assets_no_mutation(self) -> None:
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": False,
            "isPrerelease": False,
            "name": "Existing Title",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        for p in (self.wheel, self.sdist, self.zip_pkg, self.sums_file):
            self.backend.remote_assets[p.name] = p.read_bytes()

        result = self._run_publish()
        self.assertEqual(result["status"], "already_published_verified")
        self.assertEqual(result["uploaded_assets"], [])
        mutating = [
            c
            for c in self.backend.commands
            if c[:3]
            in (["gh", "release", "create"], ["gh", "release", "upload"], ["gh", "release", "edit"])
        ]
        self.assertEqual(mutating, [])
        self.assertEqual(self.backend.release["name"], "Existing Title")

    def test_5_matching_checksum_verified_and_skipped(self) -> None:
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        self.backend.remote_assets[self.zip_pkg.name] = self.zip_pkg.read_bytes()
        result = self._run_publish()
        self.assertEqual(result["verified_existing_assets"], [self.zip_pkg.name])
        self.assertNotIn(self.zip_pkg.name, result["uploaded_assets"])

    def test_6_mismatching_checksum_fails_without_overwrite(self) -> None:
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        corrupted = b"corrupted-remote-zip"
        self.backend.remote_assets[self.zip_pkg.name] = corrupted

        with self.assertRaises(RuntimeError) as ctx:
            self._run_publish()
        self.assertIn("Checksum mismatch", str(ctx.exception))
        self.assertIn(self.zip_pkg.name, str(ctx.exception))
        # Remote asset must remain untouched (no automatic overwrite or delete)
        self.assertEqual(self.backend.remote_assets[self.zip_pkg.name], corrupted)
        mutating = [
            c
            for c in self.backend.commands
            if c[:3] in (["gh", "release", "upload"], ["gh", "release", "edit"])
        ]
        self.assertEqual(mutating, [])

    def test_7_missing_asset_upload_and_post_upload_verification(self) -> None:
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        for p in (self.wheel, self.sdist, self.zip_pkg):
            self.backend.remote_assets[p.name] = p.read_bytes()

        result = self._run_publish()
        self.assertEqual(result["uploaded_assets"], ["SHA256SUMS.txt"])
        view_cmds = [c for c in self.backend.commands if c[:3] == ["gh", "release", "view"]]
        # Preflight view + post-upload verification view
        self.assertGreaterEqual(len(view_cmds), 2)

    def test_8_unexpected_extra_or_duplicate_assets_fail(self) -> None:
        # Case A: extra unexpected asset
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        self.backend.remote_assets["unexpected-file.bin"] = b"rogue"
        with self.assertRaises(RuntimeError) as ctx:
            self._run_publish()
        self.assertIn("Unexpected extra", str(ctx.exception))

        # Case B: duplicate asset names
        self.backend = _FakeGitHubReleaseBackend()
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        self.backend.remote_assets[self.wheel.name] = self.wheel.read_bytes()
        self.backend.duplicate_asset_names.append(self.wheel.name)
        with self.assertRaises(RuntimeError) as ctx2:
            self._run_publish()
        self.assertIn("Duplicate", str(ctx2.exception))

    def test_9_incorrect_release_tag_metadata_fails(self) -> None:
        self.backend.release = {
            "tagName": "v9.9.9",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Wrong Tag",
            "url": "https://example.invalid/releases/v9.9.9",
        }
        with self.assertRaises(RuntimeError) as ctx:
            self._run_publish(tag="v0.3.0")
        self.assertIn("tag mismatch", str(ctx.exception).lower())

    def test_10_retry_after_simulated_partial_upload_succeeds(self) -> None:
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        # First attempt fails after uploading 2 assets
        self.backend.fail_upload_after_count = 2
        with self.assertRaises(RuntimeError) as ctx:
            self._run_publish()
        self.assertIn("upload", str(ctx.exception).lower())
        self.assertEqual(len(self.backend.remote_assets), 2)
        self.assertTrue(self.backend.release["isDraft"])

        # Clear transient failure and retry: must verify 2 uploaded assets, upload remaining 2, & publish
        self.backend.fail_upload_after_count = None
        retry_res = self._run_publish()
        self.assertEqual(retry_res["status"], "recovered_draft_published")
        self.assertEqual(len(retry_res["verified_existing_assets"]), 2)
        self.assertEqual(len(retry_res["uploaded_assets"]), 2)
        self.assertFalse(self.backend.release["isDraft"])

    def test_11_retry_after_completed_publication_is_idempotent(self) -> None:
        first = self._run_publish()
        self.assertEqual(first["status"], "created")
        cmd_count_after_first = len(self.backend.commands)

        second = self._run_publish()
        self.assertEqual(second["status"], "already_published_verified")
        later_cmds = self.backend.commands[cmd_count_after_first:]
        mutating = [
            c
            for c in later_cmds
            if c[:3]
            in (["gh", "release", "create"], ["gh", "release", "upload"], ["gh", "release", "edit"])
        ]
        self.assertEqual(mutating, [])

    def test_12_published_missing_assets_and_preflight_api_error_and_docs(self) -> None:
        # 12a. Existing published release missing assets must NOT silently mutate published release
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": False,
            "isPrerelease": False,
            "name": "Release v0.3.0",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        self.backend.remote_assets[self.wheel.name] = self.wheel.read_bytes()
        with self.assertRaises(RuntimeError) as ctx:
            self._run_publish()
        self.assertIn("published release", str(ctx.exception).lower())

        # 12b. Non-404 preflight CLI/network error must fail cleanly without creating a release
        self.backend = _FakeGitHubReleaseBackend()
        self.backend.fail_on_view = "HTTP 503 Service Unavailable"
        with self.assertRaises(RuntimeError) as ctx2:
            self._run_publish()
        self.assertIn("preflight", str(ctx2.exception).lower())

        # 12c. Ensure release workflow uses publish-release and never uses --clobber
        wf_text = RELEASE_WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("scripts/release_verify.py publish-release", wf_text)
        self.assertNotIn("--clobber", wf_text)

        # 12d. Ensure RELEASE.md documents full recovery guidance
        doc_text = RELEASE_DOC.read_text(encoding="utf-8")
        self.assertIn("GitHub Release Publication Failure and Recovery", doc_text)
        for topic in (
            "draft release",
            "partial asset upload",
            "checksum mismatch",
            "Safe Workflow Rerun",
        ):
            self.assertIn(topic.lower(), doc_text.lower())

    def test_13_initial_creation_partial_upload_leaves_draft_and_retry_recovers(self) -> None:
        # Initial attempt (no existing release) creates draft cleanly, then fails after 2 uploads
        self.backend.fail_upload_after_count = 2
        with self.assertRaises(RuntimeError) as ctx:
            self._run_publish()
        self.assertIn("Partial upload failure", str(ctx.exception))
        self.assertIsNotNone(self.backend.release)
        assert self.backend.release is not None
        self.assertTrue(self.backend.release["isDraft"])
        self.assertEqual(len(self.backend.remote_assets), 2)

        # Retry detects intact draft, verifies 2 uploaded checksums, uploads remaining 2, & publishes
        self.backend.fail_upload_after_count = None
        retry_res = self._run_publish()
        self.assertEqual(retry_res["status"], "recovered_draft_published")
        self.assertEqual(len(retry_res["verified_existing_assets"]), 2)
        self.assertEqual(len(retry_res["uploaded_assets"]), 2)
        self.assertFalse(self.backend.release["isDraft"])

    def test_14_failure_during_final_publish_retries_safely_without_reupload(self) -> None:
        # Initial attempt uploads all 4 assets cleanly, then fails on gh release edit --draft=false
        self.backend.fail_on_edit = "HTTP 502 finalizing release"
        with self.assertRaises(RuntimeError) as ctx:
            self._run_publish()
        self.assertIn("Failed to finalize draft release", str(ctx.exception))
        self.assertIsNotNone(self.backend.release)
        assert self.backend.release is not None
        self.assertTrue(self.backend.release["isDraft"])
        self.assertEqual(len(self.backend.remote_assets), 4)

        # Clear transient failure and retry: no re-uploads, verifies all 4 assets, publishes cleanly
        self.backend.fail_on_edit = None
        upload_count_before = self.backend._upload_calls
        retry_res = self._run_publish()
        self.assertEqual(retry_res["status"], "recovered_draft_published")
        self.assertEqual(len(retry_res["verified_existing_assets"]), 4)
        self.assertEqual(retry_res["uploaded_assets"], [])
        self.assertEqual(self.backend._upload_calls, upload_count_before)
        self.assertFalse(self.backend.release["isDraft"])

    def test_15_prerelease_flag_mismatch_rejected_and_prerelease_tag_accepted(self) -> None:
        # Stable tag v0.3.0 marked isPrerelease=True must fail validation
        self.backend.release = {
            "tagName": "v0.3.0",
            "isDraft": True,
            "isPrerelease": True,
            "name": "Wrong Prerelease Flag",
            "url": "https://example.invalid/releases/v0.3.0",
        }
        with self.assertRaises(RuntimeError) as ctx:
            self._run_publish(tag="v0.3.0")
        self.assertIn("isPrerelease=False", str(ctx.exception))

        # Prerelease tag v0.3.0-rc.1 marked isPrerelease=False must fail validation
        self.backend.release = {
            "tagName": "v0.3.0-rc.1",
            "isDraft": True,
            "isPrerelease": False,
            "name": "Missing Prerelease Flag",
            "url": "https://example.invalid/releases/v0.3.0-rc.1",
        }
        with self.assertRaises(RuntimeError) as ctx2:
            self._run_publish(tag="v0.3.0-rc.1")
        self.assertIn("isPrerelease=True", str(ctx2.exception))

        # Fresh prerelease tag v0.3.0-rc.1 creates draft with --prerelease and publishes cleanly
        self.backend = _FakeGitHubReleaseBackend()
        res = self._run_publish(tag="v0.3.0-rc.1")
        self.assertEqual(res["status"], "created")
        assert self.backend.release is not None
        self.assertTrue(self.backend.release["isPrerelease"])
        self.assertFalse(self.backend.release["isDraft"])


if __name__ == "__main__":
    unittest.main()
