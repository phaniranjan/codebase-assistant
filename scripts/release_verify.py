"""Release verification, artifact building, and SHA-256 checksum utilities."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SEMVER_TAG_RE = re.compile(
    r"^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*)?$"
)


def parse_semver_tag(tag: str) -> str:
    """Validate strict SemVer tag syntax (vMAJOR.MINOR.PATCH[-prerelease]) and return version."""
    clean = tag.strip()
    if not SEMVER_TAG_RE.match(clean):
        raise ValueError(
            f"Invalid release tag '{tag}'. Expected strict SemVer tag matching 'vMAJOR.MINOR.PATCH' "
            "(optional '-prerelease', no build metadata or leading zeros)."
        )
    return clean[1:]


def read_pyproject_version(repo_root: Path) -> str:
    """Extract [project].version from pyproject.toml."""
    pyproject_path = repo_root / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(text)
        ver = data.get("project", {}).get("version")
        if isinstance(ver, str) and ver.strip():
            return ver.strip()
    except ImportError:
        pass

    in_project = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("[") and line.endswith("]"):
            in_project = line == "[project]"
            continue
        if in_project:
            m = re.match(r'^version\s*=\s*["\']([^"\']+)["\']', line)
            if m:
                return m.group(1).strip()

    raise ValueError(f"Could not find [project].version in {pyproject_path}")


def read_init_version(repo_root: Path) -> str:
    """Extract __version__ from src/codebase_assistant/__init__.py."""
    init_path = repo_root / "src" / "codebase_assistant" / "__init__.py"
    text = init_path.read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, flags=re.MULTILINE)
    if not m:
        raise ValueError(f"Could not find __version__ in {init_path}")
    return m.group(1).strip()


def read_cli_version(repo_root: Path, python_executable: Optional[str] = None) -> str:
    """Execute the CLI --version flag against repo source and parse version output."""
    py = python_executable or sys.executable
    env = {"PYTHONPATH": str((repo_root / "src").resolve())}
    import os

    full_env = dict(os.environ)
    full_env.update(env)
    proc = subprocess.run(
        [py, "-m", "codebase_assistant.cli", "--version"],
        cwd=str(repo_root),
        env=full_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI --version exited with code {proc.returncode}: {proc.stderr.strip()}"
        )
    out = (proc.stdout or proc.stderr).strip()
    m = re.search(r"version\s+([0-9A-Za-z.\-]+)", out)
    if not m:
        raise ValueError(f"Unable to parse CLI version from output: '{out}'")
    return m.group(1).strip()


def verify_tag_reachability(
    repo_root: Path, tag_ref: str = "HEAD", main_ref: str = "origin/main"
) -> Tuple[str, str]:
    """Verify that the tagged commit is reachable from main (an ancestor of main_ref)."""
    rev_tag = subprocess.run(
        ["git", "rev-parse", f"{tag_ref}^{{commit}}"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if rev_tag.returncode != 0:
        raise RuntimeError(f"Could not resolve commit for '{tag_ref}': {rev_tag.stderr.strip()}")
    tag_sha = rev_tag.stdout.strip()

    rev_main = subprocess.run(
        ["git", "rev-parse", f"{main_ref}^{{commit}}"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if rev_main.returncode != 0:
        raise RuntimeError(f"Could not resolve commit for '{main_ref}': {rev_main.stderr.strip()}")
    main_sha = rev_main.stdout.strip()

    anc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", tag_sha, main_sha],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if anc.returncode != 0:
        raise RuntimeError(
            f"Tagged commit {tag_sha} is NOT reachable from {main_ref} ({main_sha}). "
            "Releases must only tag commits merged into main."
        )
    return tag_sha, main_sha


def verify_version_consistency(
    tag: str, repo_root: Path, python_executable: Optional[str] = None
) -> Dict[str, str]:
    """Ensure SemVer tag matches pyproject.toml, package __version__, and CLI --version."""
    expected = parse_semver_tag(tag)
    pyproject_ver = read_pyproject_version(repo_root)
    init_ver = read_init_version(repo_root)
    cli_ver = read_cli_version(repo_root, python_executable=python_executable)

    mismatches = []
    if pyproject_ver != expected:
        mismatches.append(f"pyproject.toml={pyproject_ver}")
    if init_ver != expected:
        mismatches.append(f"__init__.__version__={init_ver}")
    if cli_ver != expected:
        mismatches.append(f"cli={cli_ver}")

    if mismatches:
        raise ValueError(
            f"Release tag '{tag}' expects version '{expected}', but found mismatches: "
            + ", ".join(mismatches)
        )

    return {
        "expected": expected,
        "pyproject": pyproject_ver,
        "init": init_ver,
        "cli": cli_ver,
    }


def _load_skill_packager(repo_root: Path):
    packager_path = repo_root / "scripts" / "package_skill.py"
    if "package_skill" in sys.modules:
        return sys.modules["package_skill"]
    spec = importlib.util.spec_from_file_location("package_skill", packager_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["package_skill"] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_checksum_manifest(artifact_paths: List[Path], manifest_path: Path) -> Dict[str, str]:
    """Write standard sha256sum-compatible manifest for all artifacts cleanly."""
    checksums: Dict[str, str] = {}
    lines: List[str] = []
    for p in sorted(artifact_paths, key=lambda item: item.name):
        digest = sha256_file(p)
        checksums[p.name] = digest
        lines.append(f"{digest}  {p.name}\n")
    manifest_path.write_text("".join(lines), encoding="utf-8")
    return checksums


def verify_checksum_manifest(manifest_path: Path) -> Dict[str, str]:
    """Verify every entry in SHA256SUMS.txt matches on-disk artifact digests."""
    base_dir = manifest_path.parent
    verified: Dict[str, str] = {}
    for line_no, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        m = re.match(r"^([0-9a-f]{64})  (.+)$", stripped)
        if not m:
            raise ValueError(f"Malformed checksum line {line_no}: '{raw}'")
        expected_hash, fname = m.group(1), m.group(2)
        target = base_dir / fname
        if not target.is_file():
            raise FileNotFoundError(f"Checksum target missing: '{target}'")
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Checksum mismatch for '{fname}': expected {expected_hash}, got {actual_hash}"
            )
        verified[fname] = actual_hash
    if not verified:
        raise ValueError(f"Checksum manifest '{manifest_path}' contains zero entries.")
    return verified


def build_release_artifacts(
    tag: str,
    repo_root: Path,
    output_dir: Path,
    notes_file: Optional[Path] = None,
    python_executable: Optional[str] = None,
) -> Dict[str, str]:
    """Build wheel, sdist, reproducible skill ZIP, SHA256SUMS.txt, and optional release notes."""
    parse_semver_tag(tag)
    py = python_executable or sys.executable
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build Python wheel and sdist cleanly
    build_proc = subprocess.run(
        [py, "-m", "build", "--outdir", str(out_dir)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if build_proc.returncode != 0:
        raise RuntimeError(
            f"Python package build failed ({build_proc.returncode}): "
            f"{build_proc.stdout}\n{build_proc.stderr}"
        )

    # 2. Build & validate reproducible repository-qa ZIP twice to verify identical SHA-256
    packager = _load_skill_packager(repo_root)
    skill_dir = repo_root / "skills" / "repository-qa"
    zip_path = out_dir / "repository-qa.zip"
    rep1 = packager.build_skill_zip(skill_dir, zip_path)
    if not rep1.passed:
        raise RuntimeError(f"Skill ZIP build failed validation: {rep1.errors}")

    with tempfile.TemporaryDirectory(prefix="skill_repro_") as tmp:
        zip_check = Path(tmp) / "repository-qa-repro.zip"
        rep2 = packager.build_skill_zip(skill_dir, zip_check)
        if not rep2.passed:
            raise RuntimeError(f"Second skill ZIP build failed validation: {rep2.errors}")
        sha1 = sha256_file(zip_path)
        sha2 = sha256_file(zip_check)
        if sha1 != sha2:
            raise RuntimeError(f"Non-deterministic skill ZIP SHA-256: {sha1} != {sha2}")

    # 3. Collect built artifacts & write/verify SHA256SUMS.txt
    artifacts = sorted(
        [
            p
            for p in out_dir.iterdir()
            if p.is_file() and (p.suffix in {".whl", ".zip"} or p.name.endswith(".tar.gz"))
        ]
    )
    if len(artifacts) < 3:
        raise RuntimeError(
            f"Expected wheel, sdist, and repository-qa.zip in {out_dir}; found {[a.name for a in artifacts]}"
        )

    sums_path = out_dir / "SHA256SUMS.txt"
    checksums = write_checksum_manifest(artifacts, sums_path)
    verify_checksum_manifest(sums_path)

    # 4. Generate release notes if requested
    if notes_file is not None:
        notes_file.parent.mkdir(parents=True, exist_ok=True)
        head_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        rows = "\n".join(f"- `{name}` (`{digest}`)" for name, digest in checksums.items())
        notes_file.write_text(
            f"## Release {tag}\n\n"
            f"- **Commit**: `{head_sha}`\n"
            f"- **Skill ZIP Deterministic SHA-256**: `{checksums['repository-qa.zip']}`\n\n"
            f"### Verified Artifacts (`SHA256SUMS.txt`)\n{rows}\n\n"
            f"> PyPI and Agensi.io distribution remain manual maintainer-approved steps.\n",
            encoding="utf-8",
        )

    return checksums


def _load_expected_release_assets(artifacts_dir: Path) -> Dict[str, str]:
    """Verify local SHA256SUMS.txt and return expected uploadable filename -> SHA-256 map."""
    out_dir = artifacts_dir.resolve()
    sums_path = out_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Checksum manifest missing: '{sums_path}'")

    verified = verify_checksum_manifest(sums_path)
    expected: Dict[str, str] = dict(verified)
    expected["SHA256SUMS.txt"] = sha256_file(sums_path)

    unexpected_local = sorted(
        p.name for p in out_dir.iterdir() if p.is_file() and p.name not in expected
    )
    if unexpected_local:
        raise RuntimeError(
            f"Unexpected local file(s) in release artifacts directory '{out_dir}': {unexpected_local}"
        )
    return expected


def inspect_existing_release(tag: str) -> Optional[Dict[str, Any]]:
    """Preflight check returning structured GitHub Release metadata, or None if no release exists."""
    proc = subprocess.run(
        [
            "gh",
            "release",
            "view",
            tag,
            "--json",
            "tagName,isDraft,isPrerelease,name,url,assets",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        err_lower = err.lower()
        if "release not found" in err_lower or "http 404" in err_lower:
            return None
        raise RuntimeError(f"Release preflight check failed for '{tag}': {err}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON returned by gh release view for '{tag}': {exc}") from exc

    if not isinstance(data, dict):
        raise RuntimeError(
            f"Unexpected release metadata payload for '{tag}': {type(data).__name__}"
        )
    return data


def _verify_existing_release_state(
    tag: str,
    release_meta: Dict[str, Any],
    expected_assets: Dict[str, str],
) -> Tuple[List[str], List[str]]:
    """Validate release tag/prerelease metadata, asset uniqueness, and remote SHA-256 checksums.

    Returns (verified_existing_names, missing_expected_names).
    """
    actual_tag = release_meta.get("tagName")
    if actual_tag != tag:
        raise RuntimeError(f"Existing release tag mismatch: expected '{tag}', got '{actual_tag}'.")

    expected_prerelease = "-" in tag[1:]
    actual_prerelease = release_meta.get("isPrerelease")
    if not isinstance(actual_prerelease, bool) or actual_prerelease != expected_prerelease:
        raise RuntimeError(
            f"Release prerelease flag mismatch for '{tag}': "
            f"expected isPrerelease={expected_prerelease}, got {actual_prerelease!r}."
        )

    raw_assets = release_meta.get("assets") or []
    asset_names = [a.get("name") for a in raw_assets if isinstance(a, dict) and a.get("name")]

    counts = Counter(asset_names)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise RuntimeError(
            f"Duplicate release asset(s) detected on '{tag}': {duplicates}. "
            "Automatic recovery refuses to delete or overwrite assets; investigate manually."
        )

    existing_set = set(asset_names)
    expected_set = set(expected_assets.keys())
    extra_assets = sorted(existing_set - expected_set)
    if extra_assets:
        raise RuntimeError(
            f"Unexpected extra release asset(s) found on '{tag}': {extra_assets}. "
            "Automatic recovery refuses to alter unexpected remote assets; investigate manually."
        )

    verified_existing: List[str] = []
    present_expected = sorted(existing_set & expected_set)
    if present_expected:
        with tempfile.TemporaryDirectory(prefix="gh_release_verify_") as dl_dir:
            dl_root = Path(dl_dir)
            for asset_name in present_expected:
                target_file = dl_root / asset_name
                dl_proc = subprocess.run(
                    ["gh", "release", "download", tag, "-p", asset_name, "-O", str(target_file)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if dl_proc.returncode != 0 or not target_file.is_file():
                    err = (dl_proc.stderr or dl_proc.stdout or "").strip()
                    raise RuntimeError(
                        f"Failed to download existing asset '{asset_name}' for verification: {err}"
                    )
                remote_sha = sha256_file(target_file)
                local_sha = expected_assets[asset_name]
                if remote_sha != local_sha:
                    raise RuntimeError(
                        f"Checksum mismatch for existing release asset '{asset_name}' on '{tag}': "
                        f"remote={remote_sha} != local={local_sha}. "
                        "Refusing to overwrite existing asset automatically; manual investigation required."
                    )
                verified_existing.append(asset_name)

    missing_names = sorted(expected_set - existing_set)
    return verified_existing, missing_names


def publish_or_recover_release(
    tag: str,
    artifacts_dir: Path,
    notes_file: Path,
) -> Dict[str, Any]:
    """Idempotently publish a GitHub Release or recover an incomplete draft without overwrites."""
    parse_semver_tag(tag)
    expected_assets = _load_expected_release_assets(artifacts_dir)
    if not notes_file.is_file():
        raise FileNotFoundError(f"Release notes file missing: '{notes_file}'")

    existing = inspect_existing_release(tag)
    expected_prerelease = "-" in tag[1:]

    # Path 1: No release exists -> create as draft first so partial uploads remain recoverable
    initial_create = existing is None
    if existing is None:
        cmd = [
            "gh",
            "release",
            "create",
            tag,
            "--draft",
            "--verify-tag",
            "--title",
            f"Release {tag}",
            "--notes-file",
            str(notes_file.resolve()),
        ]
        if expected_prerelease:
            cmd.append("--prerelease")

        create_proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if create_proc.returncode != 0:
            err = (create_proc.stderr or create_proc.stdout or "").strip()
            raise RuntimeError(f"Failed to create draft GitHub Release '{tag}': {err}")

        created_meta = inspect_existing_release(tag)
        if created_meta is None:
            raise RuntimeError(
                f"Draft GitHub Release '{tag}' created cleanly on CLI, but follow-up view returned not found."
            )
        verified_existing, missing_names = _verify_existing_release_state(
            tag, created_meta, expected_assets
        )
        target_meta = created_meta
    else:
        # Path 2: Release exists -> validate tag, prerelease, duplicates, extras, and checksums
        target_meta = existing
        verified_existing, missing_names = _verify_existing_release_state(
            tag, existing, expected_assets
        )
        if not bool(existing.get("isDraft")):
            if missing_names:
                raise RuntimeError(
                    f"Existing published release '{tag}' is missing expected asset(s): {missing_names}. "
                    "Refusing to alter an already-published release automatically; manual investigation required."
                )
            return {
                "status": "already_published_verified",
                "tag": tag,
                "url": existing.get("url"),
                "verified_existing_assets": verified_existing,
                "uploaded_assets": [],
            }

    # Path 3 (shared for fresh & recovered drafts): upload only missing assets, verify, then publish
    uploaded: List[str] = []
    if missing_names:
        missing_paths = [str((artifacts_dir / name).resolve()) for name in missing_names]
        upload_proc = subprocess.run(
            ["gh", "release", "upload", tag, *missing_paths],
            capture_output=True,
            text=True,
            check=False,
        )
        if upload_proc.returncode != 0:
            err = (upload_proc.stderr or upload_proc.stdout or "").strip()
            raise RuntimeError(
                f"Partial upload failure while uploading missing asset(s) {missing_names} to draft '{tag}': {err}"
            )
        uploaded = list(missing_names)

        # Re-fetch metadata and verify all expected asset names and SHA-256 checksums before publishing
        refreshed = inspect_existing_release(tag)
        if refreshed is None:
            raise RuntimeError(f"Draft release '{tag}' disappeared before verification.")
        _, still_missing = _verify_existing_release_state(tag, refreshed, expected_assets)
        if still_missing:
            raise RuntimeError(
                f"Post-upload verification failed: asset(s) still missing on '{tag}': {still_missing}"
            )
        target_meta = refreshed

    edit_proc = subprocess.run(
        ["gh", "release", "edit", tag, "--draft=false"],
        capture_output=True,
        text=True,
        check=False,
    )
    if edit_proc.returncode != 0:
        err = (edit_proc.stderr or edit_proc.stdout or "").strip()
        raise RuntimeError(f"Failed to finalize draft release '{tag}': {err}")

    return {
        "status": "created" if initial_create else "recovered_draft_published",
        "tag": tag,
        "url": target_meta.get("url"),
        "verified_existing_assets": verified_existing,
        "uploaded_assets": uploaded,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Release verification & artifact builder.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify-tag", help="Verify SemVer tag, ancestry on main, and versions.")
    p_ver.add_argument("--tag", required=True)
    p_ver.add_argument("--tag-ref", default="HEAD")
    p_ver.add_argument("--main-ref", default="origin/main")
    p_ver.add_argument("--repo-root", type=Path, default=Path("."))

    p_bld = sub.add_parser("build-artifacts", help="Build wheel, sdist, skill ZIP, and checksums.")
    p_bld.add_argument("--tag", required=True)
    p_bld.add_argument("--repo-root", type=Path, default=Path("."))
    p_bld.add_argument("--output-dir", type=Path, default=Path("dist/release-artifacts"))
    p_bld.add_argument("--notes-file", type=Path, default=None)

    p_pub = sub.add_parser(
        "publish-release",
        help="Preflight existing release and idempotently publish or recover without overwriting.",
    )
    p_pub.add_argument("--tag", required=True)
    p_pub.add_argument("--artifacts-dir", type=Path, required=True)
    p_pub.add_argument("--notes-file", type=Path, required=True)

    args = parser.parse_args()

    if args.command == "verify-tag":
        root = args.repo_root.resolve()
        vers = verify_version_consistency(args.tag, root)
        tag_sha, main_sha = verify_tag_reachability(
            root, tag_ref=args.tag_ref, main_ref=args.main_ref
        )
        print(
            f"[PASS] Tag '{args.tag}' (commit {tag_sha[:12]}) reachable from {args.main_ref} ({main_sha[:12]})"
        )
        print(f"[PASS] Versions aligned: {vers}")
        return 0

    if args.command == "build-artifacts":
        root = args.repo_root.resolve()
        sums = build_release_artifacts(
            tag=args.tag,
            repo_root=root,
            output_dir=args.output_dir,
            notes_file=args.notes_file,
        )
        print(f"[PASS] Built and checksummed {len(sums)} release artifacts cleanly.")
        for fname, digest in sums.items():
            print(f"  - {fname}: {digest}")
        return 0

    if args.command == "publish-release":
        res = publish_or_recover_release(
            tag=args.tag,
            artifacts_dir=args.artifacts_dir,
            notes_file=args.notes_file,
        )
        print(
            f"[PASS] Release '{res['tag']}' status={res['status']}, "
            f"verified_existing={len(res['verified_existing_assets'])}, "
            f"uploaded={len(res['uploaded_assets'])}"
        )
        if res.get("url"):
            print(f"Release URL: {res['url']}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
