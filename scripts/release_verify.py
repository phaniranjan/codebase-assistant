"""Release verification, artifact building, and SHA-256 checksum utilities."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

    args = parser.parse_args()
    root = args.repo_root.resolve()

    if args.command == "verify-tag":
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

    return 1


if __name__ == "__main__":
    sys.exit(main())
