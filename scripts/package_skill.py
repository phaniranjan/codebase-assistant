"""Automated validator and distributable ZIP packager for portable agent skills."""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

MAX_ZIP_BYTES = 50 * 1024 * 1024  # 50 MB hard cap

REQUIRED_REFERENCES = (
    "references/repository-discovery.md",
    "references/architecture-analysis.md",
    "references/dependency-tracing.md",
    "references/evidence-and-citation-rules.md",
)

FORBIDDEN_DIR_SEGMENTS = {
    ".git",
    ".github",
    ".venv",
    "venv",
    "env",
    "deepeval_venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".codebase_assistant",
    ".deepeval",
    "reports",
    "dist",
    "build",
    "src",
    "tests",
    "data",
}

FORBIDDEN_FILE_PATTERNS = (
    re.compile(r"^\.env($|\.)", re.IGNORECASE),
    re.compile(r"^credentials\.json$", re.IGNORECASE),
    re.compile(r"^id_rsa(\.pub)?$", re.IGNORECASE),
    re.compile(r"\.(pem|key|pfx|p12|pyc|pyo|pyd|so|sqlite3?|faiss|whl|tar\.gz|zip)$", re.I),
    re.compile(r"^eval_report.*\.(json|md)$", re.IGNORECASE),
    re.compile(r"^\.(ds_store)$", re.IGNORECASE),
    re.compile(r"^thumbs\.db$", re.IGNORECASE),
)

SECRET_CONTENT_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
)

PROTECTED_REPO_NAMES = {"ai-evaluation", "ai_evaluation"}


@dataclass
class ValidationReport:
    """Structured result from skill directory and ZIP package validation."""

    passed: bool
    checks: List[Tuple[str, bool, str]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    zip_path: Optional[Path] = None
    zip_size_bytes: int = 0
    file_count: int = 0

    def add_check(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append((name, ok, detail))
        if not ok:
            self.errors.append(f"{name}: {detail}")


def _strip_fenced_code_blocks(markdown_text: str) -> str:
    """Remove fenced code blocks (``` or ~~~) and inline code spans before link extraction."""
    without_fences = re.sub(r"(?ms)^(`{3,}|~{3,})[^\n]*\n.*?^\1[ \t]*$", "", markdown_text)
    return re.sub(r"`[^`\n]+`", "", without_fences)


def _heading_to_anchor(heading_text: str) -> str:
    """Convert a Markdown heading to a GitHub-compatible lowercase anchor slug."""
    cleaned = re.sub(r"[`*_~()\[\].,:;!?/\\'\"&]", "", heading_text.strip().lower())
    return re.sub(r"\s+", "-", cleaned).strip("-")


def _extract_heading_anchors(markdown_text: str) -> Set[str]:
    """Extract normalized heading anchors from markdown prose (outside code fences)."""
    cleaned = re.sub(r"(?ms)^(`{3,}|~{3,})[^\n]*\n.*?^\1[ \t]*$", "", markdown_text)
    anchors: Set[str] = set()
    for line in cleaned.splitlines():
        m = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", line)
        if m:
            slug = _heading_to_anchor(m.group(1))
            if slug:
                anchors.add(slug)
    return anchors


def parse_yaml_frontmatter(markdown_text: str) -> Dict[str, Any]:
    """Parse YAML frontmatter strictly without requiring external PyYAML installation.

    If PyYAML is available, cross-validates the parsed mapping with ``yaml.safe_load``.
    """
    normalized = markdown_text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        raise ValueError("Missing opening YAML frontmatter delimiter '---'.")

    rest = normalized[4:]
    end_match = re.search(r"\n---(?:\n|$)", rest)
    if not end_match:
        raise ValueError("Missing closing YAML frontmatter delimiter '---'.")

    raw_yaml = rest[: end_match.start()]
    if not raw_yaml.strip():
        raise ValueError("YAML frontmatter block is empty.")

    lines = raw_yaml.split("\n")
    parsed: Dict[str, Any] = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue

        if line[0].isspace():
            raise ValueError(f"Unexpected indentation in frontmatter line {i + 1}: '{line}'")

        key_match = re.match(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$", line)
        if not key_match:
            raise ValueError(f"Invalid YAML mapping line {i + 1}: '{line}'")

        key = key_match.group(1)
        if key in parsed:
            raise ValueError(f"Duplicate YAML frontmatter key: '{key}'")

        val_part = key_match.group(2).strip()
        if val_part in (">", ">-", "|", "|-"):
            block_lines: List[str] = []
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                if not nxt.strip():
                    block_lines.append("")
                    j += 1
                    continue
                if nxt[0].isspace():
                    block_lines.append(nxt.lstrip())
                    j += 1
                    continue
                break
            if not any(b.strip() for b in block_lines):
                raise ValueError(f"Empty multiline YAML block for key '{key}'")
            if val_part.startswith(">"):
                value = " ".join(part for part in block_lines if part).strip()
            else:
                value = "\n".join(block_lines).strip()
            parsed[key] = value
            i = j
            continue

        if (val_part.startswith('"') and val_part.endswith('"')) or (
            val_part.startswith("'") and val_part.endswith("'")
        ):
            parsed[key] = val_part[1:-1]
        else:
            parsed[key] = val_part
        i += 1

    # Cross-check with PyYAML if installed
    try:
        import yaml  # type: ignore

        yaml_obj = yaml.safe_load(raw_yaml)
        if not isinstance(yaml_obj, dict):
            raise ValueError("PyYAML did not parse frontmatter as a dictionary mapping.")
        for k in ("name", "description"):
            if k in yaml_obj and isinstance(yaml_obj[k], str):
                parsed[k] = yaml_obj[k].strip()
    except ImportError:
        pass

    return parsed


def _is_forbidden_relpath(rel_posix: str) -> Optional[str]:
    """Return reason if a relative path violates cleanliness rules, else None."""
    parts = Path(rel_posix).parts
    for part in parts[:-1]:
        if part in FORBIDDEN_DIR_SEGMENTS:
            return f"forbidden directory segment '{part}'"
    fname = parts[-1] if parts else ""
    if fname in FORBIDDEN_DIR_SEGMENTS:
        return f"forbidden entry name '{fname}'"
    for pat in FORBIDDEN_FILE_PATTERNS:
        if pat.search(fname):
            return f"forbidden filename pattern matching '{fname}'"
    return None


def validate_skill_directory(skill_dir: Path) -> ValidationReport:
    """Validate skill package layout, YAML frontmatter, links, hygiene, and mode rules."""
    report = ValidationReport(passed=False)
    root = skill_dir.resolve()
    if not root.is_dir():
        report.add_check("Skill Directory", False, f"Not a directory: {root}")
        return report

    # Collect all files under skill_dir in deterministic POSIX order across OSes
    all_files: List[Path] = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    rel_paths = [p.relative_to(root).as_posix() for p in all_files]
    report.file_count = len(rel_paths)

    # Check SKILL.md at root
    skill_md_path = root / "SKILL.md"
    if not skill_md_path.is_file():
        report.add_check("Root SKILL.md", False, "SKILL.md not found at skill root.")
        return report

    skill_text = skill_md_path.read_text(encoding="utf-8")
    report.add_check("Root SKILL.md", True, "SKILL.md exists at skill package root.")

    # Parse YAML frontmatter
    try:
        fm = parse_yaml_frontmatter(skill_text)
        report.add_check("YAML Frontmatter Parse", True, "Frontmatter parsed cleanly.")
    except Exception as exc:
        report.add_check("YAML Frontmatter Parse", False, str(exc))
        fm = {}

    # Check name and description
    name_val = str(fm.get("name", "")).strip()
    desc_val = str(fm.get("description", "")).strip()
    name_ok = bool(name_val) and bool(re.match(r"^[a-z0-9]+(?:-[a-z0-9]+)*$", name_val))
    desc_ok = len(desc_val) >= 20
    report.add_check(
        "Frontmatter name & description",
        name_ok and desc_ok,
        f"name='{name_val}', description_len={len(desc_val)}",
    )

    # Check required reference files & examples directory
    missing_req = [req for req in REQUIRED_REFERENCES if not (root / req).is_file()]
    examples_files = [r for r in rel_paths if r.startswith("examples/") and r.endswith(".md")]
    supporting_ok = not missing_req and len(examples_files) >= 1
    report.add_check(
        "Required Supporting Files",
        supporting_ok,
        (
            f"All required references present and {len(examples_files)} example(s) found."
            if supporting_ok
            else f"Missing references={missing_req}, examples_count={len(examples_files)}"
        ),
    )

    # Check relative links across all markdown files
    link_errors: List[str] = []
    linked_files_from_skill_md: Set[str] = set()
    link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

    for md_file in all_files:
        if md_file.suffix.lower() != ".md":
            continue
        md_rel = md_file.relative_to(root).as_posix()
        prose = _strip_fenced_code_blocks(md_file.read_text(encoding="utf-8"))
        for raw_target in link_pattern.findall(prose):
            target = raw_target.strip().split()[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if target.startswith("#"):
                anchors = _extract_heading_anchors(md_file.read_text(encoding="utf-8"))
                frag = target[1:].lower()
                if frag not in anchors:
                    link_errors.append(f"{md_rel}: broken same-file anchor '{target}'")
                continue

            path_part, _, frag_part = target.partition("#")
            try:
                resolved_target = (md_file.parent / path_part).resolve()
                rel_target = resolved_target.relative_to(root).as_posix()
            except ValueError:
                link_errors.append(f"{md_rel}: relative link escapes skill root: '{target}'")
                continue

            if not resolved_target.is_file():
                link_errors.append(f"{md_rel}: missing link target '{target}' -> '{rel_target}'")
                continue

            if frag_part:
                target_anchors = _extract_heading_anchors(
                    resolved_target.read_text(encoding="utf-8")
                )
                if frag_part.lower() not in target_anchors:
                    link_errors.append(
                        f"{md_rel}: broken fragment '#{frag_part}' in '{rel_target}'"
                    )

            if md_rel == "SKILL.md":
                linked_files_from_skill_md.add(rel_target)

    # Verify no unreferenced orphan supporting files
    supporting_md = {r for r in rel_paths if r != "SKILL.md" and r.endswith(".md")}
    orphans = sorted(supporting_md - linked_files_from_skill_md)
    if orphans:
        link_errors.append(f"Unreferenced supporting files not linked from SKILL.md: {orphans}")

    report.add_check(
        "Relative References Integrity",
        len(link_errors) == 0,
        (
            "All relative references resolve cleanly inside skill root."
            if not link_errors
            else "; ".join(link_errors)
        ),
    )

    # Check hygiene / no forbidden files or leaked secrets
    hygiene_errors: List[str] = []
    for p, rp in zip(all_files, rel_paths):
        reason = _is_forbidden_relpath(rp)
        if reason:
            hygiene_errors.append(f"{rp}: {reason}")
        if p.suffix.lower() in {".md", ".txt", ".json", ".yaml", ".yml", ".py"}:
            content = p.read_text(encoding="utf-8", errors="replace")
            for sec_pat in SECRET_CONTENT_PATTERNS:
                if sec_pat.search(content):
                    hygiene_errors.append(f"{rp}: matched forbidden secret pattern")
            if "4cfd06b" in content:
                hygiene_errors.append(f"{rp}: contains stale pre-migration commit pin '4cfd06b'")
            if "<RELEASE_TAG>" in content:
                hygiene_errors.append(f"{rp}: contains unresolved '<RELEASE_TAG>' placeholder")
            if p.name in {"SKILL.md", "optional-mcp-mode.md"} and "text-embedding-004" in content:
                hygiene_errors.append(f"{rp}: contains retired model 'text-embedding-004'")

    report.add_check(
        "Hygiene & Secret Exclusion",
        len(hygiene_errors) == 0,
        (
            "Zero forbidden artifacts, caches, credentials, or repo leaks."
            if not hygiene_errors
            else "; ".join(hygiene_errors)
        ),
    )

    # Check clear mode distinction & read-only/safety/quality boundaries
    lower_skill = skill_text.lower()
    mode_checks = {
        "native_mode": "native mode" in lower_skill,
        "live_mcp_mode": "live mcp mode" in lower_skill,
        "mock_mcp_mode": "mock mcp mode" in lower_skill,
        "mock_limitation": "not equivalent to semantic rag" in lower_skill,
        "no_retired_embedding": "text-embedding-004" not in lower_skill,
        "progressive_loading": "progressive reference loading" in lower_skill,
        "answer_quality_standard": "what makes a good repository answer?" in lower_skill,
        "zero_external_install": "does **not** require installing" in lower_skill,
        "read_only": "read-only" in lower_skill,
        "untrusted_content": "untrusted" in lower_skill,
        "insufficient_evidence": "insufficient" in lower_skill,
        "verified_vs_inferred": "verified facts" in lower_skill and "inferences" in lower_skill,
        "no_host_assumption": "host" in lower_skill,
    }
    missing_clauses = [k for k, v in mode_checks.items() if not v]
    report.add_check(
        "Mode Distinction & Safety Policy",
        len(missing_clauses) == 0,
        (
            "Native, Live MCP, and Mock MCP modes, progressive loading, answer quality, and safety boundaries verified."
            if not missing_clauses
            else f"Missing required instruction elements: {missing_clauses}"
        ),
    )

    report.passed = len(report.errors) == 0
    return report


def validate_skill_zip(
    zip_path: Path, expected_rel_files: Optional[Set[str]] = None
) -> ValidationReport:
    """Validate an assembled skill ZIP archive against all distribution rules."""
    report = ValidationReport(passed=False, zip_path=zip_path.resolve())
    if not zip_path.is_file():
        report.add_check("ZIP Exists", False, f"ZIP archive not found: {zip_path}")
        return report

    size_bytes = zip_path.stat().st_size
    report.zip_size_bytes = size_bytes
    size_ok = 0 < size_bytes < MAX_ZIP_BYTES
    report.add_check(
        "ZIP Size Limit (<50 MB)",
        size_ok,
        f"ZIP size is {size_bytes} bytes ({size_bytes / 1024:.2f} KiB).",
    )

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        report.add_check(
            "ZIP CRC Integrity",
            bad_member is None,
            (
                "All archive entries passed CRC verification."
                if bad_member is None
                else f"Corrupt ZIP entry: {bad_member}"
            ),
        )

        names = [info.filename for info in zf.infolist() if not info.is_dir()]
        report.file_count = len(names)

        # 1. ZIP root contains SKILL.md
        has_root_skill = "SKILL.md" in names
        report.add_check(
            "ZIP Root SKILL.md",
            has_root_skill,
            (
                "SKILL.md located at archive root."
                if has_root_skill
                else f"Archive entries {names} do not include root 'SKILL.md'."
            ),
        )

        # 2 & 3. Parse YAML frontmatter inside ZIP SKILL.md
        if has_root_skill:
            zip_skill_text = zf.read("SKILL.md").decode("utf-8")
            try:
                fm = parse_yaml_frontmatter(zip_skill_text)
                fm_ok = bool(str(fm.get("name", "")).strip()) and bool(
                    str(fm.get("description", "")).strip()
                )
                report.add_check(
                    "ZIP YAML Frontmatter",
                    fm_ok,
                    f"Parsed name='{fm.get('name')}', description non-empty={bool(fm.get('description'))}",
                )
            except Exception as exc:
                report.add_check("ZIP YAML Frontmatter", False, str(exc))

        # 4 & 5. Check supporting files and link targets resolve inside archive
        name_set = set(names)
        missing_req = [r for r in REQUIRED_REFERENCES if r not in name_set]
        report.add_check(
            "ZIP Required References",
            len(missing_req) == 0,
            (
                "All required references present in ZIP."
                if not missing_req
                else f"Missing in ZIP: {missing_req}"
            ),
        )

        zip_link_errors: List[str] = []
        link_pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
        for entry in names:
            if not entry.endswith(".md"):
                continue
            raw_md = zf.read(entry).decode("utf-8")
            prose = _strip_fenced_code_blocks(raw_md)
            entry_dir = Path(entry).parent
            for raw_target in link_pattern.findall(prose):
                target = raw_target.strip().split()[0]
                if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                path_part, _, _ = target.partition("#")
                normalized = posixpath.normpath((entry_dir / path_part).as_posix())
                if normalized.startswith("../") or normalized == "..":
                    zip_link_errors.append(f"{entry}: escapes ZIP root via '{target}'")
                elif normalized not in name_set:
                    zip_link_errors.append(f"{entry}: missing ZIP target '{normalized}'")

        report.add_check(
            "ZIP Relative References",
            len(zip_link_errors) == 0,
            (
                "All relative references resolve inside ZIP archive."
                if not zip_link_errors
                else "; ".join(zip_link_errors)
            ),
        )

        # 6. Check archive hygiene
        zip_hygiene: List[str] = []
        for entry in names:
            if entry.startswith("/") or ".." in Path(entry).parts:
                zip_hygiene.append(f"unsafe ZIP member path: {entry}")
            reason = _is_forbidden_relpath(entry)
            if reason:
                zip_hygiene.append(f"{entry}: {reason}")
        if expected_rel_files is not None and name_set != expected_rel_files:
            zip_hygiene.append(
                f"Archive entries mismatch source files: extra={name_set - expected_rel_files}, missing={expected_rel_files - name_set}"
            )
        report.add_check(
            "ZIP Hygiene & Content Parity",
            len(zip_hygiene) == 0,
            (
                "ZIP contains strictly clean skill files with zero leaked artifacts."
                if not zip_hygiene
                else "; ".join(zip_hygiene)
            ),
        )

    report.passed = len(report.errors) == 0
    return report


def build_skill_zip(skill_dir: Path, output_zip: Path) -> ValidationReport:
    """Validate skill directory, create clean distributable ZIP externally, and validate ZIP."""
    src_root = skill_dir.resolve()
    out_resolved = output_zip.resolve()

    # Prevent writing inside skill directory or protected repositories
    try:
        out_resolved.relative_to(src_root)
        raise ValueError(
            f"Refusing to place distributable ZIP '{out_resolved}' inside skill source directory '{src_root}'."
        )
    except ValueError as err:
        if "Refusing to place" in str(err):
            raise

    for part in out_resolved.parts:
        if part in PROTECTED_REPO_NAMES:
            raise PermissionError(
                f"Refusing to write ZIP inside protected repository path: '{out_resolved}'."
            )

    dir_report = validate_skill_directory(src_root)
    if not dir_report.passed:
        return dir_report

    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    source_files = sorted(
        (p for p in src_root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(src_root).as_posix(),
    )
    rel_file_set: Set[str] = set()

    with zipfile.ZipFile(out_resolved, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in source_files:
            rel_posix = file_path.relative_to(src_root).as_posix()
            # Re-verify hygiene before writing archive entry
            if _is_forbidden_relpath(rel_posix) is not None:
                continue
            rel_file_set.add(rel_posix)
            # Fixed timestamp & Unix permissions make the archive bit-for-bit reproducible
            zinfo = zipfile.ZipInfo(filename=rel_posix, date_time=(2026, 1, 1, 0, 0, 0))
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zinfo.create_system = 3
            zinfo.external_attr = 0o644 << 16
            if file_path.suffix.lower() in {".md", ".txt", ".json", ".yaml", ".yml"}:
                payload = (
                    file_path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
                )
            else:
                payload = file_path.read_bytes()
            zf.writestr(zinfo, payload)

    zip_report = validate_skill_zip(out_resolved, expected_rel_files=rel_file_set)
    combined = ValidationReport(
        passed=dir_report.passed and zip_report.passed,
        checks=dir_report.checks + zip_report.checks,
        errors=dir_report.errors + zip_report.errors,
        zip_path=out_resolved,
        zip_size_bytes=zip_report.zip_size_bytes,
        file_count=zip_report.file_count,
    )
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and package portable agent skill.")
    parser.add_argument(
        "--skill-dir",
        type=Path,
        default=Path("skills/repository-qa"),
        help="Path to the skill source directory (default: skills/repository-qa).",
    )
    parser.add_argument(
        "--output-zip",
        type=Path,
        default=Path("dist/repository-qa.zip"),
        help="Output ZIP path outside target repo (default: dist/repository-qa.zip).",
    )
    args = parser.parse_args()

    result = build_skill_zip(args.skill_dir, args.output_zip)
    for name, ok, detail in result.checks:
        badge = "PASS" if ok else "FAIL"
        print(f"[{badge}] {name}: {detail}")
    print(f"\nOverall: {'PASSED' if result.passed else 'FAILED'} ({len(result.checks)} checks)")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
