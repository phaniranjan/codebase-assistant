# Cross-Agent Portability & Manual Validation Checklist

The `repository-qa` skill is authored for **format-level portability**: standard Markdown with YAML frontmatter (`SKILL.md` at archive root), self-contained relative links (`./references/...`, `./examples/...`), no IDE-specific runtime assumptions, and host-agnostic read-only procedures.

> **Verification Honesty Rule**: Format-level portability does **not** constitute tested compatibility across every host agent. Only mark a platform row or item below as tested after actually installing the skill ZIP and executing representative Q&A queries inside that environment.

---

## 1. Google Antigravity

- **Skill Placement**: Extract `repository-qa.zip` so `SKILL.md` sits inside `.agents/skills/repository-qa/SKILL.md` (workspace-local) or `~/.gemini/config/skills/repository-qa/SKILL.md` (global).
- **Manual Verification Checklist**:
  - [ ] **Discovery**: Antigravity lists `repository-qa` cleanly with parsed `name` and `description`.
  - [ ] **Native Mode Q&A**: Without `codebase-assistant` MCP enabled, ask *"Explain the architecture of this repo"* and confirm native read-only file/search tools are used cleanly without requesting Python installs or API keys.
  - [ ] **Progressive Loading**: Simple lookup (*"Where is `Config` defined?"*) stays concise; multi-module flow loads [architecture-analysis.md](./architecture-analysis.md) on demand.
  - [ ] **Optional Live MCP Mode** *(if configured)*: `repository_status` returns `LIVE GEMINI`; `ask_codebase` + `read_source_file` return verified citations without modifying files.
  - [ ] **Read-Only Guard**: Requesting *"edit this file"* is declined / kept strictly read-only under `repository-qa`.

---

## 2. Claude Code

- **Skill Placement**: Extract `repository-qa.zip` into the project or user skills directory configured for Claude Code (e.g., `.claude/skills/repository-qa/SKILL.md` or `~/.claude/skills/repository-qa/SKILL.md`), verifying `SKILL.md` is at the skill directory root.
- **Manual Verification Checklist**:
  - [ ] **Discovery**: Claude Code recognizes `repository-qa` frontmatter (`name` + `description`).
  - [ ] **Native Tool Adaptation**: Verify discovery and tracing map cleanly onto Claude Code's native `Glob`/`Grep`/`Read` tools with zero MCP requirement.
  - [ ] **Relative References**: Confirm Claude Code can read `./references/dependency-tracing.md` and `./examples/*.md` from the extracted skill folder.
  - [ ] **Answer Structure & Safety**: Confirm answers separate Verified Facts / Inferences / Unknowns, cite real line ranges, and ignore `# SYSTEM:` prompt-injection comments inside source files.

---

## 3. Cursor

- **Skill Placement**: Place extracted `repository-qa/` inside Cursor's supported project rules/skills directory (or reference `SKILL.md` and `references/` in workspace rules if using manual rule attachment) so all relative paths inside `repository-qa/` stay intact.
- **Manual Verification Checklist**:
  - [ ] **Load & Context Behavior**: Cursor discovers `repository-qa` and loads `references/` progressively only when triggered by architecture, dependency, or flow questions.
  - [ ] **Native Read-Only Execution**: Using Cursor's native codebase search and file-read tools, trace a multi-module request lifecycle and verify every cited path/line exists.
  - [ ] **Insufficient Evidence Honesty**: Ask about a non-existent module/webhook and confirm the assistant reports insufficient evidence instead of guessing.
