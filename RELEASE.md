# Release Governance & Operations Guide (`RELEASE.md`)

This document defines the versioning, branch protection, CI quality gates, release tagging, artifact verification, and rollback policies for `phaniranjan/codebase-assistant`.

---

## 1. Semantic Versioning Policy

`codebase-assistant` follows strict [Semantic Versioning 2.0.0](https://semver.org/) tagged with a leading `v`:

- **Format**: `vMAJOR.MINOR.PATCH` (or `vMAJOR.MINOR.PATCH-prerelease`, e.g., `v0.3.0-rc.1`).
- **MAJOR**: Breaking changes to public CLI interfaces, MCP tool contracts, or configuration defaults requiring manual migration.
- **MINOR**: Backward-compatible new features, MCP tools, embedding model upgrades with safe cache migration, or bundled skill updates.
- **PATCH**: Backward-compatible bug fixes, security hardening, and documentation updates.

---

## 2. Pull Request, CI & Branch Protection Policy

### Required CI Gate (`CI Quality Gate`)
Every pull request targeting `main` and every push to `main` triggers `.github/workflows/ci.yml`:
- Runs a Python compatibility matrix (**3.10, 3.11, 3.12, 3.13**) covering:
  - `black --check src tests scripts`
  - `isort --check-only src tests scripts`
  - `mypy src`
  - Full unit suite (`pytest tests/unit`)
  - Adversarial security suite (`pytest tests/unit/test_repair_adversarial.py`)
  - Repository Q&A skill packaging & deterministic dual-build SHA-256 verification (`scripts/package_skill.py`)
  - Offline golden RAG evaluation gate (`codebase-assistant evaluate ../ai-evaluation --fail-under`)
  - Cryptographic verification that the pinned `ai-evaluation` checkout remains clean and unmodified
- Aggregate required check job: **`CI Quality Gate`** (`ci-gate` job), which fails unless all matrix jobs succeed.

### Pinning External `ai-evaluation` Reference
- CI clones `phaniranjan/ai-evaluation` and checks out the explicit commit SHA declared in `.github/workflows/ci.yml` (`AI_EVALUATION_COMMIT`), never an unpinned moving branch.
- To update `AI_EVALUATION_COMMIT` deliberately: inspect upstream commits, update `AI_EVALUATION_COMMIT` in `.github/workflows/ci.yml` inside a pull request, confirm all golden RAG dataset assertions remain aligned and pass CI, then merge through standard review.

### Main Branch Protection Setup & Single-Maintainer Policy
Declarative GitHub Ruleset configuration is checked in at [`.github/branch-protection-main.json`](.github/branch-protection-main.json).

> **Current Status**: Repository inspection confirms branch protection is **not enabled** yet on `main` (`HTTP 404` / empty rulesets). No workflow or agent enables it without explicit maintainer approval.

**Rules enforced by `.github/branch-protection-main.json`:**
- Require pull requests before merging to `main` (direct pushes blocked; `bypass_actors: []`).
- Require aggregate status check **`CI Quality Gate`** to pass (strict branch up-to-date check enabled).
- Require all PR review conversations to be resolved before merge.
- Block force pushes (`non_fast_forward`) and branch deletions (`deletion`).
- `required_approving_review_count: 0` while the project has a single active maintainer.

**Option A — Apply via GitHub UI:**
1. Open **Settings → Rules → Rulesets → New ruleset → New branch ruleset** (or classic **Settings → Branches → Add branch protection rule** targeting `main`).
2. Target branch `main`, set enforcement to **Active**, and leave bypass list empty.
3. Enable: **Restrict deletions**, **Block force pushes**, **Require a pull request before merging** (set **Required approvals = `0`**, **Dismiss stale pull request approvals**, **Require conversation resolution**), and **Require status checks to pass** requiring strict **`CI Quality Gate`**.

**Option B — Apply via GitHub CLI (after explicit maintainer approval):**
```bash
gh api --method POST repos/phaniranjan/codebase-assistant/rulesets --input .github/branch-protection-main.json
```

### Introducing Independent Review Later
Once a second active maintainer joins the repository, edit `.github/branch-protection-main.json` to set `"required_approving_review_count": 1` (and optionally `"require_last_push_approval": true`) and update the GitHub ruleset via PR approval.

### Release Tag Protection (`refs/tags/v*`)
Declarative tag protection ruleset config is checked in at [`.github/tag-protection-release.json`](.github/tag-protection-release.json).

> **Current Status**: Tag protection is **not enabled** yet on GitHub; it requires explicit maintainer approval before activation.

**Rules enforced by `.github/tag-protection-release.json`:**
- Targets `refs/tags/v*` with active enforcement and `bypass_actors: []`.
- Blocks tag updates (`update`), deletions (`deletion`), and force pushes (`non_fast_forward`), while still allowing new SemVer tag creation on merged commits.

**Apply via GitHub CLI (after explicit maintainer approval):**
```bash
gh api --method POST repos/phaniranjan/codebase-assistant/rulesets --input .github/tag-protection-release.json
```
*(Via GitHub UI: **Settings → Rules → Rulesets → New tag ruleset**, target `refs/tags/v*`, enable **Restrict updates**, **Restrict deletions**, and **Block force pushes**, with empty bypass list.)*

---

## 3. Version Bump & Changelog Procedure

Before tagging any release, open a release-prep PR targeting `main`:
1. Update `[project].version` in `pyproject.toml`.
2. Update `__version__` in `src/codebase_assistant/__init__.py` (CLI `--version` reads `__version__` dynamically).
3. Update any skill or documentation version pins if releasing a new core milestone.
4. Summarize user-facing changes, breaking updates, migration steps (e.g., cache rebuilds), and exact test/live-API verification status in release notes / PR description.
5. Merge through PR after `CI Quality Gate` passes cleanly.

---

## 4. Tag Creation & Automated Release Workflow

Only tag commits that are **already merged into `main`**:
```bash
git checkout main
git pull --ff-only origin main
git tag -a vX.Y.Z -m "Release vX.Y.Z: concise summary"
git push origin vX.Y.Z
```

**Rules:**
- Always create **annotated tags** (`git tag -a`) matching `vMAJOR.MINOR.PATCH`.
- Never reuse, move, or delete existing published release tags (e.g., `v0.1.0`, `v0.2.0`).

When a `v*` tag is pushed, `.github/workflows/release.yml` automatically:
1. Validates strict SemVer tag syntax (`scripts/release_verify.py verify-tag`).
2. Verifies the tagged commit is reachable from `origin/main` (`git merge-base --is-ancestor`).
3. Confirms stripped tag version matches `pyproject.toml`, `codebase_assistant.__version__`, and `codebase-assistant --version`.
4. Runs formatting, import sorting, `mypy`, full unit tests, and adversarial security tests.
5. Builds the Python wheel, source tarball (`.tar.gz`), and deterministic `repository-qa.zip` skill package (verifying root `SKILL.md`, hygiene checks, size < 50 MB, and identical dual-build SHA-256).
6. Generates and verifies `SHA256SUMS.txt` across all release artifacts.
7. Creates a draft GitHub Release (`--draft`), uploads verified artifacts, re-verifies remote asset names and SHA-256 checksums against `SHA256SUMS.txt`, and publishes (`--draft=false`) only after verification passes.

---

## 5. Rollback & Correction Policy

- **Never** rewrite `main` history (`git push --force`) or delete/re-tag an already published version.
- If a defect is found after tagging `vX.Y.Z`:
  1. Mark the flawed GitHub Release notes clearly with a deprecation/known-issue banner (or remove pre-release visibility if pre-release).
  2. Fix the bug via normal PR to `main` (passing `CI Quality Gate`).
  3. Bump version to `vX.Y.(Z+1)` and publish a clean patch release forward.

---

## 6. GitHub Release Publication Failure and Recovery

`.github/workflows/release.yml` delegates publication to `scripts/release_verify.py publish-release`, which always creates new releases as a **draft** (`--draft`), verifies uploaded asset names and SHA-256 checksums before publishing (`--draft=false`), and **never** deletes or overwrites existing assets (`--clobber` is strictly prohibited).

### Failure Classification & Response Matrix

| Failure Point | Safe to Auto-Retry? | What Happens & Exact Action |
| :--- | :---: | :--- |
| **1. Failure before release creation** *(validation, test suite, build failure, or `gh release view` transient API 5xx)* | **Yes** | No GitHub Release exists yet. Fix underlying issue (if validation failed) or re-run the failed workflow job (`gh run rerun <run_id> --failed`). |
| **2. Failure after draft release creation (zero assets uploaded)** | **Yes** | Preflight detects the draft with empty asset list, uploads the verified artifact set + `SHA256SUMS.txt`, re-verifies remote counts/checksums, and publishes (`--draft=false`). |
| **3. Failure during partial asset upload to a draft** | **Yes** | Preflight downloads already-uploaded assets, compares SHA-256 against `SHA256SUMS.txt`, skips matching assets without overwriting, uploads **only** missing assets, re-verifies all assets, and publishes. |
| **4. Failure during local or remote checksum verification** | **Investigate First** | If local `sha256sum -c SHA256SUMS.txt` fails, re-run from scratch (`gh run rerun <run_id>` — full workflow, not only publish job). If a **remote** existing asset fails checksum comparison, automated recovery **stops immediately without overwriting**. |
| **5. Failure after release publication completes** *(e.g. post-publish step or duplicate workflow trigger)* | **Safe Rerun** | Preflight verifies `tagName`, all expected assets, and matching SHA-256 checksums on the existing published release, and exits `0` (`already_published_verified`) without mutating title, notes, tag, or assets. |
| **6. Checksum mismatch, duplicate/extra assets, wrong tag/`isPrerelease` metadata, or published release missing assets** | **No — Manual Only** | Automated recovery fails loudly and refuses to overwrite or delete remote assets or alter an already-published release. A maintainer must inspect manually. |

### Safe Workflow Rerun Procedure

1. Inspect the workflow run and current remote release state:
   ```bash
   gh run view <run_id> --log-failed
   gh release view vX.Y.Z --json tagName,isDraft,isPrerelease,url,assets
   ```
2. Verify remote asset hashes against the workflow artifact `SHA256SUMS.txt`:
   ```bash
   gh release download vX.Y.Z -D /tmp/check_vX.Y.Z
   (cd /tmp/check_vX.Y.Z && sha256sum -c SHA256SUMS.txt)
   ```
3. **If the release is a clean draft or already complete with matching checksums**, safely rerun the workflow:
   ```bash
   gh run rerun <run_id> --failed
   ```
4. **If manual intervention is required** *(checksum mismatch, rogue extra/duplicate asset, or incomplete published release)*:
   - Never force-overwrite assets on an immutable published release or push a moved tag.
   - If the corrupted asset sits on an unpublished **draft** only, delete/replace the corrupted draft asset manually after verifying root cause, or discard the draft and cut a clean forward patch release (`vX.Y.(Z+1)`).
   - If the release was already **published** with corrupted/incomplete assets, treat `vX.Y.Z` as compromised in release notes, fix forward, and release `vX.Y.(Z+1)`.

---

## 7. External Distribution Approval (PyPI & Agensi.io)

Automated workflows **never** publish to PyPI or upload skills to Agensi.io.
- **PyPI Publishing**: Requires explicit maintainer review of built `.whl`/`.tar.gz` artifacts from the GitHub Release and manual/trusted publication sign-off.
- **Agensi.io Skill Marketplace**: Requires explicit maintainer approval and verification of the GitHub Release `repository-qa.zip` checksum (`SHA256SUMS.txt`) and listing pricing/metadata before manual upload.

---

## 8. Release History

| Tag | Commit SHA | Summary & Notes |
| :--- | :--- | :--- |
| **`v0.2.1`** | *Pending tag on `main`* | Security & packaging patch release: enforces `PolicyEngine.validate_source_read()` sharing active `RepositoryScanner` (`secret_patterns`, `.env`/`.env.*`, Windows separators/drive paths, case variations, normalized symlinks, and first-4KB private-key header check) across MCP and agent direct reads; updates MCP startup docs for unset `GEMINI_API_KEY`; normalizes cross-platform POSIX ZIP entry ordering; updates `repository-qa` optional MCP install pin to `v0.2.1`. |
| **`v0.2.0`** | `41888989eab3b7cdebcfca62a7a581958d712800` | Antigravity MCP server integration (11 tools, token-gated writes, sandboxed repair isolation), Gemini Embedding 2 (`gemini-embedding-2`) migration with `types.Content` batching & `code retrieval` asymmetry, atomic vector-cache rebuild safeguards, and version `0.2.0` metadata alignment. *Note: Post-`v0.2.0` PR #11 merged portable `skills/repository-qa/` (`dec26fa`) pinned to `v0.2.0`.* |
| **`v0.1.0`** | `ee3e2734ad0dd561a98481bb7783689d0b1174b4` | Initial CLI release: AST ingestion & incremental indexer, hybrid FAISS/BM25 retrieval, grounded Gemini Q&A, golden evaluation gates, diff proposals, ReAct coordinator, and disposable repair sandbox. |
