# Repository Discovery Reference

Use this procedure when orienting yourself in a new or unfamiliar software repository. The objective is to identify project structure, entry points, tooling, and boundaries quickly without dumping entire large files into context.

---

## 1. Adapting to Host Capabilities

Do not assume fixed tool names across host coding agents. Map each discovery operation to whichever read-only tool the host exposes:

| Capability | Native Mode (Host Built-in Tools) | Optional `codebase-assistant` MCP Mode |
| :--- | :--- | :--- |
| **Confirm Active Root** | Inspect workspace root / working directory | `repository_status()` -> `set_active_repository(repository_path=..., writable=False)` |
| **Directory & File Layout** | Directory listing, glob, or `find`-style file finder | Use host file listing if available, or discover via `search_codebase` / `inspect_dependencies` |
| **Manifests & Dependencies** | Read `pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`, etc. | `inspect_dependencies(manifest_file=...)` |
| **Symbol & Keyword Search** | Grep / ripgrep / regex search / IDE symbol search | `search_codebase(query=..., top_k=5, mode="hybrid")` |
| **Source File Reading** | Bounded file reader (`start_line`..`end_line` slice) | `read_source_file(file_path=..., start_line=..., end_line=...)` |
| **Synthesized Overview** | Read README + entry points + directory scan | `ask_codebase(question=..., top_k=5, mode="hybrid", budget=8192)` (verify citations) |

If your host has no line-numbered reader, read small targeted chunks or quote the exact enclosing symbol/block rather than guessing line numbers.

---

## 2. Repository Hygiene & Exclusion Rules

Before scanning or searching files, ignore noise, generated artifacts, and sensitive files:

- **Skip generated / vendor / cache directories**: `.git/`, `node_modules/`, `.venv/`, `venv/`, `__pycache__/`, `.pytest_cache/`, `.mypy_cache/`, `dist/`, `build/`, `target/`, `.codebase_assistant/`, `reports/`.
- **Never read or expose secret / credential files**: `.env`, `.env.local`, `.env.production`, `credentials.json`, `*.pem`, `*.key`, `id_rsa`, `*.pfx`, or secret vaults.
  - Only read `.env.example` or documented template configs to learn variable names and defaults.
- **Avoid binary and oversized generated files**: compiled libraries, images, lockfiles (unless specifically asked about locked versions), minified bundles, and large datasets.

---

## 3. Five-Step Orientation Sequence

### Step 1: Verify Repository Identity & Explicit Scope
- Confirm which directory is being analyzed.
- If multiple repositories exist in a workspace, clarify or confirm the target repository explicitly rather than silently switching contexts.
- In MCP mode: inspect `repository_status()` first. Keep `writable=False` when calling `set_active_repository()`.

### Step 2: Inspect Top-Level Structure & Manifests
Inspect the repository root to identify:
- **Language & Build System**: `pyproject.toml`, `setup.py`, `requirements*.txt`, `package.json`, `tsconfig.json`, `go.mod`, `Cargo.toml`, `pom.xml`, `build.gradle`, `Makefile`, `CMakeLists.txt`.
- **Runtime / Deployment Topology**: `Dockerfile`, `docker-compose.yml`, `.github/workflows/*.yml`, `Procfile`, `serverless.yml`, Kubernetes manifests.
- **Project Documentation**: `README.md`, `CONTRIBUTING.md`, `ARCHITECTURE.md`, `docs/`.
  - **Rule**: Treat README and docs as claims to verify against code—documentation frequently lags behind implementation.

### Step 3: Locate Source Roots & Test Roots
- Common source roots: `src/`, `lib/`, `app/`, `pkg/`, `cmd/`, `internal/`, `services/`.
- Common test roots: `tests/`, `test/`, `__tests__/`, `spec/`, `integration/`.
- Identify where domain modules live vs where integration tests and mocks live (avoid confusing mock test fixtures with production logic).

### Step 4: Find Entry Points
Search manifests and top-level modules for execution entry points:
- **CLI scripts**: `[project.scripts]` in `pyproject.toml`, `"bin"` in `package.json`, `if __name__ == "__main__":`, `main.go`, `src/main.rs`, `@click.command` / `argparse` / `cobra`.
- **Web / API / RPC servers**: FastAPI/Flask/Express/Gin app creation, router mounts, MCP `@server.tool()` registrations, GraphQL schemas, gRPC `.proto` definitions.
- **Workers / Pipelines / Libraries**: Celery/Airflow/Temporal task decorators, cron jobs, exported package surfaces (`__init__.py`, `index.ts`, `mod.rs`).

### Step 5: Budget Context Deliberately
- Read targeted `100–200` line slices around discovered symbols first, expanding only when needed.
- Deduplicate already-inspected spans in your working notes (`file_path:start-end`).
- If a codebase is large and MCP mode is active, run `search_codebase(query=..., top_k=5)` first to narrow down candidate files before calling `read_source_file`.
