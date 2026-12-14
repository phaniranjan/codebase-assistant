# Dependency, Symbol & Configuration Tracing Reference

Use this guide when locating symbols and their callers, tracing package/module dependencies, or tracking how configuration values flow through a repository.

---

## 1. Locating Symbols and All Call Sites

A single text search for `foo` is rarely enough. Verify exact symbol identity across four stages:

1. **Definition**: Locate the class, function, method, type, or constant definition and read its full signature, type annotations, defaults, and decorators.
2. **Re-Exports & Aliases**: Check barrel/package files (`__init__.py`, `index.ts`, `mod.rs`) to see if consumers import it under a shorter path or alias (`from pkg import Client as ApiClient`).
3. **Callers & References**:
   - Search imports of the module/symbol first, then usages inside those files.
   - Distinguish **runtime production callers** from **unit/integration tests**, **documentation examples**, and **dead/commented code**.
   - Avoid naming-collision mistakes: if two classes both define `.run()` or `.search()`, inspect the variable's type or instantiation before claiming a call site invokes the target implementation.
4. **Inheritance & Overrides**: Check subclasses (`super()`, overridden methods) or interface implementations so callers invoking through a base interface aren't missed.

---

## 2. Package & External Dependency Inspection

### Reading Manifests Safely
Inspect standard dependency declarations (or use `inspect_dependencies()` in optional MCP mode):
- **Python**: `pyproject.toml`, `requirements*.txt`, `setup.py`, `setup.cfg`, `Pipfile`, `poetry.lock`, `uv.lock`
- **JavaScript / TypeScript**: `package.json` (`dependencies`, `devDependencies`, `peerDependencies`, `optionalDependencies`)
- **Other Ecosystems**: `Cargo.toml`, `go.mod`, `pom.xml`, `build.gradle`, `Gemfile`

### Verification Rules
- **Distinguish Dependency Categories**: Clearly separate required core runtime dependencies from optional extras (e.g., `[project.optional-dependencies]`), dev/linting tools (`pytest`, `mypy`, `black`), and evaluation/benchmark packages.
- **Verify Actual Usage in Code**: A package declared in a manifest might be unused, conditionally imported inside `try ... except ImportError`, or only used in tests. Confirm actual import sites before calling a library an active runtime dependency.
- **Integration Boundaries**: For each active external SDK (database driver, HTTP client, AI/LLM SDK, queue client), cite both:
  1. Where it is declared in the manifest.
  2. Where wrapper/adapter code initializes and invokes it (including credentials, client options, retries, and fallbacks).

---

## 3. Tracing Configuration Values & Environment Variables

When a developer asks *"What controls setting X?"* or *"How does `GEMINI_API_KEY` or `timeout` propagate?"*:

1. **Locate Config Schema & Templates**:
   - Check settings modules (e.g., `config.py`, `settings.ts`, `BaseSettings`, `@ConfigurationProperties`), `.env.example`, and default config files (`*.yaml`, `*.toml`, `*.json`).
   - Record exact variable names, types, defaults, and aliases.
2. **Determine Precedence & Override Order**:
   - Inspect how values are resolved at runtime (e.g., CLI flag > explicit function argument > `os.environ` > settings object / `.env` > hardcoded default).
   - Never assume an env var overrides a CLI flag or vice versa without reading the resolution code.
3. **Trace Consumers**:
   - Search every reference to both the settings field (e.g., `settings.timeout`) and raw env var lookups (`os.environ.get(...)`, `os.getenv(...)`, `process.env.*`).
4. **Verify Failure & Fallback Behavior**:
   - Note what happens when a value is missing, malformed, or out-of-range: does the app **fail fast** (raise exception / exit non-zero), **clamp**, or **fall back** to another behavior (and whether fallback requires an explicit flag)?
   - Cite the exact lines enforcing that behavior.
