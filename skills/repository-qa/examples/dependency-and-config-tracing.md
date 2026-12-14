# Example: Symbol Callers, Dependencies & Config Value Tracing

**User Question:**
> "Where is `DEFAULT_TIMEOUT` defined, which config sources can override it, which modules use it, and what third-party packages does this service depend on?"

---

## 1. Investigation Trace

### Stage A: Dependency & Integration Boundary Inspection
- **Native Mode**: Read `pyproject.toml` (or `package.json`, `go.mod`, `Cargo.toml`) directly; search `import` statements to verify which listed dependencies are core runtime requirements vs optional extras or test-only dependencies.
- **Optional MCP Mode**: Call `inspect_dependencies()` and `search_codebase(query="settings timeout import client", mode="sparse_only")`, followed by `read_source_file(...)` on matched files.

### Stage B: Config Precedence & Symbol Callers
1. Search for `DEFAULT_TIMEOUT` and related settings fields (e.g., `timeout_seconds`, `REQUEST_TIMEOUT`).
2. Read the configuration loader to trace precedence (`CLI arg` vs `environment variable` vs `config file` vs `default`).
3. Search all callers instantiating the client or reading the setting field, distinguishing production call sites from test fixtures.

---

## 2. Example Grounded Response Format

### Verified Facts
1. **Configuration Definition & Precedence**:
   - Defined in `Settings.command_timeout_seconds` with a default of `30.0` seconds (`[src/app/config.py:41-44]`), mapped from environment variable `COMMAND_TIMEOUT_SECONDS` (also documented in `[.env.example:14]`).
   - Explicit constructor/CLI arguments take precedence over settings: callers may pass `command_timeout_seconds=...`; when `None`, the service falls back to `get_settings().command_timeout_seconds` (`[src/app/runner.py:38-49]`).
2. **Active Production Callers**:
   - `ToolExecutor.__init__` stores `self.timeout_seconds` (`[src/app/tools.py:44-52]`) and passes it to `subprocess.run(..., timeout=self.timeout_seconds)` (`[src/app/tools.py:512]`).
   - Unit tests verify timeout enforcement explicitly by passing `command_timeout_seconds=0.5` (`[tests/unit/test_runner.py:88-96]`).
3. **Dependencies & External Integration Boundaries (`[pyproject.toml:15-42]`)**:
   - **Core Runtime Dependencies**: `pydantic` (schema validation), `pydantic-settings` (env loading), `click` (CLI routing), `rich` (terminal formatting).
   - **Optional Runtime Extras**: `[ai]` adds `google-genai`, `faiss-cpu`, `numpy`; `[mcp]` adds `mcp`. Missing optional packages raise explicit `ImportError` installation hints when the corresponding feature is invoked (`[src/app/server.py:380-383]`).
   - **Dev / Evaluation Only**: `pytest`, `black`, `isort`, `mypy`, and evaluation frameworks are isolated under `[dev]` and `[eval]`, not imported by core runtime modules.

### Reasoned Inferences
- Because `COMMAND_TIMEOUT_SECONDS` is parsed into a Pydantic float field at settings initialization (`[src/app/config.py:41-44]`), an unparseable non-numeric env var will fail during settings instantiation rather than silently reverting to `30.0`.

### Unknowns / Evidence Gaps
- **Deployment Env Overrides**: Actual environment values configured in external deployment manifests (e.g., Kubernetes ConfigMaps or CI runner secrets) are outside this repository and cannot be verified here.
