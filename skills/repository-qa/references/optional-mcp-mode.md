# Optional RAG / MCP Mode Reference (`codebase-assistant`)

When a coding agent is connected to a `codebase-assistant` MCP server exposing its read-only retrieval and Q&A tools, `repository-qa` can leverage indexed search and grounded Q&A alongside source inspection.

> **Strictly Optional**: In **Native Mode**, `repository-qa` works out of the box using only the host agent's native read-only file/search tools—no Python environment, package install, API key, or MCP server is needed. Only call MCP tools when they are visibly present in your active toolset.

---

## 1. Live MCP Mode vs. Mock MCP Mode

Always run `repository_status()` first to verify whether the connected MCP server is running in **Live** or **Mock** mode:

| Mode | Status Indicator | How It Operates | Suitability for Repository Q&A |
| :--- | :--- | :--- | :--- |
| **Live MCP Mode** | `LIVE GEMINI` | Uses `GeminiEmbeddingProvider` (`gemini-embedding-2`, app-configured `output_dimensionality=768` from model's 128–3072 range; native model default is 3072; 8,192 input token limit) + Okapi BM25 (RRF fusion) + `GeminiClient` (`gemini-2.5-flash` / `gemini-2.5-pro`). | **Production semantic Q&A**: Full hybrid retrieval and grounded synthesis with clamped citations. Still verify complex multi-file flows with `read_source_file`. |
| **Mock MCP Mode** | `OFFLINE MOCK` | Started with `--mock` (or `--allow-fallback` after credential failure). Uses `MockEmbeddingProvider` (deterministic hashes) and `MockGeminiClient` (placeholder replies). | **Protocol & CI testing ONLY**: Deterministic hash vectors are **not** semantic search, and mock answers are **not** real comprehension. Switch to `search_codebase(mode="sparse_only")` + `read_source_file` and inspect code directly. |

---

## 2. Read-Only MCP Tool Contracts

Restrict usage within `repository-qa` to these read-only tools:

| Tool | Parameters & Defaults | Contract & Read-Only Usage |
| :--- | :--- | :--- |
| `repository_status` | *(none)* | Returns active repository path, chunk count, vector count, execution mode (`LIVE GEMINI` vs `OFFLINE MOCK`), model name, and `is_writable`. |
| `set_active_repository` | `repository_path`, `cache_dir=None`, `writable=False` | Canonicalizes `repository_path` via `realpath`, rejects symlink escapes, stores index/cache externally, and synchronizes chunks + vectors. Keep `writable=False`. Never silently switch repos without user intent. |
| `search_codebase` | `query`, `top_k=5`, `mode="hybrid"` | Searches indexed AST/text chunks (`hybrid`, `dense_only`, or `sparse_only`). Returns file paths, line spans, symbol names, scores, and code snippets. |
| `read_source_file` | `file_path`, `start_line=None`, `end_line=None` | Reads line-numbered file slices strictly inside the active repository boundary; rejects `..` traversal, symlink escapes, `.env`/`.env.*`, configured `secret_patterns`, and private key blocks. |
| `ask_codebase` | `question`, `top_k=5`, `mode="hybrid"`, `budget=8192` | Executes `CodebaseQAEngine` (`HybridRetriever` -> `ContextAssembler` -> `GroundedPromptBuilder`) and returns grounded answers with line citations clamped to included chunks. |
| `inspect_dependencies` | `manifest_file=None` | Reads root dependency manifests (`pyproject.toml`, `requirements.txt`, `package.json`, `setup.py`, `Pipfile`, `environment.yml`) or a validated `manifest_file` path. |

### Out-of-Scope Tools
A `codebase-assistant` MCP server may also register `propose_code`, `propose_tests`, `investigate_task`, `repair_code`, and `apply_approved_patch`.
- **Do not invoke write, test-execution, or patch tools** while operating under `repository-qa`.
- Per actual server behavior, `apply_approved_patch` does not accept model-generated confirmation strings (e.g., `confirmation="CONFIRM_APPLY"`) as authorization; it requires a server-issued `auth_token` or writes a `.diff` externally for manual `git apply`. Never describe model confirmation strings as human approval.

---

## 3. Verified Git-Based Installation Procedure

> **Distribution & Release Dependency**: `codebase-assistant` is **not published on PyPI** (installing from PyPI via bare `pip install "codebase-assistant[mcp,ai]"` will fail). Live MCP Mode using `gemini-embedding-2` and direct-read `secret_patterns` enforcement requires release tag **`v0.2.1`** (or later) from the public GitHub repository (`https://github.com/phaniranjan/codebase-assistant.git`), rather than earlier `v0.1.0` or pre-hardening `v0.2.0` tags.

### Option A: Direct Git Install in a Fresh Virtual Environment (Verified)
Requires **Python >= 3.10** and **Git**:

```bash
# 1. Create and activate an isolated virtual environment
python3 -m venv .ca-mcp-venv
source .ca-mcp-venv/bin/activate      # Windows PowerShell: .\.ca-mcp-venv\Scripts\Activate.ps1

# 2. Install from Git pinned to the v0.2.1 release tag
pip install "codebase-assistant[mcp,ai] @ git+https://github.com/phaniranjan/codebase-assistant.git@v0.2.1"
```

### Option B: Clone & Editable Install (For Contributors)

```bash
git clone https://github.com/phaniranjan/codebase-assistant.git
cd codebase-assistant
git checkout v0.2.1
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[mcp,ai]"
```

### 4. MCP STDIO Client Configuration & Gemini Credentials

Configure your MCP-capable client to launch the server over **STDIO** using the **absolute path** to the virtualenv Python binary (`stderr` carries logs; `stdout` stays clean JSON-RPC):

```json
{
  "mcpServers": {
    "codebase-assistant": {
      "command": "/absolute/path/to/.ca-mcp-venv/bin/python",
      "args": ["-m", "codebase_assistant.mcp_server"],
      "env": {
        "GEMINI_API_KEY": "${GEMINI_API_KEY}"
      }
    }
  }
}
```

- **Windows native path**: Use `"C:\\path\\to\\.ca-mcp-venv\\Scripts\\python.exe"`.
- **WSL from Windows**: Invoke via `"command": "wsl"`, `"args": ["-d", "<Distro>", "/path/to/.ca-mcp-venv/bin/python", "-m", "codebase_assistant.mcp_server"]`.
- **Credentials safety**: Never hardcode an actual `GEMINI_API_KEY` inside tracked config files; set it in your shell/user environment.
- **Live Gemini Credentials**:
  - Live mode (`LIVE GEMINI`) requires a valid `GEMINI_API_KEY` for `GeminiEmbeddingProvider` (`gemini-embedding-2`, configured by the application with `output_dimensionality=768` from the model's supported 128–3072 range, whose native model default is 3072; 8,192 input token limit) and `GeminiClient` (`gemini-2.5-flash` / `gemini-2.5-pro`).
- **Index Compatibility & Re-Indexing**:
  - Local vector indexes store an embedding fingerprint (`provider`, `model_name`, `dimension`, `task_format`). Existing caches built with an older embedding model or dimension are never silently reused across incompatible vector spaces; `set_active_repository` automatically triggers a vector rebuild when the fingerprint differs (and CLI workflows require `codebase-assistant embed --rebuild`).
- **Startup & Fail-Closed Behavior**:
  - **When `GEMINI_API_KEY` is unset** (and `--mock` is omitted), `python -m codebase_assistant.mcp_server` / `codebase-assistant mcp` defaults `is_live` to `False` and starts in **`OFFLINE MOCK`** mode rather than failing at process startup.
  - **When live mode is enabled** (via `GEMINI_API_KEY` or explicit `is_live=True`) and provider initialization fails, the server fails closed with `RuntimeError` unless `--allow-fallback` is passed (`codebase-assistant mcp --allow-fallback`). Note that `google-genai` client credentials are validated lazily on the first API call (`set_active_repository` / `ask_codebase`), where invalid keys raise errors without falling back to mock.
  - Use `codebase-assistant mcp --mock` to force offline deterministic mock mode explicitly for testing.
