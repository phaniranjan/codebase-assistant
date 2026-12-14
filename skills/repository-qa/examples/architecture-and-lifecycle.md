# Example: Architecture Overview & Request Lifecycle Tracing

**User Question:**
> "Explain the architecture of this repository and trace how an incoming Q&A request flows from entry point to grounded response."

---

## 1. Investigation Trace (How the Agent Explores)

### In Native Mode (Default)
1. **List root directory & manifests**: Inspect `pyproject.toml`, `README.md`, and `src/` to map domains and find CLI/server entry points.
2. **Search entry points**: Search for command handlers or route decorators (e.g., `def ask` or `@app.post`) to find where requests enter.
3. **Trace forward across modules** (reading `100–200` line slices at each hop):
   - CLI / HTTP handler -> input parsing & validation
   - Engine / service layer -> retriever / context assembler
   - Prompt builder -> external client adapter
   - Response parser / citation validator -> output formatter

### In Optional MCP Mode (When Exposed)
1. Call `repository_status()` -> verify active repo and whether mode is `LIVE GEMINI` or `OFFLINE MOCK`.
2. Call `search_codebase(query="request handler Q&A ask", top_k=5)` -> locate entry point and engine modules.
3. Call `ask_codebase(question="How does an ask request flow from entry point to citation output?")` to gather candidate grounded references.
4. Cross-check every hop with `read_source_file(file_path=..., start_line=..., end_line=...)` to verify exact control flow and error handling.

---

## 2. Example Grounded Response Format

### Verified Facts
1. **Modular Layering**:
   - **Ingestion (`src/pkg/ingestion/`)**: Scans workspace files, extracts symbols, chunks code, and tracks file hashes in an external cache (`[src/pkg/ingestion/indexer.py:24-88]`).
   - **Retrieval (`src/pkg/retrieval/`)**: Combines sparse keyword scoring and dense vector similarity with token-budgeted context assembly (`[src/pkg/retrieval/hybrid.py:70-179]`).
   - **Reasoning & Citations (`src/pkg/llm/`)**: Builds a prompt separating instructions from untrusted code blocks, calls the model client, and validates returned `[file:start-end]` spans (`[src/pkg/llm/qa.py:112-184]`).
2. **End-to-End Request Lifecycle**:
   1. **Entry (`[src/pkg/cli.py:190-228]`)**: Parses the user question, retrieval mode, and token budget; initializes providers (failing non-zero if live credentials are invalid unless fallback is requested).
   2. **Retrieval (`[src/pkg/llm/qa.py:123]`)**: Invokes `retriever.search(query, top_k, mode)` to fetch top candidate chunks.
   3. **Context Assembly (`[src/pkg/retrieval/context_assembler.py:56-135]`)**: Deduplicates identical `(file_path, start_line, end_line)` spans and packs chunks greedily until the remaining token budget is reached.
   4. **Grounding Envelope (`[src/pkg/llm/prompts.py:36-51]`)**: Wraps retrieved chunks inside `<UNTRUSTED_REPOSITORY_CONTEXT>` tags alongside anti-hallucination instructions.
   5. **Generation & Citation Validation (`[src/pkg/llm/qa.py:163-173]`)**: Sends the prompt to the configured LLM client and clamps extracted citations to the verified line boundaries of included chunks (`[src/pkg/llm/prompts.py:54-140]`).

### Reasoned Inferences
- Inferred from `ContextAssembler.assemble()` reserving envelope tokens before packing chunks (`[src/pkg/retrieval/context_assembler.py:76-81]`) that long user queries slightly reduce the budget available for retrieved code chunks.

### Unknowns / Evidence Gaps
- **Runtime Latency & Network Retries**: External SDK retry policies inside the third-party provider library were not inspected because only local wrapper modules are present in this repository.
