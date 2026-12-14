# Architecture Analysis & Execution-Flow Reference

Use this guide when asked to explain how a system is architected, how modules fit together, or how a request/feature executes end-to-end across multiple files.

---

## 1. Partitioning the Repository into Domains

Group files by architectural responsibility rather than listing directories alphabetically:

1. **Ingress / Transport Layer**: CLI commands, HTTP endpoints, RPC/MCP handlers, event listeners, webhooks.
2. **Orchestration / Application Layer**: Controllers, coordinators, workflows, state machines, command buses.
3. **Domain / Core Logic**: Business rules, pipelines, parsers, retrievers, calculators, validators.
4. **Data, State & External Adapters**: Database clients, ORM models, file/object storage, caches, vector indexes, external HTTP/AI SDK wrappers.
5. **Cross-Cutting Concerns**: Configuration loading, authentication/authorization/policy checks, logging/telemetry, error hierarchies, retry/timeout controls.
6. **Verification & Tooling**: Unit/integration tests, evaluation harnesses, fixtures, CI workflows.

For each domain, identify:
- **Public interface**: What functions/classes/types other domains import.
- **Owned state**: In-memory registries, caches, files, or database tables it mutates.
- **Invariants**: Assumptions enforced at the boundary (e.g., read-only paths, token budgets, auth checks).

---

## 2. Tracing Execution Flows Across Files

When asked *"How does X work end-to-end?"* or *"Trace the API request lifecycle"*, avoid summarizing each file in isolation. Connect every hop in order:

### Forward Trace (Entry Point -> Output)
1. **Trigger / Entry Point**: Locate the CLI command, HTTP route, RPC handler, or exported API entry point.
2. **Input Parsing & Validation**: Trace schema parsing (e.g., Pydantic, Zod, serializers), path normalization, and early rejections.
3. **Security / Policy / Auth Gate**: Note authentication, permission checks, allowlists, or read-only guards executed before business logic.
4. **Coordination / Routing**: Follow service injection, factory construction, or coordinator dispatch (`interface` -> concrete class wired at startup).
5. **Core Execution Loop / Pipeline**: Trace transformations, loops, retry/stopping criteria, caches, or storage/network calls.
6. **Return Value & Side Effects**: Identify response serialization, written caches/artifacts, cleanup/rollback handlers, and mapped HTTP/CLI error codes.

### Backward Trace (Symptom / Output -> Cause)
Use when investigating why a test fails, where an error message originates, or how a field gets populated:
1. Search for the exact error string, exception class, HTTP status, or output key.
2. Read the raising/returning site and inspect all conditional guards leading to it.
3. Walk upward through callers (tests -> handlers -> helpers -> config) until you find what feeds the condition.

### Resolving Indirection & Dynamic Dispatch
Codebases frequently separate interface from implementation via:
- **Abstract base classes / Protocols / Interfaces**: Search for subclasses or implementations (`class Foo(Bar)` / `implements Bar`).
- **Dependency injection / Factories**: Inspect container setup, FastAPI `Depends(...)`, constructors, or server builders where concrete classes are instantiated.
- **Registries & Decorators**: Inspect `@app.get`, `@cli.command`, `@server.tool`, plugin entry points, or dict dispatch tables.
- **Hooks & Middleware**: Check middleware ordering (`app.add_middleware`, WSGI/ASGI wrappers, pre/post request hooks) because auth, logging, or error handling often happens outside the route handler itself.

---

## 3. Identifying Integration & Trust Boundaries

Pay special attention to where execution crosses out of the process or trust zone:
- **External Services**: Third-party SDKs, REST/gRPC clients, LLM providers, databases, message queues (note timeouts, retries, fallbacks, and error handling).
- **Filesystem Boundaries**: Where paths are canonicalized, sandboxed, read-only vs writable, or written to temp/cache directories.
- **Trust Boundaries**: Where untrusted inputs (user input, HTTP bodies, repository source files, tool outputs, subprocess logs) enter validation, sanitization, or prompt templates.

---

## 4. Recommended Presentation Structure

For architecture or flow questions, present your findings concisely:
1. **High-Level Summary**: 2–4 sentences describing the overall pattern and key components.
2. **Component / Boundary Map**: Key modules and their roles (table or short list with citations).
3. **End-to-End Trace**: Numbered step-by-step flow across files (`Step 1 -> Step 2 -> ...`), citing `[file:start-end]` at every hop.
4. **Error, Fallback & Edge Paths**: Notable stopping conditions, fail-closed guards, or side effects observed in code.
5. **Verified vs Inferred / Gaps**: Clearly flag any dynamic runtime behavior or uninspected module that could not be confirmed statically.
