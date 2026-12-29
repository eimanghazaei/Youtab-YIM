# Component checks and open milestones

[فارسی](components-FA.md)

Base and rollback point 80b9f5b. This report covers partial work for M06–M12 and the M13 release decision. Changes are in src/{retrieval,compiler,money,receipt,validate,packs,lib}.rs, tests/{control,packs}.rs and examples/profile.rs. The independent language and speech reports are [here](text-baseline.md) and [here](M03.md).

## Scope by milestone

| Milestone | Executed | Outstanding |
|---|---|---|
| M06 | Finite normalized 512-element vectors, cosine and equal-weight fusion | Train speech adapter and measure paired alignment. The test vectors are synthetic. |
| M07 | Topological ordering of four annotated nodes and cycle rejection | Extract relationships and condition scope from speech and text. |
| M08 | Dynamic insertion, bounded exact search, BM25, reciprocal rank fusion, version mismatch and empty results | Evaluate trained embeddings and reranking on real similar capabilities. Synthetic hits do not establish accuracy. |
| M09 | Ordered typed operations, schema, dependencies, references, constraints and evidence validation | Full semantic agreement with the request and all seven levels on learned outputs. |
| M10 | Two-decimal checked arithmetic, in-memory authorization and receipt tests | Durable transaction support, trusted external identity and recovery across restarts. No real executor exists. |
| M11 | Index activation, isolation, compatible versions and rollback for fa, nl and en | Full packs, code-switching, fourth language and forgetting measurements. |
| M12 | CPU component timing below | Full model, queue and memory benchmarks, CUDA, Metal and derived FP16. |
| M13 | BLOCKED for production | Independent held-out evaluation, clean installation, restoration and offline release qualification. No deployment. |

The mock harness is scoped to one request. It requires a source, an understood status, no unresolved fields, an explicit allowlist, an unexpired matching approval and prior dependency receipts. It denies prohibitions and cancellation. The plan hash includes the complete annotated input and DSL version. A successful replay returns the stored receipt. The harness is separate from the CLI. Its in-memory state and caller-supplied test principal cannot authorize actual effects.

## Reproduction and observed results

Use the [local M01 environment](M01.md) on Windows x64, Rust 1.99.0, AMD64 family 25 model 80. The last test command needs the private local weight snapshot.

```powershell
cargo fmt --check
cargo check --locked
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo run --release --offline --locked --example profile
cargo test --release --offline --locked -- --ignored --nocapture
```

PASS locally for 27 standard tests and both separate local FP32 tests. Maximum source length 270 lines. Release timings measure the first call and nearest-rank p95 of 200 warm calls. The language and invoice rows time in-memory parsing, validation, compilation and serialization of labeled examples. The last row uses 1,000 synthetic capability descriptions and a precomputed hashed query. The timings exclude startup, model inference, IO and tool execution.

| Input | First µs | Warm p95 µs |
|---|---:|---:|
| fa | 108 | 11.6 |
| nl | 12 | 11.2 |
| en | 11 | 11.2 |
| invoice | 32 | 10.2 |
| 1,000 | 962 | 850.2 |

## OWASP 2025 review

| Risk | Status and evidence |
|---|---|
| A01 | PASS denial by default, prohibited operation, cancelled ID and missing receipt tests. |
| A02 | PASS offline defaults. No external actions or live account credentials. |
| A03 | PASS existing pinned dependency set. No new crate. |
| A04 | PASS SHA-256 for plan comparison. No signature or credential claim. |
| A05 | PASS typed arithmetic and bounded capability IDs. No command execution. |
| A06 | PASS 128 graph nodes and receipts, 1,000 documents, 512 dimensions, bounded query terms. |
| A07 | PASS expiry, subject mismatch and recipient substitution tests in the harness only. |
| A08 | PASS stale index and incompatible schema rejection, snapshot rollback. |
| A09 | PASS timings and test outcomes only. Persistent production logging is out of scope. |
| A10 | PASS cycle, overflow, replay and missing prerequisite tests. No real timeouts simulated. |
