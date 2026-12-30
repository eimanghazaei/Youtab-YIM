# Component checks and open milestones

[فارسی](components-FA.md)

Base and rollback point 80b9f5b. This report covers partial work for M06–M12 and the M13 release decision. Changes are in src/{retrieval,compiler,money,receipt,validate,packs,lib}.rs, tests/{control,packs}.rs and examples/profile.rs. The independent language and speech reports are [here](text-baseline.md) and [here](M03.md).

## M06 | Paired audio baseline, 2026-12-30

Run `cargo test --release --locked --test paired paired_fleurs -- --ignored --nocapture` on Windows x64 CPU with [FLEURS dev](encoders.md) and [full 1500](mixed.md). Rollback point `58ce022`. In `tests/paired.rs` compare the same 12 recordings per language against their 12 text references. Use the original en-fa model in file mode. Mean-pool 512-dimensional states and normalize each vector. Compare the encoded transcript, direct acoustic states and equal-weight fusion by cosine. Ties take the worst rank. The manifest, WAV decoder and edit distance moved from `src/acoustic/validation.rs` into `src/acoustic/validation/fleurs.rs`.

Each retrieval cell gives Top-1 and Recall@5 hit counts separated by a slash, both out of 12. WER is edit count over reference words for the transcript only. Paired p95 is the slowest of 12 complete feature, recognition, text and fusion passes in ms, excluding I/O, model loading, reference encoding and ranking. Concurrent builds may affect timing.

| Language | WER | Transcript hits | Direct hits | Fused hits | p95 ms |
|---|---|---|---|---|---|
| fa | 43/255 (16.86%) | 12/12 | 1/4 | 10/11 | 2758 |
| en | 27/271 (9.96%) | 12/12 | 1/5 | 9/12 | 1289 |
| nl | BLOCKED | — | — | — | — |

**PASS for measurement, M06 open.** Fusion lost two and three first-place hits. Do not enable it. Independent speech and text representations have no learned alignment here. FLEURS has no product intent, field or prohibition labels. Intent errors, semantic exact match, F1, coverage, abstention and calibration remain unknown. Dutch requires original speech FP32. Next obtain independent paired commands with separate speakers, scenarios and paraphrase families. Keep dev recordings out of training and release packages.

Formatting, check, Clippy, security, smoke and 52 root tests passed. Nine were ignored by default, including the paired test run separately above. Largest project source 496 lines. OWASP 2025 review for this local test follows.

| Control | Evidence |
|---|---|
| A01, A02 | Fixed local resources, reparse checks, offline only |
| A03, A08 | No new dependencies, pinned FP32 packs, vocabulary, TSV and WAV digests |
| A04, A07 | No credentials, identity or operations in scope |
| A05, A06 | Typed decoding, unique reference, byte and 2048-state limits |
| A09, A10 | Aggregate logs only, reject missing pairs, empty or nonfinite states and unsupported weights |

## Scope by milestone

| Milestone | Executed | Outstanding |
|---|---|---|
| M06 | Finite normalized 512-element vectors, cosine and equal-weight fusion | Train speech adapter and measure paired alignment. The initial test vectors were synthetic. See the real baseline above. |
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
