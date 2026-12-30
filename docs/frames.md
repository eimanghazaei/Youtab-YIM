# M05 | Text frames, 2026-12-30

[فارسی](frames-FA.md) · [Baseline](mixed.md)

**FAIL. Keep the existing models.** Only the offline example uses the experimental hybrid. It improved joint matches in each language but lost intent hits and slot F1 in all three. No training, promotion, test tuning or change to the original encoder, M05 heads or product CLI. Rollback reference `bbbc38c`.

`src/understanding.rs` and `src/understanding/` split clauses and return intent candidates, prohibition evidence, clarification and half-open UTF-8 byte spans. Unconditional phrase matching can invent fields in unrelated domains. Contextual matching uses the predicted intent and nearby words to filter phrases and capture unseen values. It can also discard true fields. In fa the frozen head matched 48 of 84 gold fields with 215 predictions. Hybrid matched 25 with 109 predictions. Reranking and abstention together lost 5, 6 and 4 intent hits in fa, nl and en even before contextual field extraction.

## Evaluation only

[Amazon MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive), CC BY 4.0. `examples/support/heldout.rs` verifies source digests and uses upstream utterance annotations without relabeling. Select 4–30 words in the official test partition, order by SHA-256 of `m05-v1-{id}`, remove normalized duplicates and matching slot templates within locale against train, dev and prior selections. 18 domains per language. Group 0 uses standard or polite markers, group 1 uses conversational or direct markers. Group 0 takes precedence. These are proxies. Independent human review of register, product labels and negation is missing. The existing head learned on shared domains. Speaker, scenario and semantic family isolation remain unproven. No release qualification. Keep rows local and out of training and packages. Selection hashes follow.


- fa `160bdf93444113aa0941cf1b2c78352ce7625235affa46ba81a2305281b4bb2e`
- nl `5a9ed90c2b7d471506e09bf51eba3aa46cdb7ab9d85e0f85c10cbec8bab426d7`
- en `5f46aeb9eb01b00436fd7e68152297ec2a9544363d3a663636eecbde6109e8ba`

`cue` and `context` use rules only. `no_slots` removes context details. `frozen` scores with the pinned word and bigram head and phrase table under the same clause splitter. `no_context_slots` adds hybrid intent scoring with the old table. `hybrid` also changes extraction. The frozen head is separate from the 12-layer encoder.

Each row covers 100 requests. Intent macro F1 spans gold and returned classes. Slot micro F1 counts normalized type-value pairs with multiplicity across all frames. Exact requires a single issued intent and the complete matching multiset. Top five measures intent candidates. Neither DSL nor capability retrieval was evaluated. Coverage counts single issued intents. ECE uses ten bins on issued answers, with uncalibrated scores. All rates in percent. p95 measures warm parser time on Windows x64 CPU in microseconds, excluding load and I/O.

| Language | Method | Intent | Macro F1 | Slot F1 | Exact | R@5 | Coverage | Abstain | p95 µs | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| fa | cue | 21 | 17.22 | 23.93 | 7 | 40 | 38 | 62 | 63 | 19.00 |
| fa | context | 28 | 28.83 | 28.78 | 11 | 40 | 43 | 57 | 64 | 16.64 |
| fa | no_slots | 28 | 28.83 | 0.00 | 12 | 40 | 43 | 57 | 26 | 16.64 |
| fa | frozen | 76 | 72.24 | 32.11 | 13 | 93 | 97 | 3 | 116 | 3.34 |
| fa | no_context_slots | 71 | 68.55 | 32.11 | 12 | 93 | 96 | 4 | 112 | 12.18 |
| fa | hybrid | 71 | 68.55 | 25.91 | 20 | 93 | 96 | 4 | 123 | 12.18 |
| nl | cue | 21 | 16.39 | 26.00 | 9 | 33 | 38 | 62 | 51 | 18.09 |
| nl | context | 28 | 28.78 | 31.19 | 15 | 34 | 45 | 55 | 53 | 13.79 |
| nl | no_slots | 28 | 28.78 | 0.00 | 10 | 34 | 45 | 55 | 26 | 13.79 |
| nl | frozen | 75 | 70.95 | 43.62 | 30 | 91 | 92 | 8 | 83 | 10.33 |
| nl | no_context_slots | 69 | 66.36 | 43.62 | 27 | 91 | 87 | 13 | 82 | 10.22 |
| nl | hybrid | 69 | 66.36 | 42.86 | 40 | 91 | 87 | 13 | 109 | 10.22 |
| en | cue | 30 | 23.71 | 31.37 | 15 | 50 | 46 | 54 | 49 | 13.69 |
| en | context | 43 | 44.40 | 37.38 | 28 | 50 | 58 | 42 | 48 | 11.73 |
| en | no_slots | 43 | 44.40 | 0.00 | 21 | 50 | 58 | 42 | 20 | 11.73 |
| en | frozen | 78 | 78.41 | 46.59 | 34 | 93 | 95 | 5 | 83 | 7.72 |
| en | no_context_slots | 74 | 73.00 | 46.59 | 31 | 93 | 91 | 9 | 79 | 9.53 |
| en | hybrid | 74 | 73.00 | 45.07 | 40 | 93 | 91 | 9 | 93 | 9.53 |

| Hybrid | Group | Intent | Slot F1 | Exact |
|---|---|---|---|---|
| fa | 0 | 35/50 | 25.26 | 12/50 |
| fa | 1 | 36/50 | 26.53 | 8/50 |
| nl | 0 | 29/50 | 48.65 | 16/50 |
| nl | 1 | 40/50 | 34.62 | 24/50 |
| en | 0 | 38/50 | 40.00 | 20/50 |
| en | 1 | 36/50 | 50.00 | 20/50 |

On the 10 known development probes per language, frozen intent hits were 7/9/9 (25/30) and joint hits were 7/7/8 (22/30) in fa/nl/en order. Hybrid reached 10/10/10 on both measures. Each locale had 6/6 selected values and 0/10 negation errors with three negative examples. These probes informed development. On the 300 rows negation errors and WER are unavailable for every language. No independent polarity labels or paired audio. Next require independent annotations and disjoint families before checking ≥98% intent, ≥97% parameter F1 and ≥99% negation F1. The nine payment near matches test rules only.

## Second diagnostic | Separate extraction from intent

`src/understanding/reference.rs` builds a disposable in-memory index from pinned train annotations only. Token and neighbor counts vote on beginning, inside and outside labels conditioned on the intent. This lets common words vote against false fields. `fields_only` changes just the details on the frozen decisions. `roles` adds ambiguity, confidence and payment handling. `reference` also reorders the existing five candidates using the seven closest training requests by unigram and bigram TF-IDF cosine. No optimization or weight writes. The sample CLI exposes `--fields-only` for closed-set diagnosis without safety routing and `--reference` for the guarded experiment. Neither path authorizes an operation.

Before this second evaluation the initial role lookup on filtered dev raised slot F1 from 44.27 to 63.84 on 1610 fa, 52.62 to 62.72 on 1640 nl and 54.19 to 63.36 on 1624 en. Excess abstention reduced hits. Separate field extraction and narrow conflict handling were introduced on dev. Only recorded scores are available for the initial development variant. The current `--reference-dev` evaluates the revised guard.

`cargo run --locked --release --example m05 -- --fresh` reserves all first-round IDs across languages, including their translations, and excludes matching normalized text and templates in each locale. Only 37 Dutch group 0 requests remained, so sampling stopped before any scores. The second sample uses 35 group 0 and 65 group 1 requests everywhere, covering 17/18/16 domains in fa/nl/en. The same metric definitions and evidence limitations apply. Compare methods within this sample only.


- fa `1b2e5d719f638722ae14f4c222de978780e462a1fe7816c54fdf2e101703f8de`
- nl `2a63773981261573ef9b7e1234ff19f86b2e66775fc8905775d9f6a48605516f`
- en `73a36b402f575e6a2d0f73f07aabb2ee6e80b40c590383639da15fcbb20e1e58`

| Language | Method | Intent | Macro F1 | Slot F1 | Exact | R@5 | Coverage | Abstain | p95 µs | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| fa | frozen | 82 | 73.27 | 42.44 | 11 | 90 | 98 | 2 | 112 | 8.70 |
| fa | fields_only | 82 | 73.27 | 60.75 | 45 | 90 | 98 | 2 | 290 | 8.70 |
| fa | roles | 77 | 68.04 | 60.75 | 41 | 90 | 93 | 7 | 290 | 8.87 |
| fa | reference | 76 | 67.39 | 60.75 | 40 | 90 | 93 | 7 | 603 | 6.93 |
| nl | frozen | 76 | 62.39 | 49.53 | 25 | 95 | 98 | 2 | 89 | 8.01 |
| nl | fields_only | 76 | 62.39 | 66.30 | 48 | 95 | 98 | 2 | 248 | 8.01 |
| nl | roles | 75 | 62.28 | 66.30 | 48 | 95 | 94 | 6 | 248 | 7.75 |
| nl | reference | 76 | 62.86 | 66.30 | 49 | 95 | 94 | 6 | 544 | 7.47 |
| en | frozen | 78 | 71.26 | 46.01 | 31 | 90 | 93 | 7 | 96 | 6.71 |
| en | fields_only | 78 | 71.26 | 55.68 | 51 | 90 | 93 | 7 | 276 | 6.71 |
| en | roles | 75 | 68.18 | 55.68 | 49 | 90 | 89 | 11 | 271 | 6.96 |
| en | reference | 75 | 68.18 | 55.06 | 49 | 90 | 89 | 11 | 576 | 6.76 |

| fields_only | Group | Intent | Slot F1 | Exact |
|---|---|---|---|---|
| fa | 0 | 28/35 | 65.88 | 17/35 |
| fa | 1 | 54/65 | 57.36 | 28/65 |
| nl | 0 | 24/35 | 66.67 | 15/35 |
| nl | 1 | 52/65 | 66.04 | 33/65 |
| en | 0 | 28/35 | 56.72 | 16/35 |
| en | 1 | 50/65 | 55.05 | 35/65 |

**M05 remains FAIL.** Keeping the original intent decisions and replacing just the details raised exact matches from 67 to 144 of 300. In fa the new lookup returned 105 fields with 65 matches against 109 gold fields, compared with 235 and 73 before. Higher precision cost recall. In the separate CLI smoke the weather query for Bandar Abbas lost the second word of the city name. Reranking did not consistently improve intent. No promotion. Next validate multiword boundaries and intent near matches on independently labeled new families.

Rollback `f18f188`. The above commands for formatting, check, Clippy, security and smoke passed with 54 root tests and nine ignored by default. The paired test ran separately for M06. OWASP 2025 controls below also apply to this change. A01/A03/A08 pin input paths and verify hashes. A05/A06 restrict the reference index to a 16 MiB source and at most 11514 indexed records. A09/A10 emit aggregate metrics and fail on insufficient samples. The index is never serialized.

## Reproduction and OWASP 2025

```powershell
cargo fmt --check
cargo check --locked
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo run --locked --release --example m05 -- --development
cargo run --locked --release --example m05 -- --audit
cargo run --locked --release --example m05
'{"version":"1.0","language":"en","source":{"kind":"text","text":"Change the payment to 81.75 euros"}}' | cargo run --locked --release --example interpret
```

PASS for formatting, check, Clippy and 51 root tests with eight ignored. `tests/source_policy.rs` skips the wiki importer's ignored Cargo output so a dependency's generated table is excluded. Largest authored Rust file 496 lines. `tests/understanding.rs` and CLI smoke cover make, check, modify, missing amount, conflicting currency, forged approval and empty input.

| Risk | Evidence or scope |
|---|---|
| A01 | Pinned local paths, reject links |
| A02 | Offline example, no executor |
| A03 | Unchanged Cargo.lock and inventory verification |
| A04 | No secrets or key storage |
| A05 | Typed JSON rejects forged fields, text is data |
| A06 | 16 KiB request, 4096 bytes of text, 128 tokens, eight clauses |
| A07 | No identity, approvals or effects accepted |
| A08 | SHA-256, 60 labels, finite scores in stored rows |
| A09 | Aggregate evaluation only. CLI spans contain input, avoid logging them |
| A10 | Malformed input rejected, ambiguous amounts require clarification |
