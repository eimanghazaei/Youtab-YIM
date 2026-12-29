# YIM | Mandatory Codex instructions

[فارسی](AGENTS-FA.md) · [Project overview](README.md) · [Task list](TODO.md)

## Scope

- The only permitted Windows project root is `J:\Youtab_YIM\YIM-Codex-FP32\YIM`. For a relocated copy, only the root designated by the owner is valid. Verify the actual path first. Stop before writing if it is incorrect.
- Keep all creation, modification, deletion, downloads, extraction, caches, logs, builds, temporary files, models and training outputs inside that root. Reject external absolute paths, traversal through `..`, and symlinks or junctions leading outside. Leave global settings, HOME and user profiles unchanged. Set CARGO_HOME, CARGO_TARGET_DIR and temporary directories only for the project process and keep them inside the root. Read installed tools without changing them. Redirect tools that write outside the root before running them.
- Inspect Git state and existing files before work. Verify existing resources against the inventory and SHA-256. Reuse valid files. Do not create a second project, numbered copies or unused files. Preserve user changes. Owner permission is required to write to main, push or deploy.

## Software engineering

Maintain every project document in English as `NAME.md` and Persian as `NAME-FA.md`. The English license keeps the standard filename `LICENSE`. Translate edits in either direction in the same change, preserving examples, paths, numbers, links and scope. Check pending changes at the start of each session. Run `cargo run --locked --example docs_sync -- sync` for checkbox-only edits. For prose, compare the affected sections in both languages and then run `cargo run --locked --example docs_sync -- record`. Finish with `cargo run --locked --example docs_sync -- check`. Never resolve conflicting edits by overwriting the user's work.

- Write all custom project code in Rust, including the core, training, inference, tools, evaluation, tests and CLI. Access CUDA and Metal only through controlled Rust interfaces. Avoid runtime dependencies on Python, Simorgh or general-purpose LLMs.
- Every project source file has an absolute limit of 800 physical lines after formatting. Count blank lines, comments, tests, generated code and build.rs. Split before crossing the limit. Do not compress code to evade it. Data, weights and documents are outside this source limit. Keep new text support files short and readable.
- Give each file one clear responsibility and a meaningful name. Separate unrelated logic even below 800 lines. Keep CLI input, data contracts, audio, text, training, retrieval, compilation, authorization and execution independent. Main only connects components. Avoid miscellaneous files, scattered code, duplicated logic, hidden global state, circular dependencies and empty modules. Create files only for active features.
- Use explicit types, traceable Result errors, versioned contracts and concise public API documentation. Every use of unsafe requires a safety rationale and tests. Separate integration tests from product logic.

## AI, machine learning and deep learning

- All 18 sections of DESIGN-18.md and its Persian edition DESIGN-18-FA.md are in scope. M01 through M13 are milestones inside section 18. Keep ROADMAP and TODO synchronized. The first delivery must include real trilingual contracts, examples of negation and ambiguity, and a DSL with no external effects.
- Only original FP32 checkpoints may initialize training. Verify provenance, revision, license, hash, dtype, shape, tokenizer and config. Exclude dequantized files even when their dtype is F32. Keep recovered Dutch weights isolated for separate evaluation. Missing original Dutch speech weights must not block Dutch text or Persian and English work.
- Prevent leakage across speakers, scenarios and paraphrase families when splitting data. Never tune on the test set. Record each dataset's license, provenance and authorized uses. Keep evaluation-only data out of training and release packages.
- Record the seed, code and data versions, configuration, numerical precision, hardware, loss, gradients, memory use and resumable checkpoint for every experiment. Detect NaN and infinity. Require baseline comparisons, ablations, calibration and regression measurements for previously supported languages.
- Report actual results for each language separately. Measure WER, F1, exact match, Recall@5, negation errors, coverage, abstention and p95 according to sections 16 and 17. Fixtures, fixed output and hard-coded answers cannot establish learning. Never invent missing values.

## Security and delivery

Review the [OWASP Top 10 for 2025](https://top10.owasp.org/2025/0x00_2025-Introduction/) for the changed surface at each milestone. Record status and test evidence or a precise reason for non-applicability for every row.

| Risk | Mandatory control |
|---|---|
| A01 | Authorize each resource before effects, deny by default and prevent path escapes. |
| A02 | Use secure offline defaults and exclude debug details and secrets from output. |
| A03 | Commit Cargo.lock, audit dependencies and verify model provenance. |
| A04 | Protect keys and data with established libraries. |
| A05 | Use typed input, reject injection and never execute input text as a command. |
| A06 | Model threats and trust boundaries. Bound memory, time and queues. |
| A07 | Require trusted identity and expiration. Bind approval to the specific operation. |
| A08 | Verify weight, data and version integrity before loading. |
| A09 | Record events and alerts without audio, private text or secrets. |
| A10 | Handle errors and timeouts, fail safely and prevent duplicate effects. |

- For each code change, count lines and run `cargo fmt --check`, `cargo check --locked`, `cargo clippy --locked --all-targets -- -D warnings`, relevant tests, security tests and smoke tests. Exercise the real milestone path with valid, incomplete and rejected inputs. Never enable real tools or payments for tests.
- Report changed files, reproduction commands, results, acceptance criteria, blockers, rollback point and next step for each milestone. Use PASS only with evidence, FAIL for failures, BLOCKED for obstacles and NOT RUN for unexecuted tests. Repeat a test only after a real change or to resolve a specific error. Proceed when the criteria are met.
