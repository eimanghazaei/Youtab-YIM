# M04 and M05 | Text development baseline

[فارسی](text-baseline-FA.md)

Partial. Base and rollback point 0795acd. Changes in src/{corpus,text,resources,metrics,checkpoint,training,lib}.rs, tests/text.rs and examples/text_baseline.rs. Use the [M01 setup](M01.md) with the pinned local [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) files by FitzGerald et al., CC BY 4.0. Use a fresh local output directory for a new run. The writer refuses to overwrite results.

```powershell
cargo fmt --check
cargo check --locked
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo run --locked --release --example text_baseline
```

PASS on Windows CPU x64 Rust 1.99.0. 21 normal tests passed, including three new split, offset and metric tests. The two local speech tests are separate. The longest source was 270 lines.

One independent 60-class linear classifier per language used 512 hashed word features. The second variant adds character trigrams at half weight. Both use L2-normalized features, FP32 SGD, seed 42, batch 64, learning rate 0.5, momentum 0.9 and three epochs in file order. Each has 540 steps, 34,542 rows consumed and a checked snapshot including velocity. Peak sampled process working set was 23,928,832 bytes across six runs. Run time was 2.77 s excluding compilation. No GPU was used.

11,514 train and 1,817 dev examples per language remained. A shared mask omitted 216 development IDs wherever an empty or overlapping normalized template appeared in any language. The split check enforces parallel ID agreement. It cannot certify unseen semantic paraphrases or speaker independence. The loader reads partition metadata and skips test records before extracting utterances or labels. No Speech-MASSIVE data was used.

| Locale | Features | Dev loss | Macro F1 | Top-1 | Recall@5 | ECE | Peak velocity norm | SHA-256 prefix |
|---|---|---:|---:|---:|---:|---:|---:|---|
| fa-IR | word | 1.82886 | 0.4154 | 0.5663 | 0.8371 | 0.1644 | 2.1444 | 997e06a6f54c |
| fa-IR | word3 | 1.63873 | 0.4740 | 0.5988 | 0.8641 | 0.1609 | 2.1139 | a1488c0fec0f |
| nl-NL | word | 2.10794 | 0.3310 | 0.4849 | 0.7639 | 0.1142 | 1.9726 | 987212682623 |
| nl-NL | word3 | 1.85381 | 0.4010 | 0.5322 | 0.8250 | 0.1316 | 2.1346 | 54073622a09b |
| en-US | word | 1.79576 | 0.4259 | 0.5592 | 0.8520 | 0.1387 | 1.9577 | 2b9a138838ba |
| en-US | word3 | 1.67670 | 0.4825 | 0.5872 | 0.8679 | 0.1579 | 2.1118 | e8929979da5e |

All examples receive a prediction. Coverage is 100%, abstention 0%. ECE uses ten bins. Trigrams improved F1 across languages while worsening Dutch and English calibration. The six local JSON reports contain sorted labels, 60×60 confusion matrices, baseline F1, losses and full hashes beside the six .ckpt files. The reported norm measures SGD momentum. Raw per-step gradients and regression against an earlier production model were NOT RUN as separate measurements.

The next steps require training the proposed tokenizer and 12-layer MLM encoder, a larger licensed corpus and YIM-specific near pairs for payment, verification, correction, slots and negation. These development results do not qualify the section 16 targets.

## OWASP 2025

| Risk | Status and evidence |
|---|---|
| A01 | PASS fixed input list, path checks and local create-new outputs. |
| A02 | PASS no network or private records in output logs. |
| A03 | PASS pinned data hashes and unchanged locked dependencies. |
| A04 | PASS snapshots checked against recorded SHA-256. No credentials. |
| A05 | PASS typed fields, rejected duplicate IDs and invalid labels. |
| A06 | PASS bounded files, rows and tensor dimensions. |
| A07 | N/A no authenticated endpoint. |
| A08 | PASS corrupt input rejected before feature extraction, split checks and checkpoint equivalence. |
| A09 | PASS aggregate reports only, excluded from Git. |
| A10 | PASS short or invalid input rejected, existing output files preserved. |
