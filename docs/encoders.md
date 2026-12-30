# M03 and M04 | Speech recognition and trilingual masked language modeling

[فارسی](encoders-FA.md)

> Correction. Both implementations below omitted the projection scaling required by the exporter. This invalidated the original conclusion about standalone fa. See [corrected results and full training](fa-full.md).

Rollback point `3fb3177`. Windows x64, AMD64 family 25 model 80, Rust 1.99.0, CPU only. See [setup](M01.md) and [original weight provenance](M02.md). This updates the earlier [speech component report](M03.md) and [text baseline](text-baseline.md).

## M03 results

Use `acoustic::Recognizer::load()`, then `file` or `stream` with `Language::Persian` or `Language::English`. Both use the audited original en-fa Zipformer. Explicit selection routes the language embedding and vocabulary. The lower-level `encode` and `decode` also implement the standalone fa Zapformer with token durations. Both take the same checked master and language. Output includes a transcript and token positions in 40 ms frames. No speech weights were trained or converted to lower precision.

Changes in src/acoustic.rs, src/acoustic/{attention,embed,stream,validation,zap,zip}.rs, src/checkpoint.rs and src/lib.rs cover convolutional subsampling, ConvNeXt, all six Zipformer and four Zapformer stacks, 512-channel frame output and greedy search. The 16 kHz PCM stream buffers up to 30 seconds. Preview recomputes prefixes on demand with 16-frame chunks, 128 frames of left attention and three frames of convolution lookahead. Cached per-layer inference and sustained live latency remain open.

[Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data), Conneau et al., CC BY 4.0, dev only. Keep dev.tsv and the WAV members named in `src/acoustic/validation/fleurs.rs` under `resources/evaluation/FLEURS/{fa_ir,en_us}/dev/` with dev.tsv one level above dev. The source archives audio/dev.tar.gz were checked against upstream SHA-256. The test verifies individual file and label hashes. Use the first 12 distinct sentence IDs per locale up to 30 seconds in TSV order, totaling 181.080 and 117.480 seconds. WAV samples round to PCM16. Case, Arabic kaf and yeh are folded, punctuation separates words and ZWNJ stays inside words. WER is total word edits divided by reference words. Insertions can raise it above 100%.

| Pack | Locale | Mode | Edits / words | WER | p95 s | Total s |
|---|---|---|---|---|---|---|
| en-fa | fa_ir | File | 43 / 255 | 16.86% | 3.188 | 16.310 |
| en-fa | fa_ir | Stream | 48 / 255 | 18.82% | 2.792 | 19.668 |
| en-fa | en_us | File | 27 / 271 | 9.96% | 1.146 | 9.944 |
| en-fa | en_us | Stream | 39 / 271 | 14.39% | 1.554 | 14.820 |
| fa | fa_ir | File | 293 / 255 | 114.90% | 2.352 | 13.867 |
| fa | fa_ir | Chunked | 281 / 255 | 110.20% | 2.187 | 13.195 |

PASS for the bilingual development path. FAIL for standalone fa quality. The 25% regression alarm was chosen after the pilot and has no release significance. Stream timing includes two previews near 1 s and 4 s when available, with 733-sample pushes. Chunked means a single pass with streaming masks. Times include feature extraction and decoding, exclude model loading and disk I/O, and vary with concurrent CPU work. With 12 examples, nearest-rank p95 equals the maximum. These results do not establish population WER or speaker independence from upstream pretraining.

### Independent FP32 check

For each first recording, the local comparison used [TinyASR Rust](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src), Apache-2.0, with its model module exposed locally. The wrapper serialized the admitted tensors into an in-memory FP32 TZF buffer and compared full-context encoder output on identical log-mel inputs. All greedy token IDs and times matched, including the poor standalone fa result. The precise cause remains open. The repository test retains eight spaced encoder values per case with tolerance 0.0005 and the output token count. The independent wrapper stays local. Internal layer parity and external streaming parity are NOT RUN.

| Pack | Locale | Values | Max abs | Mean abs | Tokens |
|---|---|---|---|---|---|
| en-fa | fa_ir | 210432 | 0.00024983 | 0.00000527 | 49 |
| en-fa | en_us | 145920 | 0.00012273 | 0.00000388 | 44 |
| fa | fa_ir | 210432 | 0.00002480 | 0.00000102 | 6 |

Dutch speech remains BLOCKED by the original-weight policy. Next expand speaker-separated evaluation and diagnose standalone fa before considering adaptation. No audio, transcripts, reference source, corpora or model weights are published.

## M04 results

Changes in src/{corpus,unigram,mlm}.rs, src/mlm/{block,snapshot}.rs, tests/mlm.rs, examples/{mlm,text_baseline}.rs and examples/support/mod.rs. [MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive), FitzGerald et al., CC BY 4.0, supplies aligned assistant requests in the three locales. It matches this domain and supports equal per-language sampling. No claim of global dataset superiority. SHA-256 pins are in corpus.rs. No test examples, evaluation audio or external model initialization enter training.

Keep official training rows outside weather, transport and lists. Validate only on official dev rows in these three scenarios. Propagate duplicate and invalid-row exclusions across translations, check aligned IDs and scenarios and discard overlong token groups together. Per language, 9,281 training texts fit the vocabulary, 9,265 reach MLM and 298 of 299 filtered dev examples reach scoring. Cross-scenario semantic paraphrases still need review.

Rust Unigram uses five forward-backward EM passes and Viterbi decoding within spans. Token IDs reserve 256 byte values and one mask. Original byte offsets preserve digits, whitespace and ZWNJ. SentencePiece binary interchange remains open. The pilot has 4,096 entries, two layers, width 64, four heads and FFN 160. It uses bidirectional attention, RoPE, RMSNorm, SwiGLU, tied embeddings and 0.1 residual dropout. The separate 12-layer, 512-wide, 8-head, FFN 1,408, 32,768-entry target passed a four-token forward smoke test only.

FP32 initialization and dropout seed 42, train mask seed 42 + epoch, shuffle seed 142 + epoch, fixed dev seed 9001. Mask about 15% of non-space tokens with 1–8 targets per row. Maximum 64 tokens per pilot sample. Adam with learning rate 0.001, betas 0.9 and 0.999, epsilon 1e-8, global norm clip 1, batch 24. Six epochs, 27,795 examples and 46,630 targets per epoch. Mean train losses were 6.02556, 5.11502, 4.69098, 4.31153, 3.98753 and 3.75965. Maximum pre-clip gradient norm 38.171372. Peak sampled process memory 61,526,016 bytes, elapsed 28.54 + 60.54 seconds excluding builds.

Validation reports nats per masked token, masked top-1 accuracy and ten-bin expected calibration error. Ablation replaces visible context with the learned space ID at epoch 6.

| Locale | Masks | Initial | Epoch 2 | Epoch 6 | Top 1 | ECE | Ablation |
|---|---|---|---|---|---|---|---|
| fa-IR | 531 | 8.31629 | 4.91672 | 4.14274 | 22.41% | 0.02101 | 8.89459 |
| nl-NL | 529 | 8.33011 | 5.16558 | 4.26273 | 19.09% | 0.05139 | 6.91709 |
| en-US | 505 | 8.31103 | 5.21599 | 4.26492 | 18.81% | 0.07691 | 6.98726 |

PASS for pilot learning, offset recovery and resume. Accuracy remains low, especially for English and Dutch. Intent F1, retrieval Recall@5, negation, abstention and downstream exact match are NOT RUN for this encoder. Next audit broader licensed data, train the section 4 target and compare against M05 baselines before M06 alignment.

## Reproduction

```powershell
cargo fmt --check
cargo check --locked
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo test --offline --locked --release --lib acoustic::validation::fleurs -- --ignored --nocapture
cargo test --release --offline --locked --lib --test audio --test checkpoints --test mlm -- --ignored --skip fleurs --nocapture
cargo run --offline --locked --release --example mlm
cargo run --offline --locked --release --example mlm -- 6 044b3db0a2eb16e3dbdf9ca2c2170bd69fbfb9576497a21e519a32ef86476539
cargo run --locked --example docs_sync -- check
```

Run fresh training only with unused output names. The last MLM command evaluates this machine's saved epoch 6. To resume the interrupted boundary used here, pass `2 cc3d9b934544b2e520c2f244332fe9d1af02544364aec6179f625ee11f127a5c` in place of the epoch and digest before creating later outputs. The run identity is `d753b8744dfb94acc50bce0cb8a014ce5846069a02e361f9b5f598c90ed4de6b`. Vocabulary SHA-256 is `4905294a7367d6a9f90957a0f5b46edaf868f62980bfd8f30df30d187da37cba`. Epoch 6 restored at step 6,954 with identical metrics. The replay test compares the next update including optimizer and dropout state.

PASS for format, check, Clippy, 36 standard tests including security and CLI smoke, and five local release tests. Longest source 310 lines. Cargo.toml and Cargo.lock add ndarray 0.17.2 with std and locked dependencies.

## OWASP Top 10 2025

| Risk | Evidence for M03 and M04 |
|---|---|
| A01 | PASS verified master and resource paths, restricted local snapshot names and no executor. |
| A02 | PASS offline defaults, explicit language and architecture. |
| A03 | PASS OSV batch query returned no known findings for the 30 registry packages checked. Pinned master and dataset hashes. |
| A04 | PASS SHA-256 via sha2. No key management or credentials in either path. |
| A05 | PASS typed PCM, sample and mask bounds, no execution of model output. |
| A06 | PASS 30 s PCM, bounded text, vocabulary, batches, model shapes and decoding loops. |
| A07 | N/A no sign-in, approval or external action. |
| A08 | PASS corrupt checkpoint, invalid vocabulary, incompatible model and split rejection tests. |
| A09 | PASS aggregate metrics and test counts without user utterances or audio. |
| A10 | PASS short audio, invalid rates, nonfinite states and incomplete snapshots rejected. Exclusive output creation prevents overwrite. |
