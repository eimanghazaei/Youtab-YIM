# M03 and M04 | Standalone Persian recognition and 12-layer training

[فارسی](fa-full-FA.md)

Rollback to the source at `0b7a96c` after the active process stops. Preserve all local artifacts. Windows x64, AMD family 25 model 80, Rust 1.99.0, CPU. See [setup](M01.md) and [original models](M02.md).

## M03 | PASS for the development regression check

The earlier [comparison](encoders.md) shared a mistake between the recognizer and reference adapter. Both used raw projection matrices. Each Zapformer stack now computes `W / (0.3 * sqrt(fan_in))` once for both projection directions. The original FP32 fa file is unchanged (SHA-256 `804bfa0ab44fe20370e049957de5647caadd59f809b8d6e3e07b1ac96b6d5590`). No retraining or quantization was needed.

[OrthogonalLinear](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/zapformer_v10/zapformer_modules.py#L536) · [export_tzf_zapformer](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/export_tzf_zapformer.py#L147) · [tinyasr Rust](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src)

On the first recording the corrected Rust reference and YIM agreed on all 53 greedy tokens and all 55 beam tokens including frame times. Maximum absolute error over 210,432 encoder values was 0.00004994. The reference adapter is a local diagnostic. The regression test pins sample values and token count in Rust.

Use `acoustic::Recognizer::persian()?.file(Language::Persian, 16000, pcm)?` for four-way token and duration search. Streaming stays greedy. `Recognizer::load()` remains bilingual. Changes cover `src/acoustic.rs` and `src/acoustic/{zap,beam,stream,validation}.rs`.

[FLEURS fa_ir](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/fa_ir) (Conneau et al., CC BY 4.0) for evaluation only. Same normalization and selection as [before](encoders.md). First 12 distinct eligible sentences (181.08 s), then 24 additional examples (355.68 s) in dev.tsv order, no test split. Previously the first 12 had 293 file errors (114.90%) and 281 chunked errors (110.20%). Exact counts refer to normalized utterances. CPU p95 covers encoding and decoding while training runs. Chunked uses one masked pass and does not measure live latency.

| Rows | Decoder | Edits/words | WER | Exact | p95 s |
|---|---|---|---|---|---|
| 1–12 | fa greedy | 45/255 | 17.65% | 2 | 2.422 |
| 1–12 | fa beam 4 | 37/255 | 14.51% | 2 | 2.742 |
| 1–12 | fa chunked | 49/255 | 19.22% | 2 | 2.199 |
| 1–12 | en-fa greedy | 43/255 | 16.86% | 2 | 2.757 |
| 13–36 | fa greedy | 57/504 | 11.31% | 7 | 1.585 |
| 13–36 | fa beam 4 | 57/504 | 11.31% | 8 | 1.823 |
| 13–36 | fa chunked | 66/504 | 13.10% | 4 | 1.459 |
| 13–36 | en-fa greedy | 70/504 | 13.89% | 3 | 1.806 |

Beam reduces errors on the original slice and ties greedy on the additional slice with one more exact match. All pass the existing <25% alarm. English en-fa regression on 12 files stayed at 27/271 (9.96%, p95 1.287 s) and streaming at 39/271 (14.39%, 1.680 s), including the frontend. Speaker-separated verification remains open. Dutch speech remains BLOCKED on an original master.

## M04 | PASS for launch and recovery, training in progress

[MASSIVE 1.1](https://huggingface.co/datasets/AmazonScience/massive) (FitzGerald et al., CC BY 4.0) · [Tatoeba](https://tatoeba.org/en/downloads) ([2026-12-26](https://downloads.tatoeba.org/exports/per_language/), Tatoeba contributors, CC BY 2.0 FR)

Per language, 9,281 aligned assistant requests plus 677 independent training sentences add natural phrasing. Keep weather, transport and lists for MASSIVE development. The Tatoeba filter checks self-reported native level 5, assistant topics, 4–16 words, characters, duplicates and excluded domain terms. These additions are unpaired. Semantic paraphrase leakage still needs review. No test rows or audio enter training. Keep verified `resources/Tatoeba/{pes,nld,eng}_{sentences_detailed,user_languages}.tsv` locally. Hashes and filters are in `src/{corpus,supplement}.rs`. Other changes cover `src/{lib,mlm,mlm/block}.rs`, `examples/{mlm,support/full}.rs` and `tests/full_run.rs`.

Fresh FP32 seed 42, 55,324,672 parameters, 12 bidirectional layers, width 512, eight heads, FFN 1,408, RoPE, RMSNorm, SwiGLU, dropout 0.1 and tied 32,768-entry Unigram embeddings. Six epochs of 9,954 usable examples per language, 1,245 updates each. Full batches contain eight rows per language with isolated attention and positions. This phase limits each sample to 64 tokens. Mask about 15% of non-space tokens (1–8), seeds 42 + epoch and 9001 for dev. Shuffle seed 142 + epoch + 100 × language index (fa, nl, en). Adam (0.9, 0.999, 1e-8), clip norm 1, 200-step warmup to 0.00015 then inverse square root decay.

First 24 eligible dev rows per language, fixed masks. At step 250 mean training loss was 9.174609 over 8,031 targets, maximum pre-clip gradient norm 46.83784 and elapsed time 384.1 s. Observed peak working set during early training was 1,214,525,440 bytes.

| Locale | Targets | Loss 0 | Loss 250 | Top-1 250 | ECE 250 |
|---|---|---|---|---|---|
| fa-IR | 32 | 11.05097 | 7.67646 | 0% | 0.13249 |
| nl-NL | 29 | 11.18786 | 7.47899 | 0% | 0.11808 |
| en-US | 28 | 11.52501 | 7.30347 | 0% | 0.22142 |

Lower loss with zero top-1 at this check does not establish accuracy. Quick checks at step 32 and every 250 steps. Full eligible dev after each epoch, context ablation at completion. NOT RUN at launch for final quality, long contexts, SentencePiece interchange and downstream F1, Recall@5, negation, coverage and abstention. Next compare all languages and calibration at epoch boundaries before M05 integration.

## Reproduction and restart

```text
run     99a6690a79a8054733f833b68ad5ca9c0a7fdca35633f9a720d5b0a72d9b40ae
code    7cf5bec53b31482a02f4ab558f04a76c5d10005bee708478b2d9d98a8d179d7d
vocab   8dc07c77f535cc30d2712c8acb98912e67659ba42024762234c9ef605e1cc2ac
step32  a2d9ddefacabf13d6709f8ecb5dafc8520a5e8b0d7142e90e8b158e5fb2ca8e1
```

```powershell
cargo fmt --check
cargo check --locked
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo test --locked --offline --release --lib --test audio --test checkpoints --test mlm --test full_run -- --ignored --nocapture --test-threads=2
```

PASS for formatting, check, Clippy, 43 ordinary tests and 8 local release tests. On a fresh run only, use `cargo run --locked --offline --release --example mlm -- --full`. See `.local/full-v1.log` for this launch. Snapshots at 1, 32, multiples of 500 and epoch ends include optimizer and RNG. After interruption only, append the latest verified step and trusted SHA-256 to `--full`. Never start two writers. Recovery at step 32 verified 663,896,117 bytes, finite states in all three languages and identical reserialization.

## M04 | Additional educational training

[Wikimedia](https://opus.nlpl.eu/datasets/wikimedia) v20230407 · [en-fa](https://object.pouta.csc.fi/OPUS-wikimedia/v20230407/moses/en-fa.txt.zip) · [en-nl](https://object.pouta.csc.fi/OPUS-wikimedia/v20230407/moses/en-nl.txt.zip) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · Wikimedia contributors, J. Tiedemann, [Parallel Data, Tools and Interfaces in OPUS](https://www.lrec-conf.org/proceedings/lrec2012/pdf/463_Paper.pdf), 2012.

From the verified step 500 of the first run, start a separate continuation with the same FP32 model, tokenizer, optimizer and schedule. Preserve the original six-epoch run for comparison. Each language contributes 30,000 samples in one pass of 3,750 additional updates. English and Dutch use educational sentences. Persian combines these with 448 local samples at the start. The counts below exclude private material from public word totals. Compare identical masks on 64 held-out MASSIVE development rows per language before and after restoring the first new checkpoint. The Dutch score dropped by one hit. This check verifies recovery only. The first run uses a different quick sample.

| Language | Samples | Public words | Loss 500 → 501 | Top-1 500 → 501 |
|---|---|---|---|---|
| fa-IR | 30,000 | 458,366 | 8.28281 → 8.22938 | 1/82 → 2/82 |
| nl-NL | 30,000 | 425,656 | 7.90107 → 7.90541 | 5/80 → 4/80 |
| en-US | 30,000 | 436,854 | 7.63212 → 7.57360 | 6/78 → 6/78 |

Split public texts at sentence boundaries, filter script, common language markers, length (5–26 words), punctuation and domain terms, deduplicate against MASSIVE and within each pool. Shuffle and mask with seed 7137. Dev mask seed 9001 per language. Local research only. Keep the four extracted files under `resources/Wikimedia/` with archive attribution and license. No redistribution of corpora or model. Review paraphrases and licensing before release.

`examples/persian_words.rs` accepts selected JSONL messages on stdin by explicit opt-in. It keeps Persian words from user and visible assistant text under `.local/session-fa.txt`. Add separately reviewed Persian renderings of Latin-script requests in `.local/phrases-fa.txt`. Keep both files and derived weights private. Tests cover excluded roles, language filters and data identity. `examples/support/education.rs` and `examples/expanded.rs` bind the ordered samples, mask positions and code to a separate local run. These commands require the exact original private inputs and checkpoint.

```powershell
cargo run --locked --offline --release --example expanded -- --prepare
cargo run --locked --offline --release --example expanded -- --verify 501 56e0bc92254b9e294a68efd8cbf99bfe01b0b3a53060bc69cccc7c9f3beb8aa8
```

Use `--train` once for a fresh continuation or `--resume STEP SHA256` after interruption. Checkpoints after one update, the local slice, every 500 updates and at completion. See `.local/expanded-v1.log`. First 20 updates took 85.2 s including preparation, mean loss 8.60679, peak gradient norm 17.44079 and early peak working set 1,593,733,120 bytes. Final metrics pending. A target of 99% top-1 on unseen masked tokens is distinct from 1% WER for audio. No such result has been established.

## M04 | Informal language continuation

[MTE313/SnappFood_dataset_advanced](https://huggingface.co/datasets/MTE313/SnappFood_dataset_advanced/tree/6305b50012aacf74daa4051468a49732b096ee56) · `SnappFood_70000Samples_5classes.xlsx` · SHA-256 `34ddaf0ca6e99b8f918805e3574e44bd50253e21de88137fb96330f8ed0975e8`

The publisher lists Apache-2.0. Use only locally for this experiment pending review of underlying rights and personal data. Extract only `xl/sharedStrings.xml` as `resources/Informal/sharedStrings.xml`. Parse plain Persian reviews without running workbook code. No labels enter the model. Dutch and English reuse the Tatoeba exports above, selecting self-reported native contributors. Keep attribution and IDs locally. Do not publish comments, profiles, checkpoints or logs.

`examples/support/conversation.rs` selects 4–22 word sentences using colloquial spellings, pronouns, contractions and conversational expressions. It excludes numbers, URLs, some contact and held-domain words, normalized duplicates and matches against the current MASSIVE and enriched Tatoeba pools. Prefer sentences adding new word forms, then reshuffle. Reserve pizza and drinks in Persian and family terms in Dutch and English. These are heuristic topic and register filters. Human register, privacy and cross-source paraphrase audits remain open. Forms count all distinct normalized alphabetic words in the selected sentences, including common vocabulary.

| Language | Train | Words | Forms | Dev | Initial loss | Initial top-1 |
|---|---|---|---|---|---|---|
| fa-IR | 20,000 | 231,383 | 12,871 | 512 | 9.23250 | 6/186 |
| nl-NL | 20,000 | 140,831 | 12,476 | 512 | 8.67103 | 1/85 |
| en-US | 20,000 | 170,655 | 23,114 | 512 | 7.53552 | 6/107 |

`examples/informal.rs` starts a separate FP32 continuation from educational step 556 after all 448 local rows. Seed 411 + language index for selection and masks, 1021 + index for dev, same 64-token cap, optimizer and balanced batches. One pass, 2,500 additional updates through step 3,056. The three experiments diverge after shared checkpoints. Their updates cannot be added together. The table uses the first 64 dev rows per language before these updates. Initial ECE was 0.04286, 0.06527 and 0.02785 respectively.

The first update took 10.0 s including the initial check. Loss 8.08156 on 46 targets, gradient norm 18.80522, early peak working set 1,214,820,352 bytes. PASS for the restored step 557 with 5/186, 1/85 and 6/107 correct. Loss increased on all three small slices after this single update. Final evaluation and context ablation on all 512 held rows per language are pending.

```powershell
cargo build --offline --locked --release --example informal
.\target\release\examples\informal.exe --verify 557 e5137a4a0c7d5c0289f63675b8cdec1ac9822c631a92b2c2b40e8aed47533392
```

Use `--prepare` for counts, `--train` only for first launch and `--resume STEP SHA256` after interruption. Checkpoints after one update, every 250 updates and at completion. Local log `.local/casual-v1.log`. Test coverage includes held topics, contact data and rejection of nested markup and entities.

## OWASP Top 10 2025 | M03 and M04

| Risk | Local evidence and limits |
|---|---|
| A01 | Fixed resource roots and snapshot names. Reject links and Windows reparse points. |
| A02 | Offline tests, ignored artifacts, no network in training or decoding. |
| A03 | Locked dependencies unchanged. OSV returned no matches for 30 registry packages. Original weights verified. |
| A04 | SHA-256 integrity via library. No keys or credential transport here. |
| A05 | Typed PCM, constrained text and parsed restart arguments. No shell execution of inputs. |
| A06 | Bounded audio, search width and duration loops. Test for isolated packed attention and gradients. |
| A07 | No user sessions or authorized external actions in either path. |
| A08 | Hashes bind resources, code, vocabulary, splits and snapshots. Recovery smoke passed. |
| A09 | Counters, timings and digests only in training logs. No raw speech or text. |
| A10 | Reject empty or nonfinite decoder input and wrong model. Check loss and gradients, create new snapshots exclusively and verify on readback. |
