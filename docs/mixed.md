# M04 and M05 | Frozen encoder, mixed training and ten command probes

[فارسی](mixed-FA.md)

## Training snapshot at 2026-12-30T13:06:39Z

The log times below are last writes on 2026-12-30 UTC. Progress counts updates through the last recorded step. Expanded begins at 500. Progress does not measure accuracy or guarantee a saved checkpoint.

| Run | Source and line | Last write | Progress |
|---|---|---|---|
| full | `.local/full-v1.log:320` | 00:33:06Z | 2610 / 7470 = 34.94% |
| expanded | `.local/expanded-v1.log:86` | 00:33:11Z | (1170 − 500) / 3750 = 17.87% |
| mixed | `.local/mixed-v1.log:110` | 00:33:08Z | 930 / 250000 = 0.37% |
| casual | `.local/casual-v1.log:75` | 00:11:34Z | 1106 |

No trainer was running at inspection. Casual stays stopped with 1056 saved. Full 1500 remains the reference with SHA-256 `9ad725e580968ff2196b74f76f1c3b2378d844d98c99d075db9d67f117a48094`. All 75 inventory entries passed size and SHA-256 verification. No restart, promotion or rebuild of the three legacy release executables. Resumption requires owner approval, matching provenance, FP32 identity and a single writer.

### Historical step 250 verification

Use the preserved executable for this historical check. The manifest hash was verified again during inventory review. The previous evaluation lost three English casual masked-token hits and failed the regression gate. [New intent and slot measurements](frames.md) are separate.

```powershell
.\target\release\examples\mixed.exe --verify 250 0f89b4d626fc7dcab11120d67f3a120a304ab118718c9c72a4c079adc15f63c5
```

`step=250 no_regression=false promoted=false`

| | fa | nl | en |
|---|---|---|---|
| MASSIVE | 52→52 / 400 | 51→51 / 400 | 53→53 / 394 |
| casual | 7→7 / 371 | 3→3 / 167 | 17→14 / 213 |

## Selecting the original model

Use the [previous experiment](fa-full.md) and its local inputs. On Windows x64, AMD family 25 model 80, CPU, Rust 1.99.0, compare 298 MASSIVE dev requests per language with identical masks (seed 19001). These are development results on held-out scenarios. They cannot establish final performance on unseen paraphrase families.

| Model | fa | nl | en |
|---|---|---|---|
| full 1000 | 44/400 | 45/400 | 53/394 |
| full 1245 | 46/400 | 43/400 | 43/394 |
| full 1500 | 52/400 | 51/400 | 53/394 |
| full 2000 | 47/400 | 53/400 | 62/394 |
| expanded 556 | 22/400 | 13/400 | 14/394 |
| casual 1056 | 15/400 | 7/400 | 21/394 |

Step 2000 leads in pooled top-1 (162/1194), but loses five Persian hits versus 1500. For the strongest minimum accuracy across languages we selected 1500 in `examples/support/selected.rs`. Its worst language scored 12.75%. This is an experimental selection. The CLI still expects annotations. The old conversational process stopped after step 1106. Step 1056 remains intact. For a restart of the older source-bound trainers use the original binaries or the exact source at `e904111`. The two new module declarations in `src/mlm.rs` change the code digest. Preserve the local snapshots on rollback.

## M04 | PASS for import, frozen training and recovery

[Wikimedia Wikipedia 20231101](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa) · Wikipedia contributors · CC BY-SA 3.0

Use shard zero from 20231101.fa, nl and en as `resources/Wikipedia/{fa,nl,en}-0.parquet`. The separate Rust import tool in `tools/wiki` verifies SHA-256, splits punctuation, filters scripts and lengths and removes normalized duplicates. It preserves article IDs with the extracted sentences for attribution. Each language supplied 1,100,000 distinct candidate sentences. Keep the sources and derivatives local. Register, privacy, licensing and semantic overlap need further review. No audio or test set enters training.

`examples/support/mix.rs` excludes normalized MASSIVE matches and selects one million rows per locale after shuffling with 811 + language index. Each step uses four Wikipedia windows, two assistant requests and two conversational rows per language. Reuse 20,000 conversational rows per language. At most 64 tokens per window. Mask seed 7331 + 3 × step + language index. A pass of 250,000 updates is planned. The launch does not imply a completed pass.

`examples/mixed.rs` trains only 512 FP32 residual scales per language via `src/mlm/frozen.rs`. Start at zero, SGD 0.005, L2 0.01, gradient norm clip 1, scale bound ±0.1. The original weights and both Adam moments are immutable. Step 1 losses were 8.474632, 7.425555 and 8.123351, gradient peak 0.34965. Early peak working set 1,539,342,336 bytes. The base file hash was unchanged after launch. Step 1 readback had the same general hits as 1500 and the same conversational hits as the unmodified model (7/371, 3/167 and 17/213 on 128 rows each). No demonstrated accuracy gain. Compare every 2,500 updates, with no automatic promotion. Save after update one and each 250 updates. See `.local/mixed-v1.log`. Use `--train` only for first launch or `--resume STEP SHA256` after interruption. Run the import commands below only for missing outputs.

```powershell
cargo fmt --check
cargo check --locked
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo test --locked --release --manifest-path tools/wiki/Cargo.toml
cargo build --locked --release --manifest-path tools/wiki/Cargo.toml
foreach ($lang in 'fa','nl','en') { .\target\release\yim-wiki-import.exe $lang }
cargo run --locked --release --example commands
cargo build --locked --release --example mixed
.\target\release\examples\mixed.exe --verify 1 6b96bd07534090fb36ccebffbfc87c00b67a88d2f7a00fe743b980e435ff9b7a
```

## M05 | FAIL for full understanding

`examples/commands.rs` runs the ten [parallel probes](../examples/support/probes.rs) without dispatch. Exact hidden word hits out of ten for fa, nl, en were 1/1/1 at step 1500, 1/0/1 at 2000 and 0/0/0 for expanded 556 and casual 1056. This is a separate task from intent classification.

Train a separate FP32 unigram and bigram classifier on 11,514 MASSIVE train requests per language. Exclude probe matches. Seed 42, five epochs, softmax SGD starting at 0.18. Last losses 0.1846, 0.2180 and 0.1874. Verify each local model by readback. Dev intent accuracy on 1,817 requests per language was 80.52%, 78.92% and 82.83%. This split includes known domains. Learn a phrase table from training annotations and check one expected value on six probes. Negation is rule-based. It matched 30/30 including all nine negative cases. Scope and false extra values remain untested.

| Case | Expected intent | Intent hit | Value found |
|---|---|---|---|
| 1 | alarm_set | ✓ | ✓ |
| 2 | iot_hue_lightoff | ✓ | ✓ |
| 3 | iot_hue_lighton | — | ✓ |
| 4 | audio_volume_down | ✓ | N/A |
| 5 | play_music | nl, en | N/A |
| 6 | weather_query | ✓ | fa |
| 7 | transport_taxi | ✓ | fa, en |
| 8 | calendar_remove | ✓ | ✓ |
| 9 | iot_coffee | ✓ | N/A |
| 10 | general_joke | nl, en | N/A |

✓ means all three, — means none. Intent 25/30, value 15/18, all checked criteria 22/30. The bedroom prohibition chose the wrong intent in every language. No 99% qualification. Next test paraphrases, multiple arguments and negation scope with fully independent human labels. Product F1, Recall@5, latency, abstention and new audio WER are NOT RUN.

## OWASP 2025 | M04 and M05

A01 fixed paths and link checks. A02 offline and ignored outputs. A03 locked import dependencies with OSV maintenance notices for chrono and paste, isolated from runtime. A04 SHA-256 from library. A05 plain text only. A06 bounded windows, batches and residuals. A07 no external identity or action. A08 hash-bound inputs and verified readback. A09 aggregate logs. A10 reject invalid masks, nonfinite updates and overwrites. PASS for 47 root tests, one import test, formatting, checks and Clippy. CI covers the importer too.
