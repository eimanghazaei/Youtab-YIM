# Task list | 18 design sections

[فارسی](TODO-FA.md) · [Project overview](README.md) · [Contributor instructions](AGENTS.md)

Section numbers match the design. M01 through M13 define the delivery sequence within section 18. Begin with M01.

## 1. Architecture foundations

M01

- [x] Record independence, offline operation and Rust requirements for all three languages.

## 2. Overall model architecture

M01 M06 M09

- [ ] Trace both a speech request and a text request through to the DSL.

## 3. Speech network architecture

M03

- [ ] Measure streaming and file WER with original FP32 weights.

## 4. Independent neural text model

M04

- [ ] Verify all 12 layer dimensions and token offsets.

## 5. Shared semantic space for speech and text

M06

- [ ] Measure speech-to-text and text-to-speech retrieval.

## 6. Intent understanding

M05 M07

- [ ] Cover the 13 outputs and 10 relations in section 6.

## 7. Valid DSL generation

M09

- [ ] Evaluate all seven validation levels and preservation of negation.

## 8. Capability search and selection

M08

- [ ] Compare hybrid ranking against exact retrieval.

## 9. Extensible multilingual architecture

M11

- [ ] Measure forgetting and speed changes after adding a language.

## 10. FP16 and FP8 precision policy

M02 M03 M12

- [x] Preserve FP32 training and reject dequantized weights.

## 11. Rust engine design

M02

- [x] Record module boundaries and queue size.

## 12. Financial calculations, authorization and tool execution

M10

- [ ] Verify that direct executor access is impossible.

## 13. Model capacity and final size

M12

- [ ] Measure peak training and inference memory separately for each device.

## 14. Training architecture

M04 M05 M06

- [ ] Record all seven training stages and the contribution of each loss.

## 15. Required datasets

M04 M11

- [ ] Record provenance, licensing, leakage checks and coverage of the eight data categories.

## 16. Acceptance criteria

M13

- [ ] Report all 14 metrics in section 16 separately for each language.

## 17. Speed targets

M12

- [ ] Report the eight section 17 targets, including p95 and cold-start timing.

## 18. Engineering roadmap

M13

- [ ] Record evidence and a rollback point for all 13 milestones.

### The 13 milestones within section 18

#### Codex task list

Mark each task complete only after recording evidence in its milestone report. Every item started open.

#### M01 — Versioned Request, SemanticIR and DSL, section 14 statuses and intent registry

[PASS — Windows x64, 10 tests](docs/M01.md)

- [x] Turn examples for all three languages and both JSON documents from sections 7 and 14 into fixtures.
- [x] Preserve money, negation, ambiguity and missing-reference information across round trips.

#### M02 — Rust workspace and FP32 reference backend

[PASS — CPU FP32, 14 tests plus local weights](docs/M02.md)

- [x] Implement safe tensor loading, gradients, saving and resuming training.
- [x] Match small operator outputs and gradients against a numerical reference within recorded tolerances.

#### M03 — Original TinyASR weight audit for fa, nl and en

[Persian ASR correction and full text training](docs/fa-full.md)

[FP32 speech results and trilingual MLM pilot](docs/encoders.md)

[In progress — speech components](docs/M03.md)

- [x] Rebuild the matching speech features and decoder in Rust. Measure FP32 first.
- [ ] For each pack record provenance, intermediate output parity, transcript, WER and timing for streaming and files.

- [x] Correct standalone fa projection scaling and compare greedy and beam decoding on development audio.
- [ ] Complete speaker-separated evaluation. Keep Dutch audio blocked pending an original master.

#### M04 — Corpus preparation, tokenizer and text encoder training from section 4

[Frozen training and command evaluation](docs/mixed.md)

[Persian ASR correction and full text training](docs/fa-full.md)

[FP32 speech results and trilingual MLM pilot](docs/encoders.md)

[M04–M05 multilingual text baseline and limits](docs/text-baseline.md)

- [x] Record the split, MLM training, seed and data version.
- [x] Recover original text offsets, Persian zero-width non-joiners, numbers and unknown words. Report validation loss.

- [x] Start the full 12-layer FP32 run for fa, nl and en and verify checkpoint recovery.
- [x] Launch the educational and conversational FP32 runs and restore each first checkpoint.
- [x] Compare three branches on shared dev data and launch isolated FP32 corrections with the original encoder frozen.
- [ ] Audit conversational register, privacy and cross-source leakage before any promotion.
- [ ] Review cross-scenario paraphrases, verify SentencePiece interoperability and complete and evaluate all six epochs.

#### M05 — Intent, entity and negation training with near matches

[Intent and detail diagnostics on 300 requests with frozen weights](docs/frames.md)

[Frozen training and command evaluation](docs/mixed.md)

[M04–M05 multilingual text baseline and limits](docs/text-baseline.md)

- [x] Establish the text baseline with F1 and a confusion matrix per language.
- [ ] Demonstrate that the model distinguishes making a payment, checking a payment and changing the amount.

#### M06 — Audio adapter and 512-dimensional alignment

The [component report](docs/components.md) records retrieval on 24 FLEURS recordings. Speech intent evaluation remains open.

[Component evidence and open requirements](docs/components.md)

- [ ] Compare transcript, direct speech and fused paths on identical examples.
- [ ] Measure how each path contributes to intent errors and WER degradation.

#### M07 — Multi-operation graph construction

[Component evidence and open requirements](docs/components.md)

- [ ] Extract dependencies, corrections, cancellations and condition scope from spans.
- [x] Produce four nodes for the invoice example and block sending until approved.

#### M08 — Dynamic capability registration and ranking

[Component evidence and open requirements](docs/components.md)

- [ ] Evaluate exact indexing, BM25, fusion and reranking on similar capabilities.
- [ ] Record Top-1, Recall@5 and behavior for unknown capabilities against a fixed catalog revision.

#### M09 — IR to AST and DSL in Rust

[Component evidence and open requirements](docs/components.md)

- [ ] Implement the seven section 7 checks and cycle detection.
- [x] Reject invalid output and turn ambiguities into clarification requests.

#### M10 — Connect calculations, authorization and local tools

[Component evidence and open requirements](docs/components.md)

- [x] Exercise the test receipt tool with denial, expiration, cancellation and repeated execution.
- [x] Confirm zero unauthorized effects and no duplicate effect when replaying the same request.

#### M11 — Complete the three language packs and test adding a language

[Component evidence and open requirements](docs/components.md)

- [ ] Test version compatibility, code-switching and rollback to the previous pack.
- [ ] Record quality regressions for each language and response times before and after the addition.

#### M12 — Profile CPU, CUDA and Metal on available hardware

[Component evidence and open requirements](docs/components.md)

- [ ] Evaluate FP16 after the FP32 baseline. Separate load and queue costs.
- [ ] Produce the section 17 table with quality, RAM and VRAM. Identify untested hardware explicitly.

#### M13 — Independent evaluation and local offline release package

[Component evidence and open requirements](docs/components.md)

- [ ] Test on untouched data and verify clean installation and version rollback.
- [ ] Record evidence, results and status per language for every metric in sections 16 and 17.
