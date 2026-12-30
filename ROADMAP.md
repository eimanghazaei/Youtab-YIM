# Roadmap | 18 design sections

[فارسی](ROADMAP-FA.md) · [Project overview](README.md) · [Contributor instructions](AGENTS.md)

Section numbers match the design. M01 through M13 define the delivery sequence within section 18. Begin with M01.

## 1. Architecture foundations

M01

**Delivery criterion** — Record independence, offline operation and Rust requirements for all three languages.

## 2. Overall model architecture

M01 M06 M09

**Delivery criterion** — Trace both a speech request and a text request through to the DSL.

## 3. Speech network architecture

M03

**Delivery criterion** — Measure streaming and file WER with original FP32 weights.

## 4. Independent neural text model

M04

**Delivery criterion** — Verify all 12 layer dimensions and token offsets.

## 5. Shared semantic space for speech and text

M06

**Delivery criterion** — Measure speech-to-text and text-to-speech retrieval.

## 6. Intent understanding

M05 M07

**Delivery criterion** — Cover the 13 outputs and 10 relations in section 6.

## 7. Valid DSL generation

M09

**Delivery criterion** — Evaluate all seven validation levels and preservation of negation.

## 8. Capability search and selection

M08

**Delivery criterion** — Compare hybrid ranking against exact retrieval.

## 9. Extensible multilingual architecture

M11

**Delivery criterion** — Measure forgetting and speed changes after adding a language.

## 10. FP16 and FP8 precision policy

M02 M03 M12

**Delivery criterion** — Preserve FP32 training and reject dequantized weights.

## 11. Rust engine design

M02

**Delivery criterion** — Record module boundaries and queue size.

## 12. Financial calculations, authorization and tool execution

M10

**Delivery criterion** — Verify that direct executor access is impossible.

## 13. Model capacity and final size

M12

**Delivery criterion** — Measure peak training and inference memory separately for each device.

## 14. Training architecture

M04 M05 M06

**Delivery criterion** — Record all seven training stages and the contribution of each loss.

## 15. Required datasets

M04 M11

**Delivery criterion** — Record provenance, licensing, leakage checks and coverage of the eight data categories.

## 16. Acceptance criteria

M13

**Delivery criterion** — Report all 14 metrics in section 16 separately for each language.

## 17. Speed targets

M12

**Delivery criterion** — Report the eight section 17 targets, including p95 and cold-start timing.

## 18. Engineering roadmap

M13

**Delivery criterion** — Record evidence and a rollback point for all 13 milestones.

### The 13 milestones within section 18

#### Thirteen-stage roadmap

The numbering follows section 18. After M02, speech in M03 and text in M04–M05 can advance independently. M06 needs both paths. Evaluate all three languages from the first example.

#### M01 — Versioned Request, SemanticIR and DSL, section 14 statuses and intent registry

[PASS — Windows x64, 10 tests](docs/M01.md)

Turn examples for all three languages and both JSON documents from sections 7 and 14 into fixtures.

**Completion criterion** — Preserve money, negation, ambiguity and missing-reference information across round trips.

#### M02 — Rust workspace and FP32 reference backend

[PASS — CPU FP32, 14 tests plus local weights](docs/M02.md)

Implement safe tensor loading, gradients, saving and resuming training.

**Completion criterion** — Match small operator outputs and gradients against a numerical reference within recorded tolerances.

#### M03 — Original TinyASR weight audit for fa, nl and en

[Persian ASR correction and full text training](docs/fa-full.md)

[FP32 speech results and trilingual MLM pilot](docs/encoders.md)

[In progress — speech components](docs/M03.md)

Rebuild the matching speech features and decoder in Rust. Measure FP32 first.

**Completion criterion** — For each pack record provenance, intermediate output parity, transcript, WER and timing for streaming and files.

#### M04 — Corpus preparation, tokenizer and text encoder training from section 4

[Frozen training and command evaluation](docs/mixed.md)

[Persian ASR correction and full text training](docs/fa-full.md)

[FP32 speech results and trilingual MLM pilot](docs/encoders.md)

[M04–M05 multilingual text baseline and limits](docs/text-baseline.md)

Record the split, MLM training, seed and data version.

**Completion criterion** — Recover original text offsets, Persian zero-width non-joiners, numbers and unknown words. Report validation loss.

#### M05 — Intent, entity and negation training with near matches

[Two 300-request intent and detail diagnostics with frozen weights](docs/frames.md)

[Frozen training and command evaluation](docs/mixed.md)

[M04–M05 multilingual text baseline and limits](docs/text-baseline.md)

Establish the text baseline with F1 and a confusion matrix per language.

**Completion criterion** — Demonstrate that the model distinguishes making a payment, checking a payment and changing the amount.

#### M06 — Audio adapter and 512-dimensional alignment

The [component report](docs/components.md) records retrieval on 24 FLEURS recordings. Speech intent evaluation remains open.

[Component evidence and open requirements](docs/components.md)

Compare transcript, direct speech and fused paths on identical examples.

**Completion criterion** — Measure how each path contributes to intent errors and WER degradation.

#### M07 — Multi-operation graph construction

[Component evidence and open requirements](docs/components.md)

Extract dependencies, corrections, cancellations and condition scope from spans.

**Completion criterion** — Produce four nodes for the invoice example and block sending until approved.

#### M08 — Dynamic capability registration and ranking

[Component evidence and open requirements](docs/components.md)

Evaluate exact indexing, BM25, fusion and reranking on similar capabilities.

**Completion criterion** — Record Top-1, Recall@5 and behavior for unknown capabilities against a fixed catalog revision.

#### M09 — IR to AST and DSL in Rust

[Component evidence and open requirements](docs/components.md)

Implement the seven section 7 checks and cycle detection.

**Completion criterion** — Reject invalid output and turn ambiguities into clarification requests.

#### M10 — Connect calculations, authorization and local tools

[Component evidence and open requirements](docs/components.md)

Exercise the test receipt tool with denial, expiration, cancellation and repeated execution.

**Completion criterion** — Confirm zero unauthorized effects and no duplicate effect when replaying the same request.

#### M11 — Complete the three language packs and test adding a language

[Component evidence and open requirements](docs/components.md)

Test version compatibility, code-switching and rollback to the previous pack.

**Completion criterion** — Record quality regressions for each language and response times before and after the addition.

#### M12 — Profile CPU, CUDA and Metal on available hardware

[Component evidence and open requirements](docs/components.md)

Evaluate FP16 after the FP32 baseline. Separate load and queue costs.

**Completion criterion** — Produce the section 17 table with quality, RAM and VRAM. Identify untested hardware explicitly.

#### M13 — Independent evaluation and local offline release package

[Component evidence and open requirements](docs/components.md)

Test on untouched data and verify clean installation and version rollback.

**Completion criterion** — Record evidence, results and status per language for every metric in sections 16 and 17.
