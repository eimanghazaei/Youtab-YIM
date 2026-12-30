# Youtab Intent Model | Start here

[Frozen training and command evaluation](docs/mixed.md)

[Persian ASR correction and full text training](docs/fa-full.md)

[FP32 speech results and trilingual MLM pilot](docs/encoders.md)

[فارسی](README-FA.md) · [Contributor instructions](AGENTS.md) · [Task list](TODO.md) · [Security policy](.github/SECURITY.md)

**Copyright © 2026 Youtab B.V. All rights reserved.** [Proprietary license](LICENSE).

YIM is an offline Rust research project for Persian, Dutch and English speech and text. This repository contains source code, specifications and synthetic examples. Local model files, corpora and training outputs are excluded.

[Engineering reports](docs/components.md) · [Text baseline](docs/text-baseline.md)

## Current status

English documents use the base name. Each Persian edition ends in `-FA.md`. See [bilingual updates](docs/translation.md) and [speech component results](docs/M03.md).

The trilingual data contracts and local validation are complete. The FP32 reference backend passes small numerical tests. Both original speech checkpoints run in Rust. `Recognizer::persian()` uses the corrected standalone fa model. `Recognizer::load()` retains en-fa for bilingual callers. Dutch ASR is blocked because the available checkpoint was recovered from quantized weights. The CLI works with annotated input. Neural understanding and production performance have yet to be demonstrated.

See the [M01 evidence and setup](docs/M01.md), [M02 numerical reference and weight audit](docs/M02.md) and [import comparison](docs/import.md).

## Original package before integration

The first package contained specifications and startup instructions for the standalone YIM project in Codex. It contained no executable code, data or weights. No model had been trained. Performance figures were targets.

## Integrated package

The updated package includes the original Rust starter code and examples. Weights remain separate. A smaller shared text model completed six FP32 epochs. FP32 training of the 12-layer trilingual encoder has started. Release qualification is pending.

## Owner's final precision decision

Start speech training from Telegram's original FP32 checkpoint. Use FP32 for reference training, master weight storage and baseline evaluation. This decision supersedes the earlier proposal in section 3 to convert weights before training. FP16 is a derived format for inference evaluation only. FP8 is experimental. INT4 and INT8 are excluded from the primary path. Never label weights recovered from a quantized model as originals.

## Reading order

1. Read the [complete design, examples, goals and references](DESIGN-18.md), covering 18 sections and a summary. Chat references were converted to links and equations to Markdown.
2. Follow the [implementation architecture and corrections](ARCHITECTURE.md) for the latest decisions. These take precedence when interpreting the design.
3. Track work in the [roadmap](ROADMAP.md) and [task list](TODO.md).
4. Give Codex the [startup instructions](CODEX-START.md) in this project.

Work only in the designated root. YIM is a working name. Keep the system independent of Simorgh and general-purpose LLMs. Persian, Dutch and English have equal priority. Reasoning about novel problems is deliberately limited. Returning an unknown result is acceptable. Report scores only after measurement.

## Historical ZIP status at the start of M01

Read [AGENTS.md](AGENTS.md) first and continue from the existing code. Both tracking documents cover 18 design sections with 13 milestones inside section 18. After configuring the local directories as shown in [M01](docs/M01.md), run `cargo test --locked` and this PowerShell command.

```powershell
Get-Content -Raw -Encoding UTF8 examples/invoice.json | cargo run --locked --quiet
```

At import, the CLI accepted only annotated IR on stdin, checked basic structure and invoked no tools or models. The starter report recorded successful Linux formatting, checking, Clippy with warnings denied, three contract tests, an invoice smoke test, and rejection of incomplete input and forged authorization. Windows validation, a comprehensive security audit, training and model evaluation were still outstanding. The remaining M01 tasks then included reminder conversion to IR, evidence spans, typed parameters, intent registry validation and security tests.

[weights.json](weights.json) defines a separate download manifest. Checkpoint paths are relative to `resources/TinyASR`. Reuse existing local files with the correct digest. The Dutch filename is for identification only. Keep any recovered Dutch weight outside the training list in the evaluation area. F32 storage alone does not establish original training provenance.
