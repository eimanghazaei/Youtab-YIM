# Implementation architecture | Supplement to the 18-section design

[فارسی](ARCHITECTURE-FA.md) · [English design](DESIGN-18.md)

## Product boundaries

A Request contains either UTF-8 text or audio with a known sample rate. Suggested language, reference date, time zone and permitted history are optional. Identity and authorization come from a trusted environment. Training, inference and controlled execution are modules in one Rust project. Recognition and compilation have no external effects.

## Weights and training

[Official model](https://huggingface.co/TelegramMessenger/TinyASR) · [Manifest](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/checkpoints/manifest.json) · [Training](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/train/README.md) · [Reference runtime](https://github.com/dkaraush/tinyasr)

Find each pack by its declared languages. Record the revision, file path, SHA-256, origin, licenses of individual components, configuration, tokenizer, dimensions and actual tensor dtypes. Accept `model.safetensors` only after verifying training provenance. Both `model.dequantized.safetensors` and converted TZF files are excluded from training. Mark a language BLOCKED if its original is unavailable. Determine the family and parameter count from the files.

Begin with a frozen speech encoder and a trainable adapter. Label each example with text, a timestamp or span, intents, values, constraints, relations and status. Keep parallel data and paraphrases of one scenario in the same split. Mask loss for missing labels. With a frozen encoder, monitor transcription loss. Only unfreeze the last layers in a controlled experiment comparing WER and semantic accuracy. Save optimizer state, seed, sampler and data version with the master weights.

The rough estimate of 148–193 million parameters in FP32 requires about 592–772 decimal MB for weights alone. Gradients, optimizer, activations and caches require additional memory. Measure training memory on a real batch. Under memory pressure, reduce sequence length and microbatch size first and use gradient accumulation.

## Inference contract

Direct text bypasses the speech path. For speech, compare the direct and transcript paths. Partial results are for display only. Disagreement over an amount, negation or recipient requires clarification. Use the 512-dimensional vector for retrieval. Retain spans, audio times, raw values and typed values for extraction.

SemanticIR contains operations with unique IDs, evidence spans, intents, parameters, constraints, dependencies and unresolved fields. Text offsets are UTF-8 bytes at character boundaries. Audio times are milliseconds. Reject cycles, nonexistent references and incompatible types. Serialize the section 14 statuses in lowercase in JSON. UNDERSTOOD alone grants no permission to execute.

## Section 12 execution correction

The direct controller-to-tool arrow in the archived diagram grants no permission to execute. The executor must accept only a validated, authorized operation. Calculation results also grant no permission.

```mermaid
flowchart TD
 A[Validated DSL] --> B{Resolved and final?}
 B -->|No| C[Stop or clarify]
 B -->|Yes| D{Policy permits and approvals valid?}
 D -->|No| C
 D -->|Yes| E[Authorized operation]
 E --> F[Execute once]
 F --> G[Verify receipt]
```

Recheck policy for each operation and resource before producing an effect. Bind approval to identity, parameters, capability version and expiry. A change to the recipient or amount invalidates prior approval. If a timeout leaves the outcome unknown, look for a prior receipt first. Stop when adding different currencies without a valid conversion rule.

## Evaluation and extension

Each language pack and capability index depends on the encoder, tokenizer and schema versions. Switch atomically and retain the prior compatible version. Rebuild the relevant index after changing the encoder. Measure cold start, warm execution, language switching and concurrent queuing separately. Break down text and speech results by language, accent, noise and length. Report abstention and coverage with accuracy so that rejecting everything cannot count as success. Exact match requires correct intent, amount, currency, negation, relationships and approval conditions. Compare WER against the FP32 baseline on identical files.
