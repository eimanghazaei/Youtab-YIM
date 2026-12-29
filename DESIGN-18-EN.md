# Architecture for a specialized speech and text intent model

[فارسی](DESIGN-18-FA.md) · [Implementation decisions](ARCHITECTURE.en.md) · [Milestones](ROADMAP.en.md)

> **Reading this design today.** The original proposal below preserves its historical FP16 recommendations and estimates. The [owner's final decision](README.en.md) requires original FP32 masters for training and baseline evaluation. Only a derived inference experiment may use FP16. The corrected execution path in [the architecture supplement](ARCHITECTURE.en.md) governs section 12. Performance figures are engineering targets.

I propose a **specialized multilingual, multimodal neural model that understands instructions, extracts meaning and converts requests into structured operations**.

It should work independently and offline on CPUs and GPUs. Its core functions must be independent of any general-purpose LLM.

The working name is **Youtab Intent Model (YIM)**. The design is independent of Simorgh.

---

# 1. Architecture foundations

| Property | Design decision |
|---|---|
| Core language | Rust |
| Inference engine | Rust |
| Target training engine | Rust |
| Neural architecture | Multimodal multi-task learning |
| Speech architecture | TinyASR / Zipformer / Zapformer |
| Text architecture | Bidirectional Transformer encoder |
| Link between speech and text | Shared semantic embedding |
| Primary weight precision in the proposal | FP16 |
| Sensitive computations | FP32 |
| FP8 | Optional after quality evaluation |
| INT4 and INT8 | Outside the primary model path |
| Initial languages | Persian, Dutch, English |
| Adding a language | Language adapter and independent language pack |
| Live speech | Streaming |
| Offline processing | Full support |
| DSL generation | Typed semantic parsing |
| Capability search | Hybrid semantic retrieval |
| Exact calculations | Rust Decimal / Rational |
| General-purpose LLM dependency | Zero within the supported domain |
| Hardware | CPU, NVIDIA GPU, Apple Silicon |

**Quality and accuracy come first.** Reducing model size is secondary.

---

# 2. Overall model architecture

```mermaid
flowchart TD
    A[Speech input] --> B[Audio Frontend]
    C[Text input] --> D[Text Frontend]

    B --> E[Language Identification]
    D --> E

    E --> F[Language Router]

    F --> G[Speech Encoder]
    F --> H[Text Encoder]

    G --> I[Speech Recognition]
    G --> J[Audio Projection]
    H --> K[Text Projection]

    I --> H

    J --> L[Shared Semantic Space]
    K --> L

    L --> M[Semantic Fusion]

    M --> N[Intent Detection]
    M --> O[Parameter Extraction]
    M --> P[Constraint Detection]
    M --> Q[Relation Extraction]
    M --> R[Uncertainty Detection]

    N --> S[Semantic Representation]
    O --> S
    P --> S
    Q --> S
    R --> S

    S --> T[Capability Retrieval]
    T --> U[DSL Compiler]
    U --> V[Semantic Validation]
    V --> W[Structured Output]
```

The architecture supports three tasks together.

- Understand meaning directly from speech.
- Understand typed text.
- Compare the meaning extracted from speech with the meaning of its transcript.

The intended benefit is to reduce the dependence of intent recognition on a perfectly accurate transcript.

---

# 3. Speech network architecture

## 3.1. Using TinyASR

Retain the knowledge in pretrained TinyASR encoders unless there is a specific reason to train a speech model from scratch.

Telegram released two architecture families for training.

- Zipformer with TDT/LSTM
- Zapformer v10 c6

The release includes FP32 weights, fine-tuning tools and recipes for training from scratch. [Training guide](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/train/README.md)

### Critical quality consideration

Some published FP32 weights come from original training masters. Others were recovered from quantized models. [TinyASR model card](https://huggingface.co/TelegramMessenger/TinyASR)

Converting INT4 to FP16 cannot restore lost information.

The original proposal ranked options in this order.

1. Original trained FP32 weights.
2. Direct conversion from FP32 to FP16.
3. Fine-tuning on high-quality data.
4. If the original is unavailable, an experiment to assess whether retraining can recover quality.

When this proposal was written, the official manifest had yet to confirm original FP32 provenance for the Persian, Dutch and English packs. Resolve provenance before finalizing the speech model. The [subsequent audit](docs/M02.md) records the current result.

## 3.2. Speech processing

```mermaid
flowchart TD
    A[Microphone / Audio File] --> B[Resampling 16 kHz]
    B --> C[Voice Activity Detection]
    C --> D[Acoustic Features]
    D --> E[Speech Encoder]
    E --> F[Acoustic Representation]
    F --> G[ASR Decoder]
    F --> H[Semantic Adapter]
    G --> I[Transcript]
    H --> J[Semantic Embedding]
```

| Property | Proposed specification |
|---|---|
| Sample rate | 16 kHz |
| Channels | Mono |
| Acoustic features | Log-Mel filterbank matching the checkpoint |
| Initial feature dimension | 80, subject to model compatibility |
| Processing | Streaming and full context |
| Encoder | TinyASR initial weights |
| Semantic adapter | 4–8 million parameters |
| Semantic output | 512 dimensions |
| Timing output | Word timestamps |
| End of speech | End-of-turn detection |

### Why retain the speech encoder?

The encoder has already learned much of the phonetic structure, pronunciation, timing and acoustic patterns of speech.

An Interspeech 2023 study showed that a pretrained ASR encoder with trainable adapters can support intent recognition and slot extraction. [Study](https://www.isca-archive.org/interspeech_2023/huang23_interspeech.html)

---

# 4. Independent neural text model

An **encoder-only Transformer** can examine the entire sentence and relationships between words in both directions.

A single word can change the operation.

> Transfer 500 euros.

> Do not transfer 500 euros.

The model must recognize the scope of negation over the operation.

## 4.1. Text encoder specification

| Parameter | Proposed value |
|---|---:|
| Layers | 12 |
| Hidden dimension | 512 |
| Attention heads | 8 |
| Head dimension | 64 |
| FFN dimension | 1,408 |
| Activation | SwiGLU |
| Normalization | RMSNorm |
| Position encoding | RoPE |
| Vocabulary | 32,768 |
| Initial context | 2,048 tokens |
| Extended context | 8,192 tokens after additional training |
| Attention | Bidirectional |
| Initial dropout | 0.1 |
| Precision | FP16/FP32 |
| Approximate parameter count | 55.3 million |
| Approximate FP16 weight size | 111 MB |

### Parameter count

Embedding

$$32768 \times 512 = 16,777,216$$

Attention per layer

$$4 \times 512^2 = 1,048,576$$

SwiGLU per layer

$$3 \times 512 \times 1408 = 2,162,688$$

Approximate total

$$16,777,216+12(1,048,576+2,162,688)\approx55.3M$$

This capacity is an engineering starting point. Evaluation must establish whether it is sufficient.

## 4.2. Tokenizer

The proposed tokenizer is **SentencePiece Unigram with byte fallback**.

| Capability | Purpose |
|---|---|
| Subword tokenization | Shorter sequences |
| Byte fallback | Coverage of unknown characters |
| Unicode normalization | Controlled normalization |
| Persian normalization | Handle variants of ی and ک and the zero-width non-joiner |
| Number preservation | Keep numerical values exact |
| Original offset mapping | Locate the user's original phrase |
| Vocabulary extension | Add languages |

Always retain the original text so normalization cannot silently change account numbers, amounts, file names, identifiers or usernames.

---

# 5. Shared semantic space for speech and text

The model should learn that the four inputs below express the same meaning.

| Input | Language |
|---|---|
| A recording of someone saying “گزارش فروش را بساز” | Persian |
| گزارش فروش را تهیه کن | Persian |
| Maak een verkooprapport | Dutch |
| Generate a sales report | English |

All four should have nearby semantic representations.

```mermaid
flowchart TD
    A[Persian Audio] --> E[Audio Projection]
    B[Persian Text] --> F[Text Projection]
    C[Dutch Text] --> F
    D[English Text] --> F
    E --> G[512D Semantic Space]
    F --> G
    G --> H[Generate Sales Report]
```

## Training techniques

Combine three methods.

- Contrastive learning
- Cross-modal alignment
- Multilingual representation learning

Initial similarity function

$$Similarity(A,T)=\frac{A\cdot T}{\|A\|\|T\|}$$

Training brings examples with the same meaning closer and separates examples with operational differences.

### Challenging training pairs

| First instruction | Second instruction | Expected relationship |
|---|---|---|
| Make an invoice | Create an invoice | Equivalent |
| Create an invoice | Delete an invoice | Different |
| Pay | Do not pay | Opposite |
| Display the report | Send the report | Different |
| Pay 50 euros | Pay 500 euros | Same intent, different parameter |
| Check the payment | Execute the payment | Different |

To avoid errors in numbers, names and constraints, preserve token representations and extracted values alongside the semantic vector when constructing a command.

---

# 6. Intent understanding

Multiple specialized outputs share a single encoder pass.

## 6.1. Neural outputs

| Component | Task |
|---|---|
| Domain head | Identify the domain |
| Intent head | Identify the operation |
| Multi-intent head | Detect several requests at once |
| Slot head | Extract parameters |
| Entity head | Detect people, organizations and objects |
| Constraint head | Find restrictions and prohibitions |
| Negation head | Detect negation and its scope |
| Temporal head | Identify time, dates and ordering |
| Relation head | Capture dependencies between operations |
| Reference head | Resolve references to earlier context |
| Uncertainty head | Detect ambiguity |
| Out-of-domain head | Recognize requests beyond the model's capabilities |
| Capability head | Find related capabilities |

The model does not need to rerun the full encoder for each task.

## 6.2. Multi-step requests

Consider the following request.

> Find last month's unpaid invoices, calculate their total, generate a PDF report and do not send it to the manager until I approve.

The model must identify four operations and their relationships.

```mermaid
flowchart TD
    A[Find unpaid invoices] --> B[Calculate total]
    A --> C[Generate report]
    B --> C
    C --> D{Has the user approved sending?}
    D -->|No| E[Hold delivery]
    D -->|Yes| F[Send to the manager]
```

This requires extracting the sentence's semantic structure and operation dependencies. Use **span extraction, relation classification and graph construction**.

Distinguish these relations.

- `depends_on`
- `before`
- `after`
- `requires_approval`
- `prohibited`
- `conditional`
- `parallel`
- `references`
- `corrects`
- `cancels`

---

# 7. Valid DSL generation

Use compiler design principles. The neural model extracts meaning and the Rust compiler converts it into a valid structure.

```mermaid
flowchart TD
    A[Semantic Predictions] --> B[Typed Semantic IR]
    B --> C[Entity Resolution]
    C --> D[Capability Matching]
    D --> E[AST Construction]
    E --> F[Type Checking]
    F --> G[Constraint Checking]
    G --> H[Dependency Validation]
    H --> I{Valid?}
    I -->|Yes| J[Canonical DSL]
    I -->|No| K[Clarification Required]
```

## Expected output example

The example keeps the original Persian language code for fixture compatibility.

```json
{
  "dsl_version": "1.0",
  "language": "fa",
  "status": "needs_clarification",
  "operations": [
    {
      "id": "op_1",
      "intent": "invoice.search",
      "parameters": {
        "payment_status": "unpaid",
        "period": "previous_calendar_month"
      }
    },
    {
      "id": "op_2",
      "intent": "finance.sum",
      "inputs": {
        "invoices": {
          "ref": "op_1.results"
        }
      },
      "depends_on": ["op_1"]
    },
    {
      "id": "op_3",
      "intent": "report.generate",
      "parameters": {
        "format": "pdf"
      },
      "depends_on": ["op_1", "op_2"]
    },
    {
      "id": "op_4",
      "intent": "message.send",
      "parameters": {
        "recipient_role": "manager"
      },
      "depends_on": ["op_3"],
      "constraints": {
        "approval_required": true
      }
    }
  ],
  "unresolved": [
    {
      "operation": "op_4",
      "field": "recipient_identity"
    }
  ]
}
```

## Seven levels of validation

| Level | Check |
|---|---|
| 1 | Syntax |
| 2 | Schema |
| 3 | Data types |
| 4 | Capability exists |
| 5 | Parameters are valid |
| 6 | Dependencies and constraints are valid |
| 7 | Meaning matches the original request |

A compiler can guarantee structurally valid DSL output. Semantic correctness still requires model evaluation.

---

# 8. Capability search and selection

Small models can confuse similar capabilities. Use **hybrid retrieval and reranking**.

```mermaid
flowchart TD
    A[User Semantic Query] --> B[Dense Vector Search]
    A --> C[Lexical Search]
    A --> D[Schema Matching]

    B --> E[Candidate Fusion]
    C --> E
    D --> E

    E --> F[Neural Reranker]
    F --> G[Constraint Filter]
    G --> H{Unique Match?}
    H -->|Yes| I[Selected Capability]
    H -->|No| J[Clarification]
```

### Search stages

1. Semantic search with 512-dimensional vectors.
2. Lexical search with BM25.
3. Match capability input and output schemas.
4. Fuse results with reciprocal rank fusion.
5. Rerank with a small cross-encoder.
6. Verify constraints and type compatibility.

### Scaling the capability catalog

| Capability count | Proposed method |
|---|---|
| 1–1,000 | Exact vector search |
| 1,000–10,000 | Exact SIMD or ANN depending on benchmarks |
| 10,000–100,000 | HNSW |
| Above 100,000 | Partitioned index and hierarchical search |

These boundaries are starting points and may change after measurement.

Load capabilities dynamically from a manifest. Adding a capability may be possible without retraining the model.

---

# 9. Extensible multilingual architecture

Separate a shared core from loadable language packs to keep processing costs manageable as languages are added.

```mermaid
flowchart TD
    A[Language Router] --> B[Persian Pack]
    A --> C[Dutch Pack]
    A --> D[English Pack]
    A --> E[Future Language Pack]

    B --> F[Shared Semantic Backbone]
    C --> F
    D --> F
    E --> F

    F --> G[Universal Intent Representation]
    G --> H[Language Independent DSL]
```

Each language pack contains these components.

- Speech encoder
- Speech decoder
- Text adapter
- Language-specific embeddings
- Text normalization
- Number and date parser
- Language calibration
- Evaluation dataset

## Preventing forgetting in existing languages

Combine the following methods.

- Frozen shared backbone
- Language-specific adapters
- Continual learning
- Experience replay
- Knowledge distillation
- Regression evaluation

When adding a fourth language, initially train only its adapter and language-specific components.

Keep the previous version active until evaluation confirms quality for existing languages.

### Code-switching

The model must also handle mixed-language requests such as these.

> یک React application بساز و database را PostgreSQL قرار بده.

> Maak een rapport van alle unpaid invoices.

This requires dedicated code-switching training and phrase-level routing.

---

# 10. FP16 and FP8 precision policy

The original first-version proposal used FP16 with sensitive computations in FP32.

| Component | Proposed precision |
|---|---|
| Training master weights | FP32 |
| Inference weights | FP16 |
| Matrix multiplication | FP16 with FP32 accumulation on supported hardware |
| Softmax | FP32 |
| RMSNorm | FP32 |
| Loss calculation | FP32 |
| Similarity scoring | FP32 |
| Confidence calibration | FP32 |
| FP8 | Experimental |
| Monetary calculations | Decimal / Integer |
| Exact fractions | Rational |

### Why defer FP8 as the default?

FP8 reduces numerical precision and requires careful scaling. Smaller data types alone do not ensure faster execution on every processor.

Given the available hardware at design time, the proposal prioritized FP16. On CPUs without fast FP16 execution, the Rust engine must support FP32.

---

# 11. Rust engine design

Build the model core as one Rust project with independent modules.

| Module | Responsibility |
|---|---|
| `tensor` | Tensors and memory management |
| `backend` | CPU or GPU selection |
| `audio` | Signal processing |
| `speech` | Speech encoder and decoder execution |
| `text` | Text processing |
| `tokenizer` | Tokenization |
| `alignment` | Speech and text alignment |
| `semantic` | Semantic representation |
| `intent` | Intent recognition |
| `entities` | Entity extraction |
| `relations` | Dependencies between operations |
| `constraints` | Restrictions |
| `retrieval` | Capability search |
| `reranker` | Reranking |
| `compiler` | DSL generation |
| `validator` | Validation |
| `calibration` | Model confidence calibration |
| `training` | Training and optimization |
| `evaluation` | Quality evaluation |
| `model_registry` | Model version management |

### Performance optimization

- SIMD
- AVX2 and AVX-512 on compatible hardware
- ARM NEON
- CUDA
- Metal
- Memory mapping
- Zero-copy buffers
- Tensor reuse
- Operator fusion
- Streaming inference
- Asynchronous I/O
- Bounded thread pool
- Dynamic batching
- Managed cache
- Lazy loading
- Backpressure

The Rust requirement covers control flow, memory management, training and inference. Specialized CUDA and Metal library interfaces can provide hardware acceleration.

**The original TinyASR runtime is optimized for INT4.** High-quality FP16 execution requires a Rust inference path and weight adaptation. Porting Telegram's training recipes to Rust is a separate engineering task.

---

# 12. Financial calculations, authorization and tool execution

Connect the neural model to three deterministic Rust modules within the standalone product. They are independent of Simorgh.

The diagram preserves the original design. The [corrected authorization flow](ARCHITECTURE.en.md) is mandatory.

```mermaid
flowchart TD
    A[Validated DSL] --> B[Execution Controller]

    B --> C[Financial Engine]
    B --> D[Permission Engine]
    B --> E[Tool Executor]

    D --> F{Authorized?}
    F -->|Yes| G[Approved Operation]
    F -->|No| H[Blocked]

    C --> G
    G --> E
    E --> I[Execution Receipt]
    I --> J[Result Verification]
```

### Financial engine

- Decimal
- Rational
- Arbitrary-precision integers
- Currency-aware arithmetic
- Deterministic rounding
- Overflow detection
- Calculation trace

### Permission engine

- RBAC
- ABAC
- Explicit deny
- Approval requirements
- Scope validation
- Capability permissions
- Audit records

### Tool engine

- Typed input and output
- Dynamic tool registry
- Timeout
- Cancellation
- Idempotency
- Retry policy
- Transaction handling
- Result verification

The neural model may detect a request to transfer money. The deterministic engine must verify authorization using a trusted identity. The user's text alone grants no permission.

---

# 13. Model capacity and final size

Initial FP16 estimates for the proposed architecture follow.

| Component | Approximate parameters | Weight size |
|---|---:|---:|
| Active speech model | 60–75M | 120–150 MB |
| Text encoder | 55.3M | 111 MB |
| Audio semantic adapter | 4–8M | 8–16 MB |
| Text language adapter | 2–4M | 4–8 MB |
| Semantic fusion | 4–8M | 8–16 MB |
| Intent and entity heads | 3–6M | 6–12 MB |
| Relation and constraint heads | 2–5M | 4–10 MB |
| Neural reranker | 10–20M | 20–40 MB |
| Language identification | 8–12M | 16–24 MB |
| **Total active** | **148–193M** | **297–387 MB** |

This estimate includes one active speech pack. Calculate the actual capacity of the three speech encoders from the real checkpoints.

| Configuration | Approximate target |
|---|---:|
| Text processing with required components | 150–220 MB |
| Speech and text with one active language | 300–400 MB |
| Complete three-language installation | About 550–750 MB |
| Target operating RAM | 600 MB to 1.5 GB |

These figures are design budgets pending runtime measurement.

---

# 14. Training architecture

Train in stages to reduce interference between tasks.

## Stage one — Language training

- Sentence structure
- Relationships between words
- Verbs
- Tenses
- Pronouns
- Negation
- Conditional sentences
- Incomplete phrases
- Colloquial language

Proposed methods

- Masked language modeling
- Span masking
- Multilingual contrastive learning

## Stage two — Intent and parameter training

Each sentence has labeled data like the following. The Persian sentence asks for a reminder for Ali tomorrow at five.

```json
{
  "text": "فردا ساعت پنج به علی یادآوری کن",
  "language": "fa",
  "intent": "reminder.create",
  "entities": {
    "recipient": "علی",
    "date": "tomorrow",
    "hour": 5
  },
  "ambiguity": [
    "am_or_pm"
  ]
}
```

The model must learn to leave the meridiem unresolved when the user has not specified morning or evening.

## Stage three — Speech and text alignment

Use triples containing the following.

- Real audio
- Correct transcript
- Correct semantic structure

## Stage four — Complex requests

- Multiple operations in one sentence
- Conditions
- Exceptions
- Prohibitions
- Changes of mind
- Corrections to information
- References to prior conversation
- Temporal dependencies

## Stage five — Capability selection

Train with positive examples and difficult negatives drawn from real capabilities.

## Stage six — Recognizing limitations

Distinguish these outcomes.

- `UNDERSTOOD`
- `NEEDS_CLARIFICATION`
- `UNKNOWN_INTENT`
- `UNSUPPORTED_CAPABILITY`
- `CONFLICTING_CONSTRAINTS`
- `INSUFFICIENT_CONTEXT`

## Stage seven — Joint training

Proposed overall loss

$$
\begin{aligned}
L ={}&
\lambda_1 L_{ASR}
+\lambda_2 L_{Intent}\\
&+\lambda_3 L_{Slot}
+\lambda_4 L_{Alignment}\\
&+\lambda_5 L_{Constraint}
+\lambda_6 L_{Relation}\\
&+\lambda_7 L_{Retrieval}
+\lambda_8 L_{OOD}
\end{aligned}
$$

Tune each task weight using validation results, gradient magnitudes and interference between tasks.

---

# 15. Required datasets

The original MASSIVE research dataset is a suitable starting point. It contains over a million examples across 51 languages, 60 intents, 18 domains and 55 slot types. [Paper](https://aclanthology.org/2023.acl-long.235/)

Speech-MASSIVE supports speech evaluation in 12 languages including Dutch. Dedicated Persian and English speech data must be sourced separately. [Dataset](https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE)

### Initial custom data budget

| Data category | Proposed count across three languages |
|---|---:|
| Simple requests | 90,000 |
| Multi-step requests | 45,000 |
| Negative requests | 30,000 |
| Ambiguous requests | 30,000 |
| Out-of-domain requests | 30,000 |
| Choosing between similar capabilities | 45,000 |
| Parameter and number extraction | 60,000 |
| Multi-turn conversations | 30,000 |
| **Initial target total** | **360,000** |

This budget covers specialized request understanding. Training the text encoder from scratch also requires a much larger language corpus.

Separate test and training data by speaker, sentence template, scenario and request family. This helps distinguish genuine understanding from memorization.

---

# 16. Model acceptance criteria

Define success before construction.

| Metric | Engineering target |
|---|---:|
| Language identification with sufficient speech | ≥99% |
| In-domain text intent recognition | ≥98% |
| In-domain speech intent recognition | ≥96% |
| Parameter extraction F1 | ≥97% |
| Negation and prohibition F1 | ≥99% |
| Capability selection Top-1 | ≥97% |
| Capability selection Recall@5 | ≥99% |
| Structural validity of generated DSL | 100% |
| Exact semantic match for simple DSL | ≥97% |
| Exact semantic match for multi-step DSL | ≥92% |
| WER degradation from the speech baseline | At most 0.5 percentage points |
| Quality degradation for an existing language after adding another | At most 0.3 percentage points |
| Unauthorized executions in controlled tests | Zero |
| Financial calculation errors in reference tests | Zero |

**These are acceptance targets.** No current performance or training outcome is guaranteed. Evaluate all three languages independently.

---

# 17. Speed targets

Use short text requests with the model loaded and exclude external tool execution time.

| Operation | Initial target |
|---|---:|
| Text language detection | Under 5 ms |
| Text processing on CPU | Under 100 ms |
| Text processing on GPU | Under 30 ms |
| Search across 1,000 capabilities | Under 10 ms |
| DSL generation and validation | Under 5 ms |
| First live speech output | Under 300 ms |
| Audio file processing | At least 5 times real time |
| End-to-end text path on CPU | Under 150 ms |

Measure the 95th percentile on specified hardware at a fixed input length.

Telegram's INT4 runtime speed cannot be directly extrapolated to the proposed FP16 version.

---

# 18. Engineering roadmap

| Milestone | Deliverable |
|---|---|
| 01 | Data contracts, intents, DSL and acceptance criteria |
| 02 | Tensor core and Rust execution engine |
| 03 | Import weights and run FP16 speech as originally proposed. The current baseline is FP32. |
| 04 | Tokenizer and text encoder |
| 05 | Train intent understanding and parameter extraction |
| 06 | Shared speech and text semantic space |
| 07 | Multi-step request understanding |
| 08 | Capability search and ranking |
| 09 | DSL compiler and validator |
| 10 | Calculations, permissions and tool execution |
| 11 | Complete Persian, English and Dutch support |
| 12 | CPU and GPU optimization |
| 13 | Independent evaluation and final packaging |

Every milestone must have an executable, measurable outcome. Limit tests to the milestone criteria to avoid endless revision cycles.

---

# Summary of the architecture decision

The original proposal is **a specialized multimodal model with approximately 150–195 million active parameters, FP16 weights, a Rust core, TinyASR speech encoder, 55-million-parameter text encoder, shared 512-dimensional semantic space and deterministic DSL compiler**.

The model is designed to support the following capabilities.

- Listen and read
- Identify languages
- Understand intent
- Extract information
- Understand conditions, negation and restrictions
- Determine relationships between operations
- Detect ambiguity and request clarification
- Search for and select capabilities
- Produce valid DSL
- Perform exact calculations
- Check permissions
- Execute tools and verify results
- Add new languages and capabilities

The main advantage of the architecture is **separating semantic learning from computation and execution**. Deterministic components handle arithmetic, JSON rules, access control and tool execution, leaving neural capacity available for language and intent understanding.
