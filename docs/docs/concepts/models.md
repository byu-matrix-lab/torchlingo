# Model Architectures

TorchLingo provides two sequence-to-sequence architectures: a classic **LSTM** model and a modern **Transformer**. This page explains how each works and when to use them.

## Which models are these, exactly?

Worth knowing before anything else, because it means the paper you were assigned describes the code you are running.

**`SimpleTransformer` is the Transformer of Vaswani et al. (2017)** — ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762). Not a cut-down teaching model: the same encoder–decoder shape, multi-head scaled dot-product attention, sinusoidal positional encoding, and embeddings scaled by √`d_model`. **"Simple" describes the implementation, not the architecture** — the code is written to be read, and the model it builds is the standard one. (One default differs from the paper for now: [how the embeddings start](#how-the-embeddings-start-use-embedding_initscaled). Pass `embedding_init="scaled"` to match it.) Every Marian, OpenNMT or Fairseq tutorial you find online is describing the same family.

`SimpleSeq2SeqLSTM` is the earlier encoder–decoder family that the Transformer replaced — Sutskever et al. (2014), with optional Bahdanau-style attention on top.

### The two configurations you will meet

The library's default size is **Transformer-base**, the paper's own, and it is what CS 479 trains:

| | `d_model` | heads | layers | `d_ff` | parameters, at 8,000 pieces |
|---|---|---|---|---|---|
| **Library default** = Vaswani base = **CS 479's Assignments 8 and 9** | 512 | 8 | 6 + 6 | 2048 | 56,436,544 |
| **A smaller model**, for comparison | 256 | 8 | 3 + 3 | 1024 | 11,682,624 |

The smaller one is half-scale in width and depth, which puts it at about a fifth of the parameters. A larger vocabulary adds to both, because each word has its own embedding.

**Both are the same architecture.** Nothing in the model code changes between them.

### Bigger is not simply better, and the numbers say so

This is the part worth carrying away, and it is measured rather than asserted — see [the benchmark report](https://github.com/byu-matrix-lab/torchlingo/blob/main/notes/reports/a8-benchmark.md) for the full sweep, which trained both configurations on seven corpus sizes under one fixed step budget.

| training pairs | 11.7M model | 56.4M model | difference |
|---|---|---|---|
| 25,000 | 15.47 | 14.82 | **−0.65** |
| 50,000 | 21.82 | 21.21 | **−0.61** |
| 100,000 | 28.81 | 29.77 | **+0.96** |
| 800,000 | 33.02 | 40.35 | **+7.33** |

BLEU, greedy decoding, English to German, with `embedding_init="scaled"`. At 800,000 pairs both models used up the step budget, so those two scores are floors.

**Below about 50,000 pairs the larger model is not better.** It has more capacity than the data can teach, and both models converged, so neither was short of training. From 100,000 pairs upward the larger model pulls away and keeps pulling away.

So the honest answer to "which model should I use?" is *it depends on how much data you have*, and the two questions cannot be separated. The same 48× increase in corpus size is worth about **+3 BLEU** to a 1.8M-parameter model, **+18** at 11.7M, and **+25** at 56.4M.

## The Encoder-Decoder Framework

Both models follow the same high-level pattern:

```mermaid
flowchart LR
    subgraph Encoder
        A[Source Tokens] --> B[Embeddings]
        B --> C[Encoder Layers]
        C --> D[Context]
    end
    
    subgraph Decoder
        D --> E[Decoder Layers]
        F[Target Tokens] --> G[Embeddings]
        G --> E
        E --> H[Output Logits]
    end
```

The difference is in **how** the encoder and decoder process sequences.

## LSTM: The Classic Approach

### How LSTMs Work

**Long Short-Term Memory** networks process sequences one step at a time, maintaining a "hidden state" that accumulates information:

```
Step 1: Read "I"       → Update hidden state
Step 2: Read "love"    → Update hidden state  
Step 3: Read "cats"    → Update hidden state (now contains "I love cats")
```

```mermaid
flowchart LR
    A[I] --> B[LSTM Cell]
    B --> C[hidden 1]
    C --> D[love]
    D --> E[LSTM Cell]
    E --> F[hidden 2]
    F --> G[cats]
    G --> H[LSTM Cell]
    H --> I[hidden 3]
```

### TorchLingo's SimpleSeq2SeqLSTM

```python
from torchlingo.models import SimpleSeq2SeqLSTM

model = SimpleSeq2SeqLSTM(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    emb_dim=256,      # Embedding dimension
    hidden_dim=512,   # LSTM hidden size
    num_layers=2,     # Stacked LSTM layers
    dropout=0.1,
)
```

### LSTM Architecture Diagram

```
┌─────────────────────────────────────────┐
│                ENCODER                  │
│  ┌───────────────────────────────────┐  │
│  │         Embedding Layer           │  │
│  │   src_vocab_size → emb_dim        │  │
│  └───────────────────────────────────┘  │
│                   ↓                     │
│  ┌───────────────────────────────────┐  │
│  │         LSTM Layers × N           │  │
│  │   emb_dim → hidden_dim            │  │
│  └───────────────────────────────────┘  │
│                   ↓                     │
│         (hidden_state, cell_state)      │
└─────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────┐
│                DECODER                  │
│  ┌───────────────────────────────────┐  │
│  │         Embedding Layer           │  │
│  └───────────────────────────────────┘  │
│                   ↓                     │
│  ┌───────────────────────────────────┐  │
│  │         LSTM Layers × N           │  │
│  │  (initialized with encoder state) │  │
│  └───────────────────────────────────┘  │
│                   ↓                     │
│  ┌───────────────────────────────────┐  │
│  │         Linear Output             │  │
│  │   hidden_dim → tgt_vocab_size     │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

### Pros and Cons

| Pros | Cons |
| ---- | ---- |
| ✅ Simple to understand | ❌ Sequential (slow to train) |
| ✅ Few hyperparameters | ❌ Hard to capture long-range dependencies |
| ✅ Works on small datasets | ❌ Information bottleneck in hidden state |

## Transformer: The Modern Standard

### The Attention Revolution

Transformers process the **entire sequence at once** using attention:

```
Query: "What word should I focus on?"
Keys:  [I, love, cats] 
Values: [embed(I), embed(love), embed(cats)]

Attention weights: [0.1, 0.3, 0.6]  ← Focus mostly on "cats"
Output: weighted combination of values
```

### Self-Attention Explained

Self-attention lets each position look at all other positions:

```python
# Simplified attention computation
Q = input @ W_q  # Query projection
K = input @ W_k  # Key projection  
V = input @ W_v  # Value projection

attention_weights = softmax(Q @ K.T / sqrt(d_k))
output = attention_weights @ V
```

For "I love cats", the word "love" can directly attend to both "I" and "cats".

### Multi-Head Attention

Instead of one attention pattern, use multiple "heads" that learn different relationships:

```
Head 1: Subject-verb relationships
Head 2: Adjective-noun relationships
Head 3: Syntactic patterns
...
```

### TorchLingo's SimpleTransformer

```python
from torchlingo.models import SimpleTransformer

model = SimpleTransformer(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    d_model=512,           # Model dimension
    n_heads=8,             # Attention heads
    num_encoder_layers=6,  # Encoder depth
    num_decoder_layers=6,  # Decoder depth
    d_ff=2048,             # Feed-forward dimension
    dropout=0.1,
)
```

#### Post-norm by default, pre-norm on request

Where a layer puts its normalization is a real architectural choice, and TorchLingo exposes it:

```
x = LayerNorm(x + Sublayer(x))        # post-norm — the default, and the 2017 paper
x = x + Sublayer(LayerNorm(x))        # pre-norm  — norm_first=True
```

```python
paper = SimpleTransformer(src_vocab_size=10000, tgt_vocab_size=10000)
modern = SimpleTransformer(src_vocab_size=10000, tgt_vocab_size=10000, norm_first=True)
```

Both have **exactly the same parameters** — the same tensors in the same shapes, applied in a
different order. Only the arithmetic changes.

**The default is post-norm**, matching *Attention Is All You Need*, because that is the paper
this course teaches from. If you diagram a TorchLingo encoder block or trace its residual
stream, follow the paper.

**Pre-norm is what nearly everything published since 2017 uses.** It keeps a clean residual path
from input to output, which makes gradients better behaved in deep stacks; in practice it trains
more stably and usually needs no learning-rate warmup. If you are comparing TorchLingo against a
modern reference implementation and the training curves disagree, this is one of the first
differences to check — and now you can just switch it rather than read about it.

At the six-layer depth this course uses, post-norm trains well with the warmup that TorchLingo's
schedule already has. The stability difference that motivated pre-norm matters most in deeper
stacks, at twelve layers and more.

Either way it is selectable through the config too, so a sweep need not touch the call site:

```python
from torchlingo.config import Config

model = SimpleTransformer(
    src_vocab_size=10000, tgt_vocab_size=10000, config=Config(norm_first=True)
)
```

#### How the embeddings start: use `embedding_init="scaled"`

Before the first layer, the model multiplies each token embedding by √d_model and adds the
positional encoding, whose values lie between −1 and 1. So the size each embedding starts at
decides how loudly word order is heard at the beginning of training:

| `embedding_init` | embeddings start at | after × √d_model, at d_model 256 | the position signal |
|---|---|---|---|
| `"pytorch"` (the default, for now) | N(0, 1), PyTorch's default | spread 16 | drowned out |
| `"scaled"` | N(0, 1/d_model), as in *Attention Is All You Need* | spread 1 | as loud as the words |

With `"pytorch"`, the model has to shrink its own embeddings before it can use word order,
and that costs training time it never gets back. On 100,000 English–German pairs, with
the 11.7M model above, `"scaled"` nearly doubled test BLEU in the same number of steps
([the measurement](https://github.com/byu-matrix-lab/torchlingo/blob/main/notes/reports/embedding-init.md)).

```python
model = SimpleTransformer(
    src_vocab_size=10000, tgt_vocab_size=10000, config=Config(embedding_init="scaled")
)
```

It only matters for a model trained from scratch: loading a checkpoint replaces the starting
weights. **If you compare runs, give them all the same setting**, or the difference between
the settings will be credited to whatever you were testing. The default stays `"pytorch"`
until this term's Final Projects are in, then becomes `"scaled"`.

### Transformer Architecture Diagram

```
┌───────────────────────────────────────────────┐
│                   ENCODER                     │
│  ┌─────────────────────────────────────────┐  │
│  │   Token Embedding + Positional Encoding │  │
│  └─────────────────────────────────────────┘  │
│                      ↓                        │
│  ┌─────────────────────────────────────────┐  │
│  │         Encoder Layer × N               │  │
│  │  ┌───────────────────────────────────┐  │  │
│  │  │     Multi-Head Self-Attention     │  │  │
│  │  └───────────────────────────────────┘  │  │
│  │  ┌───────────────────────────────────┐  │  │
│  │  │        Feed-Forward Network       │  │  │
│  │  └───────────────────────────────────┘  │  │
│  └─────────────────────────────────────────┘  │
└───────────────────────────────────────────────┘
                       ↓
              Encoder Output (Memory)
                       ↓
┌───────────────────────────────────────────────┐
│                   DECODER                     │
│  ┌─────────────────────────────────────────┐  │
│  │   Token Embedding + Positional Encoding │  │
│  └─────────────────────────────────────────┘  │
│                      ↓                        │
│  ┌─────────────────────────────────────────┐  │
│  │         Decoder Layer × N               │  │
│  │  ┌───────────────────────────────────┐  │  │
│  │  │  Masked Multi-Head Self-Attention │  │  │
│  │  └───────────────────────────────────┘  │  │
│  │  ┌───────────────────────────────────┐  │  │
│  │  │   Cross-Attention (to encoder)    │  │  │
│  │  └───────────────────────────────────┘  │  │
│  │  ┌───────────────────────────────────┐  │  │
│  │  │        Feed-Forward Network       │  │  │
│  │  └───────────────────────────────────┘  │  │
│  └─────────────────────────────────────────┘  │
│                      ↓                        │
│  ┌─────────────────────────────────────────┐  │
│  │        Linear → tgt_vocab_size          │  │
│  └─────────────────────────────────────────┘  │
└───────────────────────────────────────────────┘
```

### Positional Encoding

Since attention processes all positions simultaneously, the model has no sense of order. **Positional encodings** add position information:

TorchLingo uses the **sinusoidal positional encoding** from the original Transformer paper, added to the token embeddings:

```python
from torchlingo.models.positional import SinusoidalPositionalEncoding

pos_enc = SinusoidalPositionalEncoding(d_model=512, max_seq_len=2048)
```

Sinusoidal encoding advantages:

- No learned parameters — produces valid values for any position
- For a fixed offset, encodings are related by a simple rotation, so the model can learn to attend by relative position
- It is what the original Transformer used, so this implementation matches the paper here too

### Masking

Two types of masks in Transformers:

**Padding Mask**: Ignore PAD tokens

```
Sequence: [Hello, World, PAD, PAD]
Mask:     [False, False, True, True]  ← Don't attend to PAD
```

**Causal Mask**: Decoder can't see future tokens

```
Position 0: Can see [0]
Position 1: Can see [0, 1]
Position 2: Can see [0, 1, 2]
Position 3: Can see [0, 1, 2, 3]
```

### Pros and Cons

| Pros | Cons |
| ---- | ---- |
| ✅ Parallel training (fast) | ❌ More hyperparameters |
| ✅ Captures long-range dependencies | ❌ Quadratic memory in sequence length |
| ✅ State-of-the-art quality | ❌ Needs more data |

## Choosing a Model

### Decision Guide

```mermaid
flowchart TD
    A[Start] --> B{How much data?}
    B -->|< 10K sentences| C[LSTM]
    B -->|> 10K sentences| D{GPU available?}
    D -->|No| C
    D -->|Yes| E{Priority?}
    E -->|Training speed| F[Transformer]
    E -->|Simplicity| C
    E -->|Best quality| F
```

### Quick Comparison

| Aspect | LSTM | Transformer |
| ------ | ---- | ----------- |
| **Parameters** | ~5-20M | ~20-100M |
| **Training speed** | Slow | Fast (parallel) |
| **Inference speed** | Fast | Medium |
| **Memory usage** | O(n) | O(n²) |
| **Long sequences** | Struggles | Handles well |
| **Useful from about** | a few thousand pairs (a rule of thumb) | 50,000 pairs (measured, below) |

The Transformer figure comes from the table above: the 56.4M model scores 14.8 BLEU on 25,000
pairs, 21.2 on 50,000 and 29.8 on 100,000. Below 50,000 pairs, extra model capacity does not help
at all.

### Configuration Examples

The third is the library default, and what Assignments 8 and 9 train. Add
`embedding_init="scaled"` to any of them before you train.

#### Tiny Model (Demo/Testing)

```python
config = Config(
    # Transformer
    d_model=128,
    n_heads=4,
    num_encoder_layers=2,
    num_decoder_layers=2,
    d_ff=512,
)
# about 1M parameters with a vocabulary of a few hundred words; about 4M with 8,000
```

A model this small is for checking that your pipeline runs, not for translating. Measured at
`d_model=64`: **48× more data moves BLEU by about three points**, because the capacity, not the
corpus, is the limit.

#### Smaller Model

```python
config = Config(
    d_model=256,
    n_heads=8,
    num_encoder_layers=3,
    num_decoder_layers=3,
    d_ff=1024,
)
# 11,682,624 parameters; about 40 minutes on an A100 for 100,000 pairs
```

As good as the next one on 50,000 pairs or fewer, at a fifth of the size.

#### Transformer-base (the library default, and CS 479's model)

```python
config = Config(
    d_model=512,
    n_heads=8,
    num_encoder_layers=6,
    num_decoder_layers=6,
    d_ff=2048,
)
# 56,436,544 parameters; about 2 hours on an A100 for 800,000 pairs
```

Worth it once you have **100,000 pairs or more**; on 50,000 or fewer it buys nothing. It fits a
Colab T4 at Assignment 8's settings: a peak of 9.75 GiB of the T4's 14.6. Pass `use_amp=True` to
`train_model` there: it trains about three times faster, in less memory
([the measurement](https://github.com/byu-matrix-lab/torchlingo/blob/main/notes/reports/colab-t4.md)).

## Model Methods

### Common Interface

Both models share the training call:

```python
logits = model(src_batch, tgt_batch)
```

To translate, call `translate_batch`, which takes either model:

```python
from torchlingo.inference import translate_batch

translations = translate_batch(model, ["hello world"], src_vocab, tgt_vocab)
```

Underneath, the two decode differently. `SimpleTransformer` has `encode` and `decode`. **`decode`
does not hide later words by itself**, as `model(src, tgt)` does, so pass it a causal mask:

```python
from torchlingo.models.transformer_simple import create_causal_mask

memory = model.encode(src_batch)
mask = create_causal_mask(tgt_batch.size(1), tgt_batch.device)
output = model.decode(tgt_batch, memory, tgt_mask=mask)
```

`SimpleSeq2SeqLSTM` has `encode_source` and `decode_prefix` instead.

### Saving and Loading

Let `train_model` save the model and `load_model` rebuild it. The file holds the model's settings
and its vocabularies beside the weights, and weights alone are not enough to translate with:

```python
from pathlib import Path

from torchlingo.checkpoint import load_model
from torchlingo.training import train_model

train_model(model, train_loader, val_loader, save_dir=Path("my-model"))
model, src_vocab, tgt_vocab = load_model("my-model/model_best.pt")
```

## Under the Hood

### Embedding Scaling

TorchLingo multiplies embeddings by √d_model, as the paper does. The factor is meant for embeddings
that start small, which is what `embedding_init="scaled"` gives; with the default start they come
out far larger than the position signal
([why that matters](#how-the-embeddings-start-use-embedding_initscaled)):

```python
# In SimpleTransformer
src_emb = self.src_tok_emb(src) * math.sqrt(self.d_model)
```

### Weight Initialization

Xavier/Glorot initialization for stable training:

```python
for m in self.modules():
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
```

## Next Steps

Now that you understand the models, learn how to train them:

[Training Loop :material-arrow-right:](training.md){ .md-button .md-button--primary }
