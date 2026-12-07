# Models

Neural network architectures for sequence-to-sequence translation.

## Overview

TorchLingo provides two model architectures:

| Model | Architecture | Use Case |
| ----- | ------------ | -------- |
| [`SimpleTransformer`](transformer.md) | Transformer with sinusoidal positional encoding | Modern, best quality |
| [`SimpleSeq2SeqLSTM`](lstm.md) | LSTM encoder-decoder | Classic, simpler |

## Quick Comparison

```mermaid
flowchart LR
    subgraph LSTM
        A1[Sequential] --> B1[Hidden State]
        B1 --> C1[One at a time]
    end
    
    subgraph Transformer
        A2[Parallel] --> B2[Attention]
        B2 --> C2[All at once]
    end
```

| Feature | Transformer | LSTM |
| ------- | ----------- | ---- |
| Training speed | Fast (parallel) | Slow (sequential) |
| Long sequences | Handles well | Struggles |
| Memory | O(n²) | O(n) |
| Parameters | More | Fewer |
| Quality | Better | Good |

## Submodules

<div class="grid cards" markdown>

-   :material-lightning-bolt:{ .lg .middle } **Transformer**

    ---

    Modern encoder-decoder with multi-head attention and sinusoidal positional encoding.

    [:octicons-arrow-right-24: Transformer Reference](transformer.md)

-   :material-memory:{ .lg .middle } **LSTM**

    ---

    Classic sequence-to-sequence with LSTM cells.

    [:octicons-arrow-right-24: LSTM Reference](lstm.md)

-   :material-sine-wave:{ .lg .middle } **Positional Encoding**

    ---

    Sinusoidal positional encoding implementation.

    [:octicons-arrow-right-24: Positional Reference](positional.md)

-   :material-eye:{ .lg .middle } **Attention**

    ---

    The LSTM decoder's two attention scorers.

    [:octicons-arrow-right-24: Attention Reference](attention.md)

</div>

## Quick Start

### Transformer

```python
from torchlingo.models import SimpleTransformer

model = SimpleTransformer(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    d_model=512,
    n_heads=8,
    num_encoder_layers=6,
    num_decoder_layers=6,
)

# Forward pass
logits = model(src_batch, tgt_batch)
```

### LSTM

```python
from torchlingo.models import SimpleSeq2SeqLSTM

model = SimpleSeq2SeqLSTM(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    emb_dim=256,
    hidden_dim=512,
    num_layers=2,
)

# Forward pass
logits = model(src_batch, tgt_batch)
```

## Common Interface

Both models are trained and decoded with the same calls:

```python
from torchlingo.inference import translate_batch

# Training forward pass
logits = model(src, tgt)  # [batch, tgt_len, vocab_size]

# Translate
translate_batch(model, ["Good morning."], src_vocab, tgt_vocab)
```

Underneath, they differ. The Transformer has `encode` and `decode`; the LSTM has `encode_source`,
`decode_prefix` and `decode_step`, because it carries a hidden state from one token to the next. Each
model's page describes its own.

## Model Sizing Guide

The parameter counts are for vocabularies of 10,000 on each side. A larger vocabulary adds to them.

### Tiny (Testing/Demo)

```python
config = Config(
    d_model=64,
    n_heads=2,
    num_encoder_layers=1,
    num_decoder_layers=1,
)
# about 2.5M parameters
```

### Small (Learning)

```python
config = Config(
    d_model=256,
    n_heads=8,
    num_encoder_layers=4,
    num_decoder_layers=4,
)
# about 19M parameters
```

### Medium (Production)

```python
config = Config(
    d_model=512,
    n_heads=8,
    num_encoder_layers=6,
    num_decoder_layers=6,
)
# about 59M parameters
```

## Saving and Loading

`train_model(..., val_loader=val_loader, save_dir="best")` saves the best model as it trains, in one
file with its settings and vocabularies. One call brings it all back:

```python
from torchlingo.checkpoint import load_model

model, src_vocab, tgt_vocab = load_model("best/model_best.pt")
```

If you wrote your own training loop, `save_checkpoint` writes the same kind of file. See
[Model Checkpoints](../checkpoint.md).

## GPU Usage

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Move data to device
src_batch = src_batch.to(device)
tgt_batch = tgt_batch.to(device)
```
