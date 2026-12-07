# Transformer

Simple transformer-based sequence-to-sequence model with sinusoidal positional encoding.

## Overview

`SimpleTransformer` implements the encoder-decoder Transformer architecture from "Attention Is All You Need" (Vaswani et al., 2017), using the paper's sinusoidal positional encoding.

## Architecture

```
┌─────────────────────────────────────────────────┐
│                    ENCODER                       │
│  ┌───────────────────────────────────────────┐  │
│  │  Token Embedding + Sinusoidal Position    │  │
│  │   src_vocab_size → d_model                │  │
│  └───────────────────────────────────────────┘  │
│                      ↓                           │
│  ┌───────────────────────────────────────────┐  │
│  │         Transformer Encoder × N           │  │
│  │   • Multi-Head Self-Attention             │  │
│  │   • Feed-Forward Network                  │  │
│  │   • LayerNorm + Residual                  │  │
│  └───────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
                       ↓
              Encoder Output (Memory)
                       ↓
┌─────────────────────────────────────────────────┐
│                    DECODER                       │
│  ┌───────────────────────────────────────────┐  │
│  │  Token Embedding + Sinusoidal Position    │  │
│  │   tgt_vocab_size → d_model                │  │
│  └───────────────────────────────────────────┘  │
│                      ↓                           │
│  ┌───────────────────────────────────────────┐  │
│  │         Transformer Decoder × N           │  │
│  │   • Masked Multi-Head Self-Attention      │  │
│  │   • Cross-Attention (to encoder)          │  │
│  │   • Feed-Forward Network                  │  │
│  │   • LayerNorm + Residual                  │  │
│  └───────────────────────────────────────────┘  │
│                      ↓                           │
│  ┌───────────────────────────────────────────┐  │
│  │         Linear Generator                  │  │
│  │   d_model → tgt_vocab_size                │  │
│  └───────────────────────────────────────────┘  │
└─────────────────────────────────────────────────┘
```

## Quick Start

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

# Training
logits = model(src_batch, tgt_batch)  # [batch, tgt_len, vocab]

# Inference
from torchlingo.inference import translate_batch

translate_batch(model, ["Good morning."], src_vocab, tgt_vocab)
```

## API Reference

::: torchlingo.models.transformer_simple.SimpleTransformer
    options:
      show_source: true
      members:
        - __init__
        - forward
        - encode
        - decode

## Constructor Parameters

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `src_vocab_size` | int | *required* | Source vocabulary size |
| `tgt_vocab_size` | int | *required* | Target vocabulary size |
| `d_model` | int | 512 | Model hidden dimension |
| `n_heads` | int | 8 | Number of attention heads |
| `num_encoder_layers` | int | 6 | Encoder transformer blocks |
| `num_decoder_layers` | int | 6 | Decoder transformer blocks |
| `d_ff` | int | 2048 | Feed-forward inner dimension |
| `max_seq_length` | int | 512 | Maximum sequence length |
| `dropout` | float | 0.1 | Dropout rate |
| `pad_idx` | int | 0 | Padding token index |
| `norm_first` | bool | False | Normalize before each sublayer instead of after |
| `embedding_init` | str | `"pytorch"` | How embeddings start: `"pytorch"` or `"scaled"` (see [Embedding Scaling](#embedding-scaling)) |
| `config` | Config | None | Configuration object |

## Examples

### Basic Training

```python
import torch
from torchlingo.models import SimpleTransformer
from torchlingo.config import Config

config = Config(d_model=256, n_heads=8)
model = SimpleTransformer(
    src_vocab_size=10000,
    tgt_vocab_size=10000,
    config=config,
)

# Dummy data
src = torch.randint(0, 10000, (32, 20))  # [batch, src_len]
tgt = torch.randint(0, 10000, (32, 25))  # [batch, tgt_len]

# Forward pass
logits = model(src, tgt[:, :-1])  # [32, 24, 10000]

# Compute loss
criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
loss = criterion(
    logits.reshape(-1, logits.size(-1)),
    tgt[:, 1:].reshape(-1)
)
```

### Inference (Greedy Decoding)

Use the library's decoders rather than writing the loop yourself:

```python
import torch
from torchlingo.inference import greedy_decode

src = torch.tensor([src_vocab.encode("Good morning.", add_special_tokens=True)])
tokens = greedy_decode(model, src, max_len=50)[0]
print(tgt_vocab.decode(tokens, skip_special_tokens=True))
```

If you do write one, pass `decode` a causal mask, which it does not make for itself. Without it each
position sees the ones after it, which never happens in training. Nothing raises, and the
translations get worse:

```python
from torchlingo.models.transformer_simple import create_causal_mask

memory = model.encode(src)
logits = model.decode(tgt, memory, tgt_mask=create_causal_mask(tgt.size(1), tgt.device))
```

With a batch of sentences, also pass both calls the padding mask, `src_key_padding_mask`.

### Custom Masking

```python
# Manual padding mask
src_pad_mask = (src == pad_idx)  # True where padding

# Manual causal mask
tgt_len = tgt.size(1)
causal_mask = torch.triu(
    torch.ones(tgt_len, tgt_len, dtype=torch.bool),
    diagonal=1
)

logits = model(
    src, tgt,
    src_key_padding_mask=src_pad_mask,
    tgt_mask=causal_mask,
)
```

## Key Features

### Sinusoidal Positional Encoding

Fixed sine/cosine waves of geometrically increasing wavelengths are added to the token embeddings:

- No learned parameters; valid for any position
- Encodings for nearby positions are related by simple rotations, which helps the model attend by relative offset
- Matches the original "Attention Is All You Need" recipe

### Automatic Masking

A full forward pass, `model(src, tgt)`, makes its own:

1. **Padding masks**: Prevent attention to PAD tokens
2. **Causal masks**: Prevent decoder from seeing future tokens

`encode` and `decode` do not: called on their own, they use only the masks you pass.

### Embedding Scaling

Embeddings are multiplied by √d_model before the positions are added, as in the original paper:

```python
src_emb = self.src_tok_emb(src) * math.sqrt(self.d_model)
```

How large that makes them depends on how they start. With `embedding_init="scaled"` they start small,
with a standard deviation of 1/√d_model, so the product is about 1, the same size as the positional
encoding. With the default, `"pytorch"`, they start at 1 and the product is √d_model, about 23 at
`d_model=512`, which drowns the positions out early in training. The course notebooks use `"scaled"`.

### Xavier Initialization

Weights are initialized using Xavier uniform for stable training:

```python
for m in self.modules():
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
```

## Model Variants

The parameter counts are for vocabularies of 10,000 on each side.

### Tiny (Demo/Testing)

```python
model = SimpleTransformer(
    src_vocab_size, tgt_vocab_size,
    d_model=64, n_heads=2,
    num_encoder_layers=1, num_decoder_layers=1,
)
# about 2.5M parameters
```

### Base

```python
model = SimpleTransformer(
    src_vocab_size, tgt_vocab_size,
    d_model=512, n_heads=8,
    num_encoder_layers=6, num_decoder_layers=6,
)
# about 59M parameters
```

### Large

```python
model = SimpleTransformer(
    src_vocab_size, tgt_vocab_size,
    d_model=1024, n_heads=16,
    num_encoder_layers=6, num_decoder_layers=6,
    d_ff=4096,
)
# about 207M parameters
```

## Computational Considerations

| Aspect | Complexity |
| ------ | ---------- |
| Self-attention | O(n² × d) |
| Memory | O(n² + n × d) |
| Parameters | O(L × d²) |

Where n = sequence length, d = d_model, L = num layers.

!!! warning "Long Sequences"
    Attention has O(n²) complexity. For very long sequences (>1000 tokens), consider using flash attention or other efficient attention implementations.
