# SentencePiece

SentencePiece tokenization utilities for subword segmentation.

## Overview

[SentencePiece](https://github.com/google/sentencepiece) is a language-independent subword tokenizer that can handle any language without pre-tokenization. This module provides utilities for training SentencePiece models and using them with TorchLingo.

## Why SentencePiece?

| Problem | Solution |
| ------- | -------- |
| Unknown words | Split into known subwords |
| Large vocabulary | Control vocabulary size |
| Language-agnostic | Works for any language |
| Rare words | Shared subword representations |

### Example

```
"unfortunately" → ["▁un", "fortun", "ately"]
"preprocessing" → ["▁pre", "process", "ing"]
```

The `▁` character marks the start of a word.

## Quick Start

### Training a Model

```python
from torchlingo.preprocessing import train_sentencepiece

train_sentencepiece(
    input_files=["data/train.tsv"],
    model_prefix="models/sp",
    vocab_size=8000,
    model_type="bpe",
)
# Creates: models/sp.model, models/sp.vocab
```

It reads the same files as the rest of the library, a TSV for instance, and trains on both the `src`
and the `tgt` columns, so this makes one model shared by the two languages. It does not read plain
`.txt` files; `parallel_txt_to_dataframe` turns a pair of them into a TSV.

### Using a Model

```python
from torchlingo.data_processing import SentencePieceVocab

sp = SentencePieceVocab("models/sp.model")

# Encode to indices
indices = sp.encode("Hello world", add_special_tokens=True)
print(indices)  # e.g. [2, 145, 892, 3]

# See the pieces
print(sp.indices_to_tokens(indices))  # e.g. ['<sos>', '▁Hello', '▁world', '<eos>']

# Decode back
text = sp.decode(indices, skip_special_tokens=True)
print(text)  # "Hello world"
```

## API Reference

::: torchlingo.preprocessing.sentencepiece.train_sentencepiece
    options:
      show_source: true

## Training Options

### Model Types

| Type | Description | Use Case |
| ---- | ----------- | -------- |
| `bpe` | Byte Pair Encoding | General purpose, most common |
| `unigram` | Unigram LM | Better for some Asian languages |
| `char` | Character-level | When subwords aren't needed |
| `word` | Word-level | Pre-tokenized data |

```python
# BPE (default, recommended)
train_sentencepiece(input_files, model_prefix, model_type="bpe")

# Unigram
train_sentencepiece(input_files, model_prefix, model_type="unigram")
```

### Vocabulary Size

```python
# Small vocab (faster, less coverage)
train_sentencepiece(input_files, model_prefix, vocab_size=4000)

# Medium vocab (balanced)
train_sentencepiece(input_files, model_prefix, vocab_size=16000)

# Large vocab (better coverage, more parameters)
train_sentencepiece(input_files, model_prefix, vocab_size=32000)
```

**Rule of thumb**:

- Small datasets: 4K-8K
- Medium datasets: 8K-16K
- Large datasets: 16K-32K

### Character Coverage

```python
# Full coverage (all characters in vocabulary)
train_sentencepiece(input_files, model_prefix, character_coverage=1.0)

# Allow rare characters to be UNK (useful for noisy data)
train_sentencepiece(input_files, model_prefix, character_coverage=0.9995)
```

For CJK languages (Chinese, Japanese, Korean), use `0.9995` since they have many characters.

### Normalization

```python
# NMT-NFKC (default, good for translation)
train_sentencepiece(
    input_files, model_prefix,
    normalization_rule_name="nmt_nfkc"
)

# Other options
train_sentencepiece(input_files, model_prefix, normalization_rule_name="nfkc")
train_sentencepiece(input_files, model_prefix, normalization_rule_name="identity")
```

## Examples

### Complete Training Pipeline

From two text files, one sentence a line, to loaders of subword ids:

```python
from torchlingo.data_processing import create_dataloaders
from torchlingo.preprocessing import (
    parallel_txt_to_dataframe,
    save_data,
    split_exact,
    train_sentencepiece,
)

# Split first, so the tokenizer never sees the validation or test sentences
df = parallel_txt_to_dataframe("data/en.txt", "data/es.txt")
train_df, val_df, test_df = split_exact(df, n_val=2000, n_test=2000, seed=479)
for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
    save_data(part, f"data/{name}.tsv")

# One model for both languages
train_sentencepiece(["data/train.tsv"], "models/shared_sp", vocab_size=16000)

train_loader, val_loader, src_vocab, tgt_vocab = create_dataloaders(
    "data/train.tsv",
    "data/val.tsv",
    use_sentencepiece=True,
    sp_model_path="models/shared_sp.model",
    num_workers=0,
)
```

### Separate Source/Target Models

Name the column each model should learn from:

```python
train_sentencepiece(["data/train.tsv"], "models/sp_en", vocab_size=8000, columns=["src"])
train_sentencepiece(["data/train.tsv"], "models/sp_es", vocab_size=8000, columns=["tgt"])
```

### Using with NMTDataset

```python
from torchlingo.data_processing import NMTDataset, SentencePieceVocab

# Load trained models
src_sp = SentencePieceVocab("models/sp_en.model")
tgt_sp = SentencePieceVocab("models/sp_es.model")

# Use with dataset
dataset = NMTDataset(
    "data/train.tsv",
    src_vocab=src_sp,
    tgt_vocab=tgt_sp,
)
```

## Configuration via Config

`train_sentencepiece` takes these settings from a `Config` when you do not pass them:

```python
from torchlingo.config import Config

config = Config(
    vocab_size=16000,
    sp_model_type="bpe",
    sp_character_coverage=1.0,
    sp_normalization_rule_name="nmt_nfkc",
)
train_sentencepiece(["data/train.tsv"], "models/sp", config=config)
```

To train a translation model on the pieces, pass `use_sentencepiece=True` to `create_dataloaders`, as
above. Setting it on the `Config` does nothing there.

## Best Practices

### 1. Train on Training Data Only

```python
# ✅ Good: Train on training data
train_sentencepiece(["data/train.tsv"], model_prefix)

# ❌ Bad: Including test data
train_sentencepiece(["data/train.tsv", "data/test.tsv"], model_prefix)
```

### 2. Combine Source and Target for Shared Vocab

For similar languages (e.g., Spanish-Portuguese), a shared vocabulary works well. It is what
`train_sentencepiece` makes unless you pass `columns`.

### 3. Use Appropriate Vocab Size

| Dataset Size | Recommended Vocab |
| ------------ | ----------------- |
| < 100K sentences | 4K-8K |
| 100K-1M sentences | 8K-16K |
| > 1M sentences | 16K-32K |

### 4. Inspect the Model

```python
import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.load("models/sp.model")

# Check vocabulary
print(f"Vocab size: {sp.get_piece_size()}")

# See how text is tokenized
text = "The quick brown fox"
pieces = sp.encode_as_pieces(text)
print(f"Pieces: {pieces}")

ids = sp.encode_as_ids(text)
print(f"IDs: {ids}")
```

## Troubleshooting

??? question "Model produces too many UNK tokens"
    Increase `character_coverage`:
    ```python
    train_sentencepiece(..., character_coverage=1.0)
    ```

??? question "Vocabulary is too small/large"
    Adjust `vocab_size`:
    ```python
    train_sentencepiece(..., vocab_size=16000)
    ```
