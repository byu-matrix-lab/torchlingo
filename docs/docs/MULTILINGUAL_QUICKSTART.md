# Multilingual Training

One model can translate from a source language into several target languages. The trick is a **tag**:
a token at the start of each source sentence that says which language to write.

```
<2es> hello world   →   hola mundo
<2fr> hello world   →   bonjour monde
```

The model learns what each tag means the way it learns what any word means, from the training pairs.
The idea is from Johnson et al. (2017), *Google's Multilingual Neural Machine Translation System*.

TorchLingo has two sets of helpers:

| you want | use |
| --- | --- |
| one source language into several targets | `torchlingo.preprocessing.multilingual_helpers`, this page |
| one language pair, both directions | [`preprocess_multilingual`](reference/preprocessing/multilingual.md) |

## Combine the corpora

Each corpus is a file with `src` and `tgt` columns. The same source language is in all of them.

```python
from pathlib import Path

from torchlingo.preprocessing.multilingual_helpers import create_multilingual_dataset

data_sources = {
    "es": Path("data/en_es_train.tsv"),
    "fr": Path("data/en_fr_train.tsv"),
    "de": Path("data/en_de_train.tsv"),
}
train = create_multilingual_dataset(data_sources)
train.to_csv("data/multi_train.tsv", sep="\t", index=False)
```

It tags each source sentence, joins the corpora and shuffles the result. **Read what it prints:** a
file that is missing, or lacks a column, is skipped with a warning rather than an error.

To do the same for training, validation and test files at once, give `save_multilingual_splits` a
dictionary of files per language. It writes `multi_train.tsv`, `multi_val.tsv` and `multi_test.tsv`:

```python
from torchlingo.preprocessing.multilingual_helpers import save_multilingual_splits

splits = {
    code: {split: Path(f"data/en_{code}_{split}.tsv") for split in ("train", "val", "test")}
    for code in ("es", "fr", "de")
}
save_multilingual_splits(splits, output_dir=Path("data"))
```

## Make each tag one token

A tag the vocabulary does not know becomes `<unk>`, the same for every language, and the model then
has no way to tell which one you want.

**With words**, `SimpleVocab` splits on spaces, so a tag is already one token. This adds any tag that
is missing:

```python
from torchlingo.data_processing import SimpleVocab
from torchlingo.preprocessing.multilingual_helpers import ensure_language_tags_in_vocab

src_vocab = SimpleVocab()
src_vocab.build_vocab(train["src"].tolist())
ensure_language_tags_in_vocab(src_vocab, ["es", "fr", "de"])

tgt_vocab = SimpleVocab()
tgt_vocab.build_vocab(train["tgt"].tolist())
```

**With subwords**, name the tags when you train the SentencePiece model, or it will split them into
pieces. They cannot be added afterward:

```python
from torchlingo.preprocessing import train_sentencepiece

train_sentencepiece(
    [Path("data/multi_train.tsv")],
    "data/sp_multi",
    vocab_size=8000,
    user_defined_symbols=["<2es>", "<2fr>", "<2de>"],
)
```

## Train and translate

Training is the same as for one language pair: see the
[Quick Start](getting-started/quickstart.md). To translate, start the sentence with the tag of the
language you want:

```python
from torchlingo.inference import translate_batch

translate_batch(model, ["<2es> hello world", "<2fr> hello world"], src_vocab, tgt_vocab)
```

[`examples/multilingual_training_example.py`](https://github.com/byu-matrix-lab/torchlingo/blob/main/examples/multilingual_training_example.py)
does all of this on a tiny made-up corpus.

## Tags for other languages

`DEFAULT_LANGUAGE_TAGS` lists 16 languages, and a code that is not in it raises a `ValueError`. To add
a language, pass `language_tags`, and pass the same ones to every function:

```python
from torchlingo.preprocessing.multilingual_helpers import DEFAULT_LANGUAGE_TAGS

tags = {**DEFAULT_LANGUAGE_TAGS, "ceb": "<2ceb>"}
train = create_multilingual_dataset(data_sources, language_tags=tags)
ensure_language_tags_in_vocab(src_vocab, list(data_sources), language_tags=tags)
```

## If it writes the wrong language

- Check that the input has its tag, spelled as in training.
- Check that the tag is one token. This should list `<2es>` whole, not in pieces or as `<unk>`:
  `src_vocab.indices_to_tokens(src_vocab.encode("<2es> hello"))`.
- Count the pairs for each language. A model trained mostly on one language tends toward it.
- Score each language separately. One score over all of them can hide a language that fails.

## API

::: torchlingo.preprocessing.multilingual_helpers
    options:
      show_source: false
