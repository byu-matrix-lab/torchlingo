# Training Guide: Cebuano → Mandarin Chinese

Two scripts: [`train_ceb_cmn_simple.py`](train_ceb_cmn_simple.py) trains a model, and
[`inference_ceb_cmn.py`](inference_ceb_cmn.py) translates with it.

## What you need

- **The corpus**, which is not in this repository: `data/ceb__cmn.csv`, about 656,000 sentence pairs,
  with columns `src_lang`, `tgt_lang`, `src_text` and `tgt_text`.
- **A GPU.** The settings were chosen to fit an 8 GB one. On a CPU, use a small sample (below).
- **TorchLingo**, installed from the repository root: `pip install -e .`

## Train

From the repository root:

```bash
python examples/train_ceb_cmn_simple.py
```

It says whether it found a GPU and asks whether to go on. Then it:

1. drops pairs with a missing side, shuffles, and splits 80/10/10 into `data/train.tsv`,
   `data/val.tsv` and `data/test.tsv`, **replacing any files of those names**;
2. trains one SentencePiece model of 16,000 pieces, shared by both languages, at
   `data/sp_model.model`;
3. trains a Transformer (`d_model=256`, four layers on each side) for up to 20 epochs. It stops early
   once the validation loss has gone eight checks without improving;
4. saves the best model with its tokenizer, so that one file is all you need to translate.

To change the size of the model, the batch or the vocabulary, edit the `Config` at the top of the
script. It takes no command-line options.

**Try it on a small sample first**, to see every step work. After the line that shuffles `df`, add:

```python
df = df.head(10_000)
```

Take it out again for the real run, and move the sample's checkpoints somewhere else first: the script
resumes from whatever it finds in its checkpoint folder.

## Watch it

```bash
tensorboard --logdir runs
```

shows the training and validation losses. In `checkpoints/ceb_cmn_very_newest/`:

| file | holds |
| --- | --- |
| `model_best.pt` | the model with the lowest validation loss |
| `model_last.pt` | the most recent one |
| `resumable/` | what a stopped run needs to carry on: run the script again |

## Translate

The best checkpoint carries its own tokenizer and settings, so `load_model` needs only the path:

```python
from torchlingo.checkpoint import load_model
from torchlingo.inference import translate_batch

loaded = load_model("checkpoints/ceb_cmn_very_newest/model_best.pt")
print(translate_batch(loaded.model, ["Maayong buntag", "Kumusta ka"],
                      loaded.src_vocab, loaded.tgt_vocab))
```

`python examples/inference_ceb_cmn.py --help` lists what the inference script can do.

## If something goes wrong

- **Out of memory:** lower `batch_size`, and raise `ACCUMULATION_STEPS` to keep their product the same.
- **Out of memory, or very slow, on a CPU:** use the small sample above.
- **The loss does not fall:** see
  [When It Fails](https://byu-matrix-lab.github.io/torchlingo/concepts/when-it-fails/), which starts
  with the data.

To train one model into several languages, see
[Multilingual Training](https://byu-matrix-lab.github.io/torchlingo/MULTILINGUAL_QUICKSTART/).
