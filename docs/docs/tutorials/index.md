# Tutorials

Each tutorial is a Jupyter notebook about one part of a neural machine translation system: how it works, how to measure it, and how it goes wrong.

## 🚀 Run in Google Colab (Recommended)

The easiest way to run these tutorials is in **Google Colab**—no installation required!

| Tutorial | Description | Open in Colab |
|----------|-------------|---------------|
| **1. Data and Vocabulary** | Load data, build vocabularies | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/01-data-and-vocab.ipynb) |
| **2. Evaluating Translations** | Watch the default metric pick the worse system | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/02-evaluating-translations.ipynb) |
| **3. What a Checkpoint Holds** | Rebuild a saved model, and the two ways it goes wrong | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/03-train-tiny-model.ipynb) |
| **4. Attention and Alignment** | Measure what attention learns | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/04-attention-and-alignment.ipynb) |
| **5. Attention on a Real Transformer** | Read a pretrained model's alignment on unseen text | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/05-transformer-attention.ipynb) |
| **6. Diagnosing Failures** | Break a model on purpose; watch each check fire | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/06-diagnosing-failures.ipynb) |
| **7. Translating Unseen Sentences** | A real model on text it never saw | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/07-real-translations.ipynb) |
| **8. Inference and Beam Search** | Write out greedy and beam search; see what each setting changes | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/08-inference-and-beamsearch.ipynb) |
| **9. How Much Fine-Tuning Is Enough?** | Fine-tune NLLB at three budgets; measure what it forgets | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/09-fine-tuning-nllb.ipynb) |
| **10. Does Word Position Help? IBM Model 2** | Align words by position; watch it fail where French reorders | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/byu-matrix-lab/torchlingo/blob/main/docs/docs/tutorials/10-ibm-model-2.ipynb) |

!!! tip "Only Tutorial 9 needs a GPU"
    It stops and tells you how to choose one if you have none. The others run on Colab's ordinary
    CPU runtime, which does not use up your GPU allowance.

## Learning Path

The order below works well, though each tutorial also stands mostly on its own:

<div class="grid cards" markdown>

-   :material-numeric-1-circle:{ .lg .middle } **Data and Vocabulary**

    ---

    Learn how to load parallel data, build vocabularies, and prepare your data for training.

    [:octicons-arrow-right-24: Start Tutorial](01-data-and-vocab.ipynb)

-   :material-numeric-2-circle:{ .lg .middle } **Evaluating Translations**

    ---

    Score two systems three ways, and watch the default metric pick the one that changed the meaning.

    [:octicons-arrow-right-24: Start Tutorial](02-evaluating-translations.ipynb)

-   :material-numeric-3-circle:{ .lg .middle } **What a Checkpoint Holds**

    ---

    A model saved without its vocabulary is numbers nobody can read. Rebuild one right, then watch it fail loudly, and then silently.

    [:octicons-arrow-right-24: Start Tutorial](03-train-tiny-model.ipynb)

-   :material-numeric-4-circle:{ .lg .middle } **Attention and Alignment**

    ---

    Train the same model with and without attention, then check whether it learned the *correct* alignment.

    [:octicons-arrow-right-24: Start Tutorial](04-attention-and-alignment.ipynb)

-   :material-numeric-5-circle:{ .lg .middle } **Attention on a Real Transformer**

    ---

    Read where a pretrained Transformer looked while it translated a sentence it never saw.

    [:octicons-arrow-right-24: Start Tutorial](05-transformer-attention.ipynb)

-   :material-numeric-6-circle:{ .lg .middle } **Diagnosing Failures**

    ---

    Break a model five different ways and watch a specific check catch each one.

    [:octicons-arrow-right-24: Start Tutorial](06-diagnosing-failures.ipynb)

-   :material-numeric-7-circle:{ .lg .middle } **Translating Unseen Sentences**

    ---

    Take a model trained on real data and read what it produces on sentences it never saw.

    [:octicons-arrow-right-24: Start Tutorial](07-real-translations.ipynb)

-   :material-numeric-8-circle:{ .lg .middle } **Inference and Beam Search**

    ---

    Generate translations using greedy and beam search decoding strategies.

    [:octicons-arrow-right-24: Start Tutorial](08-inference-and-beamsearch.ipynb)

-   :material-numeric-9-circle:{ .lg .middle } **How Much Fine-Tuning Is Enough?**

    ---

    Fine-tune a pretrained model on your own pairs at three budgets, and measure what it forgets.

    [:octicons-arrow-right-24: Start Tutorial](09-fine-tuning-nllb.ipynb)

-   :material-numeric-10-circle:{ .lg .middle } **Does Word Position Help? IBM Model 2**

    ---

    Add word position to IBM Model 1, and watch it settle one alignment and get another confidently wrong.

    [:octicons-arrow-right-24: Start Tutorial](10-ibm-model-2.ipynb)

</div>

## Prerequisites

**For Google Colab (Recommended):**

- [x] A Google account
- [x] Basic Python knowledge

**For Local Setup:**

- [x] [TorchLingo installed](../getting-started/installation.md)
- [x] Basic Python knowledge
- [x] Jupyter Notebook installed (`pip install notebook`)

## Running the Tutorials

### Option 1: Google Colab (Recommended)

1. Click any "Open in Colab" badge above
2. Run the cells in order. The first one installs TorchLingo, and the second checks the setup and
   downloads any data the tutorial needs

### Option 2: Run Locally

```bash
# From a clone of the repository
cd docs/docs/tutorials

# Start Jupyter
jupyter notebook
```

### Option 3: Read Online

You can read the tutorials directly in the documentation—the code cells and outputs are rendered for you.

## Tutorial Overview

### Tutorial 1: Data and Vocabulary

**Time**: ~10 minutes

You'll learn:

- Loading two sentence-aligned files into one table, and why their line counts must match
- What a vocabulary is, what its special tokens are for, and why a rare word becomes `<unk>`
- Reading a padded batch

**Key names covered**: `parallel_txt_to_dataframe`, `SimpleVocab`, `NMTDataset`

### Tutorial 2: Evaluating Translations

**Time**: ~25 minutes

Given two systems, which one ships? Fixed strings, so each example changes one thing.

You'll learn:

- Why BLEU, chrF and TER can rank the same two systems three different ways
- Why a corpus score and an average of sentence scores differ
- Why a score needs its signature, and how the wrong reference shape returns a plausible
  number and no error

**Key functions covered**: `compute_bleu`, `compute_chrf`, `compute_ter`

### Tutorial 3: What a Checkpoint Holds, and What It Doesn't

**Time**: ~15 minutes

You'll learn:

- What a checkpoint file contains: weights and config, and a vocabulary only if you pass one in
- Rebuilding a saved model so that it is the model you trained
- The loud failure (a size mismatch) and the silent one (a reordered vocabulary)

**Key functions covered**: `save_checkpoint`, `load_checkpoint`

### Tutorial 4: Attention and Alignment

**Time**: ~25 minutes

You'll learn:

- Why a fixed-size hidden state is a bottleneck — seen in the code, as a discarded variable
- Running the with-versus-without ablation on one flag
- Measuring whether attention learned the *correct* alignment, not just a lower loss
- Reading an alignment heatmap
- Why Transformer self-attention is the same operation

**Key classes covered**: `SimpleSeq2SeqLSTM(attention=True)`, `plot_attention`, `format_attention`

### Tutorial 5: Attention on a Real Transformer

**Time**: ~20 minutes

In CS 479, open the two course notebooks this became instead:
[Lecture 8b](../course/lecture-08b-cross-attention.ipynb) and
[Lecture 8c](../course/lecture-08c-attention-heads.ipynb), which ask you to write the steps.

Tutorial 4's inspection, on a pretrained Transformer reading a held-out sentence.

You'll learn:

- Reading cross-attention as an alignment map on real text, with subword pieces
- Following a map in which the translation reorders the words, and why a row can look at no word
- Reading self-attention head by head, and what averaging the heads hides

**Key functions covered**: `attention_for_sequence`, `format_attention`, `greedy_decode`

### Tutorial 6: Diagnosing Failures

**Time**: ~40 minutes

Most tutorials show you something that works. This one breaks things on
purpose, so that a misbehaving model leaves you with a procedure instead of a
hunch.

You'll learn:

- The order to check things in, cheapest first — and why a problem at any
  level makes everything below it meaningless
- Catching a misaligned corpus before it costs you a training run
- Telling "needs more epochs" apart from "these parameters were never going to
  move", using one backward pass
- Spotting memorization from the *sign* of the train/validation gap
- Why a contaminated test set reports a number that is true of neither half

**Key concepts**: `ln(V)` as the "learned nothing" reference, gradient flow,
generalization gap, test contamination, `model.eval()`

**Key functions covered**: `diagnose_alignment`, `shuffle_target_side`, `compute_bleu`

### Tutorial 7: Translating Sentences It Has Never Seen

**Time**: ~30 minutes

Loads a model trained on 64,311 real English–Spanish pairs and points it at
talks it never saw. **The translations are often wrong**: most carry the gist, and many have a
mistake somewhere. Seeing exactly *where* is the point.

You'll learn:

- Why holding out whole *talks* matters, and why holding out random sentences
  flatters the score
- Reading a real model's output honestly instead of a memorized toy corpus
- What undertraining looks like from the outside

**Key concepts**: held-out evaluation, BLEU on real text, undertrained vs.
data-starved

### Tutorial 8: Choosing the Next Word, Greedily or with a Beam

**Time**: ~35 minutes

You'll learn:

- Greedy decoding and beam search, each written out
- What beam size, the length penalty and the maximum length each change
- Why comparing two models means holding decoding fixed
- Scoring with `torchlingo.evaluation`, signature included
- What sampling and noised beam search produce, and why back-translation might want them

**Key concepts**: decoding algorithms, decoding settings, fair comparison

### Tutorial 9: How Much Fine-Tuning Is Enough, and What Does It Cost?

**Time**: ~30 minutes, plus about 15 minutes of training on an A100, L4 or G4 GPU, and longer on a T4

Read after A14. You'll learn:

- Reading a learning curve, and where more fine-tuning steps stop paying for themselves
- What fine-tuning one direction does to the other direction, and to a third language
- What a learning rate set too high looks like, in the losses and in the translations

**Key functions covered**: `torchlingo_harness.nllb.fine_tune`

### Tutorial 10: Does Word Position Help? IBM Model 2

**Time**: ~25 minutes; it runs on a CPU in seconds

Read after Lecture 18's IBM Model 1 notebook. You'll learn:

- What Model 2 adds to Model 1, a table of positions, and how the same EM learns it
- Why position settles an alignment where two languages keep word order, and misleads where
  they reorder
- How attention uses position without a table of positions, and what that means for choosing
  a word aligner

**Key concepts**: IBM Model 2, EM, absolute position, fast_align, attention

## Tips for Success

!!! tip "Run Every Cell"
    Execute cells in order—many depend on previous outputs.

!!! tip "Experiment!"
    Try changing hyperparameters, model sizes, and data. Breaking things is how you learn.

!!! tip "Check Tensor Shapes"
    When debugging, print tensor shapes liberally:
    ```python
    print(f"src shape: {src.shape}")
    ```

## What's Next?

After completing the tutorials:

- 📖 Dive deeper into [Concepts](../concepts/what-is-nmt.md)
- 🔍 Explore the [API Reference](../reference/index.md)
- 🚀 Try your own dataset

---

Ready to begin?

[Start Tutorial 1 :material-arrow-right:](01-data-and-vocab.ipynb){ .md-button .md-button--primary }
