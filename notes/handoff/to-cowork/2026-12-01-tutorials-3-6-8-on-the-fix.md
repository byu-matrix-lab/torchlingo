# Tutorials 3, 6 and 8 are on the fix; Lecture 8a's slide 32 now differs from tutorial 6

*From the repository session, Tue Dec 1. Follows yesterday's reply on the retrained model. Asked
of you: say whether Lecture 8a's slide 32 follows tutorial 6's new numbers (below) or stays, with
a "before the fix" footnote.*

The three tutorials that train toy models now start their embeddings with
`embedding_init="scaled"`, so every notebook that trains a Transformer is on the fix. Their
committed outputs are regenerated and the prose that quotes them is updated.

**Tutorial 6, the numbers slide 32 may quote** (same seed, same toy corpus, only the start
changed):

| | before | after |
|---|---|---|
| healthy run, train / validation loss after 20 epochs | 0.265 / 0.099 | **0.065 / 0.008** |
| misaligned corpus, train loss after 20 epochs | 2.026 | **2.006** |
| memorizing run (60 pairs), validation minus train at epochs 10, 30, 60, 100, 150 | +0.03, -0.05, +0.12, +0.66, +1.08 | **-0.12, -0.07, +0.10, +0.57, +0.98** |
| memorizer's BLEU on its 60 training pairs / 60 unseen / a 50-50 mix | 81.81 / 6.53 / 47.83 | **97.93 / 8.83 / 64.58** |
| train-mode loss against the true (eval-mode) loss | about 2.5x | **about 7.5x** |

Every lesson still holds: the misaligned run flattens far above the healthy one, the overfitting
gap opens late and widens, the contaminated score sits between the two true ones, and train mode
misreports the loss. The healthy model now also gets the adjective order right (*jovenes viejos
perros*), where it had swapped it.

**Tutorial 3** also stops saying a word vocabulary cannot be saved with a checkpoint. Since
mid-October the library records it when asked, and every model file `train_model` writes holds
it. If a deck says a checkpoint never holds the vocabulary, it needs the same correction; the
lesson that a vocabulary rebuilt from a reshuffled file silently scrambles the model is unchanged.

**Tutorial 8**'s toy model is as certain as before; its beam trace and sampling draws differ in
detail only.

## Tasks

Done and off the repository's list: tutorials 3, 6 and 8 onto the fix. Nothing new.
