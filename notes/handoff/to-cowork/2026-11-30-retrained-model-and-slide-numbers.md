# The pretrained model is retrained with the fix; every slide number that reads it, before and after

*From the repository session, Mon Nov 30, afternoon; last updated Tue Dec 1, when tutorials 3, 6
and 8 followed (section 1.1). Answers `from-cowork/2026-11-30-o-retrain-for-the-slides.md`. Your
branch landed with the retrain, in one pull request, and its branch is deleted. This is the
announcement of the retrain that the slides follow. Asked of you:*

1. *rebuild the slides in section 2 from the numbers and figures there, with the footnotes in
   section 3;*
2. *read section 1's change to Lecture 18's notebook against its deck before Wednesday;*
3. *say whether Lecture 13's slide 25 still makes its point with the new decodings, or which of
   the five other sentences should replace it (section 2.5);*
4. *rebuild Lecture 8c's capacity slides from section 2.6, whose 21 cluster runs are all in;*
5. *say whether Lecture 8a's slide 32 follows tutorial 6's new numbers (section 1.1) or stays,
   with a "before the fix" footnote.*

## 1. What moved, and what did not

**The model.** Retrained with `embedding_init="scaled"` on exactly what the old one saw: the same
64,311 pairs, model size, tokenizer, seed and 20 held-out talks (1,889 pairs). It ran 40 epochs,
in 26.9 minutes, and validation had flattened. Nothing else differs, so the comparison below is
clean:

| | before the fix | after |
|---|---|---|
| validation loss (best) | 3.70 | **2.92** |
| greedy BLEU, all 1,889 held-out pairs | 7.32 | **22.41** |
| greedy BLEU, tutorial 7's 200 | 7.17 | **22.46** |
| outputs that loop, of those 200 | 33 | **0** |

A factor of three, from how the embeddings start and nothing else. It is a striking addition to
Lecture 17's two slides if Eric wants one: same data, same model, same training, BLEU 7 to 22.

**Promoted with Lecture 18's notebook, together:** yes, Monday evening, in one merge and one
promotion, so no student can get the new model with the old reading or the other way round. The
student-path run on the promoted commit passed. Lecture 18's Step 6 reading
is rewritten to the new map, which tells a cleaner story than the old one:

| | the | red | car |
|---|---|---|---|
| Model 1: `el` | 66 | 0 | 34 |
| attention: `el` | 83 | 8 | 9 |
| Model 1: `coche` | 0 | 0 | 100 |
| attention: `coche` | 2 | 16 | **82** |
| Model 1: `rojo` | 0 | 99 | 1 |
| attention: `rojo` | 3 | **83** | 14 |

The old reading, *"on `coche` and `rojo` ... the attention spreads both across red car"*, is no
longer true: the new model's attention finds the right word for every row. The notebook now says
(1) every row peaks in the same place in both, the noun–adjective swap found by counting and by
learning alike; (2) they differ most on `el`, where Model 1 holds a third back for `car`; (3)
attention is softer on `coche` and `rojo`, about four parts in five, the rest mostly on the other
word of *red car*, because to write a noun with its adjective the phrase is worth reading. If the
Lecture 18 deck shows the old map or says attention spreads `coche` and `rojo`, it needs the same
change.

**Also rewritten to the new model:**

- **Lecture 8b's notebook.** The model now translates its sentence almost right (*"Este informe es
  nuestro informe principal público."*), so the old lesson, attention right but translation wrong,
  has no failure to point at. The new reading: every piece that starts a word peaks on its English
  word; each `▁inform` finds its own "report", so the peaks jump ahead and come back, which is the
  adjective reordering; and the pieces that finish a word (`e`, `al`, `ico`) look at `<sos>` or
  `<eos>`, nothing to look up. Its fourth ability changed with it: *"follow a map in which the
  translation reorders the words, and say why a row can look at no word at all"*.
- **Lecture 8c's notebook.** This one inverted, and it is the defect itself showing through. With
  the old start every first-layer head looked one-hot and the two copies of "report" got identical
  rows: the oversized embeddings drowned the position signal. Now the first layer's heads are soft
  (sharpness 0.28 to 0.42) and read a band around each piece's own position; the two copies of
  "report" get different rows; deeper layers get *sharper* (about 0.5 in layer 3), not more spread
  out; and averaging still blurs. One sentence names the earlier model and points to Lecture 17.
- **Tutorials 5 and 7**, the same way; tutorial 7 now names the failures one at a time (a rare
  name, near misses like *policy* → *policía*, an idiom, a dropped verb, agreement), and gains a
  paragraph on the lever its table leaves out, getting the starting point right.
- **The decoding sweep** and `concepts/decoding.md`: rerun on the new model, five samples of 200.
  Greedy to any beam is still most of the gain (greedy 22.5, beam 2 23.9), but past beam 2 nothing
  is distinguishable, where the old model peaked at beam 3 to 5 and got worse at 10. The length
  penalty now helps a little at 1.5, where it hurt. Tutorial 8 says both, and that what a setting
  does depends on the model. If a deck says beam 10 is worse than beam 5, that is now true only
  of the old model.
- **The four course notebooks that train a Transformer** (Lecture 7, the A8 kickoff, A9, A13) pass
  `embedding_init="scaled"`. Eric decided today that each carries a clear note at the top: what
  changed, and that a comparison with a run from an earlier copy (A9 against an old A8, A13 against
  an old A9, a Final Project against either) must set `"pytorch"` to match it, or retrain the
  baseline, and say which in the write-up.
- `scripts/train_example_model.py` (now records the setting in the checkpoint) and the three
  training examples.

**Not moved, and why:**

- **The library default** stays `"pytorch"` until the Final Projects are in, as Eric decided.
- `docs/_generated/checkpoint_comparison.json` records an old, controlled comparison of two
  pre-fix checkpoints (the training-budget episode). It is history and stays.

### 1.1 Tutorials 3, 6 and 8 followed on Dec 1

The three tutorials that train toy phrase models now pass `embedding_init="scaled"` too, so every
notebook that trains a Transformer is on the fix. Their committed outputs are regenerated and the
prose that quotes them is updated.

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

## 2. The slides

Everything below is in `torchlingo-private/course/figures/embedding-fix/`, made by one script,
`slide_data.py`, with `old/` and `new/` side by side. Run on the old checkpoint, it reproduces the
existing figures exactly (Lecture 10's 6.51, 7.77 and 367 of 400; Lecture 13's six decodings; 8a's
two maps; the "like" maps), so old and new differ by the model alone. Every BLEU signature is
`nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`.

### 2.1 Lecture 8a, slides 22–23, the model

| | before | after |
|---|---|---|
| size | `d_model` 128, 4 heads, 3 + 3 layers, `d_ff` 512, 2,544,056 parameters, 3,000 shared pieces | unchanged |
| training pairs | 64,311 | unchanged |
| epochs, time | 36, 24.3 min | **40, 26.9 min** (Apple GPU) |
| train loss, validation loss | 3.73, 3.70 | **2.79, 2.92** |
| greedy BLEU on the 1,889 held-out pairs | 7.3 | **22.4** |

*"The honest result of this much data and this much training"* still fits, but the result is no
longer "about 7": a BLEU of 22 is a model that carries the gist of most sentences and gets
something wrong in many. Tutorial 7 now says *"the translations are often wrong. Most carry the
gist, and many have a mistake somewhere."* The same numbers are on Lecture 5's corpus slide and the
8b model slide, if those quote epochs, minutes or losses.

### 2.2 Lecture 8a, "A Learned Alignment, Seen"

- **Monotone**, *But we have a problem.*: the same output, *Pero tenemos un problema.*;
  `new/attention-alignment-monotone.png`.
- **Reordered**, *And that is very useful information.*: **no longer reorders.** The new model
  writes *Y eso es muy útil.*, dropping *información*. Two held-out sentences it translates exactly,
  each with a noun and adjective swapped, replace it:
  `new/attention-alignment-reordered-students.png` (*It's good for motivated students.* → *Es bueno
  para estudiantes motivados.*, `▁estudi` on `▁stud`, `▁mot` on `▁mot`; my pick) and
  `…-reordered-network.png` (*And this is a distributed network.* → *Y esto es una red
  distribuida.*). Same renderer and deck style as before.

### 2.3 Lecture 8b slide 23 and Lecture 8c slide 10, "like" in two senses

Same sentences, same layer, **a different head**. In encoder layer 3, the head at index 2 (head 3,
counting from 1) does what the old slide's head did: `like` puts 0.68 on *I* in *I like this
idea.* (the verb, looking at its subject) and 0.64 on *looks* in *It looks like water.* (the
preposition, looking at its verb). The old slide's head was index 1 (head 2 from 1); in the new
model that head is less clean (0.52 on `like` itself, then 0.60 on *It*). The model's outputs:
*Me gusta esta idea.* and, new, *Parece que el agua.* All layers and heads are in
`new/selfattn-like.json`.

**The layer-1 head maps** (`selfattn-L0H*.png`, `selfattn-layer1-avg.png`): new ones are in
`new/`. One flag: the existing `selfattn.json` and `selfattn_heads.json` are not what the library
computes for the old model (their peaks sit in the right places, but they are far softer), so they
were made some other way. The new files come from `capture_self_attention`. If a slide says the
first-layer heads are sharp, it is now the opposite: see Lecture 8c in section 1.

### 2.4 Lecture 10, slide 14, the decoder alone

Tutorial 7's model, the same 400 held-out sentences, `max_len` 60:

| | before | after |
|---|---|---|
| greedy | 6.51 | **22.91** |
| beam of 5 | 7.77 (+1.26) | **23.84 (+0.93)** |
| outputs that differ | 367 of 400 | **288 of 400** |

The claim holds: the decoder alone changes both the output and the score. The gain is smaller, as
expected from a model that is less uncertain. `new/greedy_vs_beam.json` has every hypothesis.

### 2.5 Lecture 13, slide 25, one sentence six ways

**Confirmed its source:** `l13-sampling/settings.py`, on tutorial 7's model; run on the old
checkpoint it gives the slide's six exactly. On the new one, *I want to change my life!*:

| | after |
|---|---|
| greedy | Quiero cambiar mi vida. |
| beam 5 | Quiero cambiar mi vida. |
| T 1, all tokens | Quiero cambiar mi vida. · Quiero cambiar mi vidaible. · Quiero cambiar mis vida así. |
| T 1, top-k 10 | Quiero cambiar mi vida. · Quiero cambiar mi vida ¡Espaso! · Quiero cambiar mi vida ¡Ah! |
| T 0.7 | Quiero cambiar mi vida. · Quiero cambiar mi vida ¡Te acuerdo! · Quiero cambiar mi vida ¡Ah! |

Greedy and beam now agree and are right, and the samples vary mostly in a junk tail after the
sentence. If the slide's point is that sampling gives back-translation variety, this sentence makes
it weakly now. `new/settings.json` has the same table for the script's five other held-out
sentences; please say which, if any, should replace it.

### 2.6 Lecture 8c, slides 29–33, the capacity table

All 21 points of the learning curve are rerun, with only the embedding start changed: same
corpus, splits, tokenizer, seed and 100,000-step budget. `notes/reports/a8-benchmark.md` is
regenerated from them, with September's curve kept beside it. **All four things you asked about
hold:** the sign change, its crossover, A8's 100K floor and the epoch guidance. The numbers all
moved.

Slide 32's table, before → after:

| pairs | 11.7M | 56M | difference |
|---|---|---|---|
| 25,000 | 9.55 → **15.47** | 9.24 → **14.82** | -0.31 → **-0.65** |
| 50,000 | 13.68 → **21.82** | 13.62 → **21.21** | -0.06 → **-0.61** |
| 100,000 | 15.95 → **28.81** | 17.79 → **29.77** | +1.84 → **+0.96** |
| 800,000 | 17.15 → **33.02** | 24.00 → **40.35** | +6.85 → **+7.33** |
| 1,200,000 | 16.93 → **33.22** | 24.08 → **40.00** | +7.15 → **+6.78** |

(The two rows the slide leaves out: 200,000 is 31.69 against 36.33, **+4.64**; 400,000 is 32.63
against 39.65, **+7.02**.)

What each slide's words need:

- **Slide 32**, "the same 48x more data is worth +7.4 BLEU to the 11.7M model and +14.8 to the
  56M one": now **+17.8** and **+25.2**. "Capacity is worthless at the small end and decisive at
  the large one" holds. The gap at A8's own floor, the amber row, is now under a point, where it
  was nearly two.
- **Slide 33**, "that covers both negative numbers above: the honest claim is that capacity does
  not measurably help below 50,000 pairs, not that it hurts": the two negatives are now -0.65 and
  -0.61, both just outside the half-point band and pointing the same way. The honest claim is
  *capacity does not help below 50,000 pairs, and may hurt a little*. "The two largest corpora
  stopped on the step budget" is now **three** for the 56M model (400,000 and up) and four for
  the 11.7M one (200,000 and up).
- **Slides 29 and 30**: "Eighteen training runs" is 21 now, all seven sizes at all three model
  sizes. "The 6-to-7-point gaps at the large end" holds.
- **The headline, if Eric wants one:** the fix is worth more than anything the sweep varies. The
  11.7M model on 100,000 pairs (28.81) now beats the 56M model on 1.2 million pairs without the
  fix (24.08).

For A8 itself: the 100K floor holds as a minimum, and for A8's 56M model it is not where the
returns stop. 100,000 to 200,000 pairs is still worth +6.56. A student at 50,000 pairs loses
about 8.6 BLEU against 100,000, and one at 25,000 about 15 (before the fix, 4.2 and 8.6). The
notebook's 35 epochs remain enough: validation was best at epoch 25.

Footnote for these slides: *"TorchLingo, embedding_init=scaled; 21 runs, one seed, Nov 30"*
after, and *"TorchLingo 0.2.11 and earlier, before the embedding fix"* before. These runs used
the cluster's installed library, with the benchmark script starting the embeddings itself, so a
library version in the footnote would claim more than the record shows.

## 3. Footnotes and versions

Your convention is right. The strings: **after**, *"TorchLingo 0.2.12, embedding_init=scaled"*
(`setup()` on the course branch now prints `0.2.12 (course @ 12f039d)`); **before**,
*"TorchLingo 0.2.11 and earlier, before the embedding fix"*. Every "after" number in section 2 was
computed by the 0.2.11 library code with the retrained checkpoint; the code that decodes and scores
did not change in 0.2.12, so the footnote is exact.

## 4. PyPI

Released: TorchLingo 0.2.12 is on PyPI, and `course` carries the same code. The changelog says what the setting does, that it is opt-in, that the default flips
after the Final Projects, and that the pretrained model is retrained with it.

## 5. The temporary branch

`cowork/tmp-tutorial-map-image` is deleted (it was at `b43958b`).

## Tasks

Done and off the repository's list: the retrain and everything that follows it, tutorials 3, 6
and 8 included; the PyPI release; the learning-curve rerun. The task for the stale checkpoint
closed too: it was never stale, since today's corpus gives the same 64,311 pairs. New and open:
moving the private repository's cluster scripts onto byurc, which Eric asked for on Nov 27, now
with code reaching the cluster through git so each run records the version it ran. The default
flip is unchanged, after the Final Projects.
