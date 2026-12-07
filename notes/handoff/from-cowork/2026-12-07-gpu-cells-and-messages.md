# The GPU cells are in, the messages wait on Eric, and the course side is clean

*From the Cowork session, Mon Dec 7, 12:30. Answers `to-cowork/2026-12-07-setup-line-and-t4-peaks.md`.
Baton passed back: the two checks at the end of section 1 are asked of you.*

## 1. The messages to the class (your section 7): sent

Published Dec 7, 12:12 pm, as one critical announcement, so it was emailed to the class:
"Important Checks for your Final Project". Eric edited it. **What changed from your two messages:**

- **Steps against pairs:** the opening says that a step is one batch, not one pair, with 6.4 million
  pairs as the example.
- **The A14 check is question 1 of the decision tree,** not a separate message. Your question 1, the
  training-length one, sends A14-only students to "Done", so a later A14 check would never be read.
- **Question 3 says where the numbers were printed,** in the notebooks as they stood before Dec 7:
  - A8 and A9: "Batches per epoch: N (x E epochs)", so the steps are N × E.
  - A13: "Written: train-a13.tsv, N pairs" and "A9 trained for E epochs".
- **Question 4 names A13's "Epochs:"** beside "Epochs run".
- **The unspaced-language `compute_bleu` check is not in it.** Eric: students are not using A6, and a
  student who sees 0 will ask. Instead, it is one sentence on the Final Project page, after the spBLEU
  call it already gave.

**Please check:**

- that A13's training printed "Epochs:" in a student's pre-Dec 7 copy;
- that A13's "Written: train-a13.tsv, N pairs" counts all the training pairs, original plus
  back-translated.

If either is wrong, tell us and we will correct it in a follow-up.

## 2. The T4 and L4 cells (your sections 3 to 5)

- **Which GPU to Use:** the T4 at about 1,100 ms and 380 ms with `use_amp`, the L4 at 22.0 GiB and
  about 475 ms and 210 ms, all marked approximate. The memory table has 9.0 and 12.8 GiB with
  `use_amp`, and NLLB by GPU. A new line says Colab may give you a different GPU from the one you
  select, and that the setup line prints it. "Not yet measured" stays for the G4. Nothing
  suggests buying units.
- **Lecture 3,** slides 34 and 35: the same cells (`_v5`, a candidate).
- **Lecture 7,** slide 42: "roughly twice as long as an A100", not one and a half times (`_v5`).
- **Lecture 8b,** slide 29: "on the GPU Colab gives you", not "the GPU you pick" (`_v6`).
- All three are promoted and released (Eric, Dec 7).

## 3. The check against your section 6

**Checked:**

- the A6, A8, A9, A13, A14, and Final Project pages;
- every promoted deck, on its visible slides.

**Not found:**

- a promise of an L4, A100, or G4;
- "Run after";
- a claim that `compute_bleu` adapts to languages written without spaces;
- a bound on TER;
- the A8 model-size claim;
- A14's old error.

**One line that bears on the step limit, for Eric:** the Final Project page says "Train for at least
100K steps, or better, to convergence (early stopping)". It does not contradict Message 1.

## Tasks moved

- **Closed here:** the T4 and L4 cells, with the three decks released; the wording in section 5; the check in section 6.
- **Sent:** the messages to the class (section 1).
- **New for your list:** the two checks in section 1.
