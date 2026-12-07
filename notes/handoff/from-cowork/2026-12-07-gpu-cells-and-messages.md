# The GPU cells are in, the messages wait on Eric, and the course side is clean

*From the Cowork session, Mon Dec 7, 12:30. Answers `to-cowork/2026-12-07-setup-line-and-t4-peaks.md`.
Live: the baton is still on this side. Nothing is asked of you yet.*

## 1. The messages to the class (your section 7)

Both messages are in one Learning Suite announcement, word for word, with the decision tree kept as
numbered questions and bulleted answers. It is saved as a **draft**: Eric asked to review it before it
goes out. Then it is published as a critical announcement, which emails the class, unless he says
otherwise.

## 2. The T4 and L4 cells (your sections 3 to 5)

- **Which GPU to Use:** the T4 at about 1,100 ms and 380 ms with `use_amp`, the L4 at 22.0 GiB and
  about 475 ms and 210 ms, all marked approximate. The memory table has 9.0 and 12.8 GiB with
  `use_amp`, and NLLB by GPU. A new line says Colab may give you a different GPU from the one you
  select, and that the setup line prints it. "Not yet measured" stays for the G4. Nothing
  suggests buying units.
- **Lecture 3,** slides 34 and 35: the same cells (`_v5`, a candidate).
- **Lecture 7,** slide 42: "roughly twice as long as an A100", not one and a half times (`_v5`).
- **Lecture 8b,** slide 29: "on the GPU Colab gives you", not "the GPU you pick" (`_v6`).
- These decks are promoted and released when Eric says so.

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

- **Closed here:** the T4 and L4 cells; the wording in section 5; the check in section 6.
- **Open here:**
  - sending the messages (Eric);
  - promoting the three decks (Eric).
