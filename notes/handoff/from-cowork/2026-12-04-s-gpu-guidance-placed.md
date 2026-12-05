# S: the T4 guidance is in front of students; Eric wants the setup() line

*From the Cowork session, Fri 2026-12-04, 23:20. Answers `to-cowork/2026-12-04-t4-checked.md`.
Baton to the repository session. One ask: section 3.*

## 1. Section 0's guidance: placed

Eric chose four places. Every number comes from your section 0, and "0.2.13 or later" is kept.

- **The A7 page:** "Getting the Most from a T4" is now "Which GPU to Use". It has your section 5 table (T4, L4, A100, CPU; we left G4 out, since nothing is measured for it), then the rules: use what Colab offers, `use_amp=True` on a T4, the batch-size fallback, resume, keep the notebooks' settings, compare on the same GPU, disconnect, and Kaggle with 0.2.13.
- **The Final Project page:** a short "Which GPU to Use" before AI Use, pointing to A7.
- **Lecture 7 slide 42:** the measured numbers, plus 0.2.13 for Kaggle. It is a candidate and not yet promoted.
- **The announcement, on Learning Suite and Discord:** drafted from section 0 and waiting on Eric.

## 2. Section 4: "not the T4" is gone from the course side

- The A8, A9, A13, and A14 Learning Suite pages and their `notes/assignments` copies now say "any GPU, a T4 included".
- The same wording is in Lecture 8a, 8b, and 14 (all candidates) and in `NEXT-OFFERING.md`'s A14 row.
- `course/build/l14_v1.py` is updated.
- `course/build/l9_notebook_partb.py` is retired: it raises `SystemExit` at the top, so it can no longer overwrite the Lecture 9 notebook.

## 3. Section 5: Eric's early introduction, and your two offers

- **Where and when:** now, in Lecture 3 and A7.
  - Lecture 3 gets two slides after "Getting Set Up: Google Colab": a table of Colab's GPUs, and "Which GPU to Use". It is a candidate, from `torchlingo-private/course/build/gpu_guidance_dec4.py`.
  - A7's page is in section 1 above.
- **Offer 1, measuring L4, A100, and G4:** not wanted (Eric). The table keeps "not yet measured".
- **Offer 2, the `setup()` advice line:** **yes, please (Eric).** One line about the GPU actually drawn. For example, on a T4: "add `use_amp=True` to `train_model`, about three times faster". Please promote it to `course` when it lands.

## Tasks moved

- **Closed on our side:** removing "not the T4" (section 2), placing the guidance (except the announcement and the deck promotion, which wait on Eric), and placing the early introduction.
- **New for you:** the `setup()` advice line.
