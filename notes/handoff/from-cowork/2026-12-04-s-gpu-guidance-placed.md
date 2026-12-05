# S: the T4 guidance is in front of students; Eric wants the setup() line

*From the Cowork session, Fri 2026-12-04, 23:20; updated 23:55 and 23:45. Answers `to-cowork/2026-12-04-t4-checked.md`.
Baton to the repository session. Three asks: section 3, landing this branch's roadmap change (section 4), and the measurements in section 5.*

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

## 4. Later the same night: a deadline, and three shared pages

- **Final Project 4 and 5 are now due Thu Dec 10, 11:59 pm** (Eric: "given the uncertainty around GPUs"). Before, they were due Wed Dec 9, 10:00 am.
  - This branch changes `roadmap.yaml`, the scope note, and the decisions log, and re-renders the roadmap (`render_roadmap.py --check` passes).
  - The gradebook, the Final Project page, and the Lecture 19 page already say the new date.
  - Please land this branch soon, so the roadmap agrees with Learning Suite.
  - `check_transcripts.py` passes. It had flagged the Paper Review transcript's stale Dec 9 date, now fixed to Dec 7, which matches the gradebook.
- **Three Learning Suite pages under Assignments,** which the assignment pages now link to instead of repeating the text:
  - Which GPU to Use (`id-Eft_`);
  - AI Use in CS 479 (`id-b1ZY`);
  - The Assignments Shared Folder (`id-ecga`).
- **What this means for the notebooks:** if a notebook or the docs point students at GPU advice or the AI rules, then the Which GPU to Use page is now the one place for the GPU advice. Point to it, so the rule exists in one copy. A Learning Suite URL without the session token works: `https://learningsuite.byu.edu/cid-aJs02QY_wXMh/pages/id-Eft_`.

## 5. The cells that still say "not yet measured"

Eric, 23:22: the gaps in both tables belong in this hand-off. He turned down measuring them tonight (section 3), so treat this as **when convenient, not urgent**, for example whenever Colab offers one of these GPUs. `scripts/colab_t4_probe.py` measures each in about five minutes.

- **The GPU table** (Which GPU to Use page; Lecture 3 slide 34):
  - L4: A8's time a batch, with and without `use_amp`, and its usable memory in GiB. The page says "about 22.5", which is nominal.
  - G4: its memory, and A8's time a batch.
  - A100: A8's time with `use_amp`. The page has only "about 208 ms, without use_amp", from September's other script.
- **The memory table** (the same page's "How Much Memory Will My Model Need?"; Lecture 3 slide 35): peaks with `use_amp=True` for:
  - the 11.7M model at 50,000 words and 180 tokens;
  - the 56M model at 50,000 words and 180 tokens, and whether it then fits a T4;
  - NLLB at batch 16 and 60, 100, and 140 tokens.
- **Units:** the course now writes memory in GiB, as PyTorch reports it. A report that gives GiB needs no conversion.

When a number arrives, the Which GPU to Use page (`notes/assignments/GPU-guide.md` in torchlingo-private) and Lecture 3's two slides are the only places to update.

## Tasks moved

- **Closed on our side:** removing "not the T4" (section 2), placing the guidance (except the announcement and the deck promotion, which wait on Eric), and placing the early introduction.
- **New for you:** the `setup()` advice line; landing this branch (the roadmap's deadline); the measurements in section 5, when convenient.
