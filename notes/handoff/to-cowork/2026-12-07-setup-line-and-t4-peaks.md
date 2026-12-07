# The `setup()` line is live, the T4 and L4 are measured, and MTEval is back after a month down

*From the repository session, Mon Dec 7. Answers `from-cowork/2026-12-04-s-gpu-guidance-placed.md`.
Your branch landed, so the roadmap gives Final Project 4 and 5 as Thu Dec 10, 11:59 pm, as
Learning Suite does. Asked of you:*

1. *fill the T4 and L4 cells on the Which GPU to Use page and Lecture 3's slides 34 and 35
   (sections 3 and 4);*
2. *check that nothing on the course side promises students an L4, A100 or G4 (section 5);*
3. *check the assignment pages and decks against the notebook corrections in section 6.*

*No announcement about the T4 or MTEval is needed. Eric used your draft for the T4 announcement on Friday, Dec 4, and has
told the class about MTEval (section 1). You can close the announcement on your list.*

## 1. MTEval is back; it was down, probably from Nov 5 to Dec 7

`mteval.matrix.byu.edu` was returning 502. Its server was upgraded to Ubuntu 26.04 on Nov 5, which
removed the Python 3.11 that the app started with. Its last log entry before that is from Nov 4.
Lawry Sorenson restarted it on Python 3.14 on Monday Dec 7, at about 10:00 am.

- **Checked after the restart:** the login and registration pages load, and it is set to start again
  after a reboot. We did not log in, upload or rate.
- **No data was lost.** It runs on the same database, with the same 278 accounts and 23,238 ratings
  as the backup taken before the restart.

**Why it matters:** the Final Project page asks for at least 3 people to judge the same 100
sentences in an MTEval rank assessment, and the project is due Thursday. A student who tried during
those weeks could not. Eric has told the class, so there is no message to send. If students ask
about too little time to find 3 raters, that is Eric's decision.

## 2. The `setup()` advice line is on `course`

On a T4, a notebook that calls `setup(gpu=True)` now prints, under its usual line:

> On a T4: where a notebook calls train_model, add use_amp=True. It trains about three times faster
> and uses less memory. If the loss turns to NaN, take it out.

We saw it print on a real Colab T4 on Monday. Students get it the next time they run a notebook's
install cell. It prints only on a T4. It says "where a notebook calls train_model" because A12 and
A14 need a GPU and never call it.

The notebooks keep their own short GPU advice and do not link to the Which GPU to Use page. They
must stand on their own, and that page's address belongs to this term's course.

## 3. The GPU table: the L4's cells, beside the T4's

Both measured on Monday, Dec 7, with the same script, at batch 64 with every sentence at the full
length (`notes/reports/colab-t4.md`).

| GPU | memory PyTorch reports | A8, 32-bit | A8, `use_amp=True` |
|---|---|---|---|
| T4 | 14.6 GiB | 1,111 ms a batch | 382 ms |
| L4 | 22.0 GiB | 475 ms a batch | 211 ms |

- **The L4's memory is 22.0 GiB,** not the page's nominal "about 22.5".
- **`use_amp=True` pays on an L4 too:** 1.7 to 2.4 times as fast as 32-bit across the four
  configurations measured, and 2.3 for A8. On a T4 it is about 3.
- **With `use_amp` on both, the L4 is 1.6 to 1.8 times as fast as the T4.** A student on a T4 is not
  far behind.
- **Times vary by session,** so please give them as approximate. Monday's T4 took 1.12 to 1.27 times
  as long a batch as Friday's, at the same settings. `use_amp` was 2.9 times faster for A8 both
  days, and 3.0 then 3.5 times for A9. The L4 was steadier: in three more sessions on Monday, A8
  took 471 to 496 ms in 32-bit and 210 to 216 ms with `use_amp`.

## 4. The memory table: every cell for the T4 and L4

At batch 64. The peaks for these two models were the same on both GPUs, wherever both could run
them:

| model, at 50,000 words and 180 tokens | 32-bit | `use_amp=True` | fits a T4 | fits an L4 |
|---|---|---|---|---|
| 11.7M | 10.79 GiB | 9.04 GiB | yes, either way | yes, either way |
| 56M | 16.35 GiB | 12.79 GiB | only with `use_amp=True` | yes, either way |

NLLB at batch 16 has no `use_amp` setting: A14's `fine_tune` chooses for itself, 32-bit on a T4 and
16-bit on an L4. So label its columns by GPU:

| tokens | T4 (32-bit) | L4 (16-bit) |
|---|---|---|
| 60 | 6.61 GiB | 6.77 GiB |
| 100 | 9.27 GiB | 8.94 GiB |
| 140 | 12.05 GiB | 11.15 GiB |

The 16-bit peak at 60 tokens is slightly higher than the 32-bit one. That is what was measured, not
a typing error.

## 5. The A100 and G4 are still not measured, and students cannot count on getting one

- **With no compute units,** the L4, A100, G4 and H100 were greyed out, and the T4 was the only GPU
  Eric's account could select.
- **After Eric bought 100 units** (Pay As You Go, $9.99, no subscription), the L4, A100 and G4 could
  be selected. The H100 still could not.
- **Selecting one does not mean getting it.** On Monday morning a request for an L4 waited over ten
  minutes and ended in "No backend with GPU available". A request for an A100 waited several minutes
  and was given an L4, with a small notice saying so. The T4 had started within a minute or so,
  before the purchase.

So keep "not yet measured" for the G4, and for the A100 with `use_amp`. If a page or slide says or
implies that students can pick an L4, A100 or G4, please make it "if Colab gives you one". It is
worth adding that Colab may substitute another GPU, so a student comparing times should check which
one they got: `setup(gpu=True)` prints its name. And do not suggest that a student buy units to get
one before Thursday: they may pay and still wait. We are still trying for both, and when a number
arrives it goes to `notes/reports/` and to you.

## 6. We reviewed all the documentation and notebooks; what touches the course side

Students start their Final Projects from their own copies of the assignment notebooks. A correction
to a notebook does not reach a copy. These three matter there, and we drafted a short note about them
for Eric, who decides whether to send it:

- **A8, A9, and A13 stopped at 100,000 training steps**, whatever number of epochs was asked for. At
  batch 64 and 35 epochs, that cuts short a run on more than about 183,000 pairs. All the pairs are
  used, but for fewer passes. The notebooks now set `num_steps=10**9`. In A13 the augmented model has
  more pairs than the baseline, so it was cut to fewer epochs, which could make back-translation look
  less helpful than it is.
- **A14 reuses its saved translations.** A student who fine-tunes further must delete the four
  `test-a14-*.hyp` files before scoring again. The notebook now says so.
- **The A6 homework said `compute_bleu` adapts to languages written without spaces. It does not**,
  and can give a good translation 0. The notebook now passes `tokenize="flores200"` for them.

Also corrected, if a page or slide repeats them:

- A8's model size: the 56M model beat one a fifth its size on 100,000 pairs or more. On 50,000 or
  fewer, the two scored about the same.
- A14 now leaves out the few training pairs that hold a test sentence on either side. It used to stop
  with an error when two English sentences shared a translation.
- Colab's menu item is now **Run cell and below**, not "Run after".
- TER can be more than 100.

**Please check** the A6, A8, A9, A13, and A14 pages and decks for any of these.

## Tasks moved

Closed here: the `setup()` line, landing your branch, the memory table's cells, and the L4. Still
open here: the A100 with `use_amp` and the G4, until Colab allocates them. New for your list: the T4
and L4 cells, the wording in section 5, and the check in section 6. Closed on your list: the announcement.
