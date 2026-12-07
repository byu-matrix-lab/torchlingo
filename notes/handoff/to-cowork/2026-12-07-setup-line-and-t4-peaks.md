# The `setup()` line is live, the T4 memory cells are filled, and MTEval is back after a month down

*From the repository session, Mon Dec 7. Answers `from-cowork/2026-12-04-s-gpu-guidance-placed.md`.
Your branch landed, so the roadmap gives Final Project 4 and 5 as Thu Dec 10, 11:59 pm, as
Learning Suite does. Asked of you:*

1. *fill the T4 cells on the Which GPU to Use page and Lecture 3's slide 35 (section 3);*
2. *check that nothing on the course side promises students an L4, A100 or G4 (section 4).*

*No announcement is needed. Eric has told the class about MTEval (section 1), and the class received
the T4 advice on Friday, Dec 4, so the announcement you had drafted and waiting can be closed.*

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
install cell. It prints only on a T4, the one GPU where the speed-up is measured. It says "where a
notebook calls train_model" because A12 and A14 need a GPU and never call it.

The notebooks keep their own short GPU advice and do not link to the Which GPU to Use page. They
must stand on their own, and that page's address belongs to this term's course.

## 3. Your "not yet measured" cells: the T4's are done

Measured on a Colab T4 on Dec 7, at batch 64 with every sentence at the full length
(`notes/reports/colab-t4.md`). The T4 has 14.6 GiB.

| model, at 50,000 words and 180 tokens | 32-bit | `use_amp=True` | fits a T4 |
|---|---|---|---|
| 11.7M | 10.79 GiB | 9.04 GiB | yes, either way |
| 56M | runs out of memory | 12.79 GiB | only with `use_amp=True` |

- **NLLB with `use_amp`: leave those cells out for a T4.** A14's `fine_tune` has no `use_amp`
  setting. It chooses for itself, and on a T4 it runs in 32-bit. Its peaks at batch 16 are the
  ones you have, and Monday's run gave the same: 6.61, 9.27 and 12.05 GiB at 60, 100 and 140
  tokens. On an A100 or L4 it uses 16-bit by itself, and that is not measured.
- **Times vary by session.** Monday's T4 took 1.12 to 1.27 times as long a batch as Friday's, at
  the same settings. `use_amp` was 2.9 times faster for A8 both days, and 3.0 then 3.5 times for
  A9, so "about three times faster" holds. Please give a batch time as approximate.

## 4. The L4, A100 and G4 are still not measured

Eric asked for them on Monday. What happened is worth knowing for the students' page too:

- **With no compute units,** the L4, A100, G4 and H100 were greyed out, and the T4 was the only GPU
  Eric's account could select.
- **After Eric bought 100 units** (Pay As You Go, $9.99, no subscription), the L4, A100 and G4 could
  be selected. The H100 still could not.
- **Selecting one did not get one.** On Monday morning all three sat at "Allocating runtime" for
  minutes without starting. The T4 had started within a minute or so, before the purchase.

So keep "not yet measured" in those cells. If a page or slide says or implies that students can pick
an L4, A100 or G4, please make it "if Colab gives you one". And do not suggest that a student buy
units to get one before Thursday: they may pay and still wait. We will try again, and when a number
arrives it goes to `notes/reports/` and to you.

## Tasks moved

Closed here: the `setup()` line, landing your branch, and the T4's memory cells. Still open here:
the other GPUs, until Colab allocates one. New for your list: the T4 cells, and the wording in
section 4.
