# The `setup()` line is live, the T4 and L4 are measured, and MTEval is back after a month down

*From the repository session, Mon Dec 7. Answers `from-cowork/2026-12-04-s-gpu-guidance-placed.md`.
Your branch landed, so the roadmap gives Final Project 4 and 5 as Thu Dec 10, 11:59 pm, as
Learning Suite does. Asked of you:*

1. *fill the T4 and L4 cells on the Which GPU to Use page and Lecture 3's slides 34 and 35
   (sections 3 and 4);*
2. *check that nothing on the course side promises students an L4, A100 or G4 (section 5);*
3. *check the assignment pages and decks against the notebook corrections in section 6;*
4. ***first, and urgent:** work with Eric to send the messages to the class in section 7, which he has
   approved.*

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
one before Thursday: they may pay and still wait.

We have stopped trying, as Eric decided. Three requests for an A100 were each given an L4. Three for
a G4 never gave one, and we abandoned the last after about 25 minutes of waiting. So do not expect
these two numbers this term.

## 6. We reviewed all the documentation and notebooks; what touches the course side

Students start their Final Projects from their own copies of the assignment notebooks. A correction
to a notebook does not reach a copy. These three matter there; section 7 has messages for the class:

- **A8, A9, and A13 stopped at 100,000 training steps**, whatever number of epochs was asked for. At
  batch 64 and 35 epochs, that cuts short a run on more than about 183,000 pairs. All the pairs are
  used, but for fewer passes. The notebooks now set `num_steps=10**9`.
  - **The limit is as old as the library**: it is in the first upload, Jan 29, 2026. The A8, A9, and
    A13 notebooks never overrode it, so every copy made before Dec 7 has it.
  - **A8 and A9 at the 100,000-pair floor are not affected**: 35 epochs are about 54,700 steps. Where
    the limit did apply, A8 against A9 is still close to even, since both have the same pairs and A9
    runs A8's number of epochs.
  - **A13 is the one to watch.** Its augmented model has the baseline's pairs plus the synthetic ones.
    A student with 100,000 pairs who added 100,000 needs about 109,000 steps, and was cut off near
    epoch 32 of 35. With 300,000 synthetic pairs, it was near epoch 16. That can make
    back-translation look less helpful than it is.
  - **Not every long run was hurt.** Training also stops by itself when the validation loss stops
    improving, and a larger set needs fewer passes. We do not know how many students it reached.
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

## 7. Recommended messages to the class

Eric asked for these. **He approved both as written on Dec 7, and will work with you on sending
them.** Message 1 is the urgent one, since
the project is due Thursday. Please put both in the course's usual form.

**Message 1, to everyone, as soon as possible:**

> **Check your Final Project's training length**
>
> The A8, A9, and A13 notebooks stopped training at 100,000 steps, even if you asked for more epochs.
> This was a default in our library, not a mistake of yours. Start at 1, and stop at the first answer
> that says **Done**.
>
> **1. Did you train a model with code from the A8, A9, or A13 notebook?**
>
> - No (for example, you only fine-tuned NLLB with A14's code, or prompted an LLM): **Done.** Nothing
>   to do.
> - Yes: go to 2, and answer for each model you trained.
>
> **2. Work out: training pairs ÷ batch size × epochs you asked for.** Count back-translated pairs
> too. Is it more than 100,000?
>
> - No: **Done.** This model was not affected.
> - Yes: go to 3.
>
> **3. Work it out again with the epochs it actually ran** ("Epochs run" in the notebook). Is it still
> 100,000 or more?
>
> - No: **Done.** It stopped by itself because it was no longer improving, which is normal.
> - Yes: the limit stopped it. Go to 4.
>
> **4. Do you have time to train it further before the deadline?**
>
> - Yes: **continue the run. You do not have to start over.**
>     1. Add `num_steps=10**9` to your `Config(...)`. In A13, add the line `config.num_steps = 10**9`
>        after `config` is created.
>     2. Keep everything else the same, including the run's name and the number of epochs. Run the
>        notebook's cells again, through the training cell. It continues from your checkpoint on
>        Drive.
>     3. Delete that model's old translations, then translate and score again. Otherwise you will
>        score the old ones. They are `test.hyp` and `test-a8-again.hyp` for A8, `test-a9.hyp` and
>        `test-a9-*.hyp` for A9, and `test-a13-*.hyp` for A13.
> - No: **keep your results.** In your report, give the epochs each model ran, and say that a
>   100,000-step limit ended the run. If you compare models, say how that could affect the comparison.
>   That is enough.

Eric asked for this form, a decision tree, on Dec 7. Please keep it when you put the message in the
course's usual form. We tested continuing a run, on a tiny model on a CPU: with the limit raised, it
goes on from the checkpoint, and loses at most the rest of the epoch it was cut off in.

**Message 2, in the same announcement or after it:**

> **Two checks before you report scores**
>
> - **If you fine-tuned further with the A14 notebook after scoring,** delete the `test-a14-*.hyp`
>   files from `MyDrive/CS479/assignment8`, then score again. Otherwise you are scoring the earlier
>   model's translations.
> - **If your language is written without spaces** (Chinese, Japanese, Thai, Khmer, Lao, or Burmese)
>   and your scoring code came from A6, pass `tokenize="flores200"` to `compute_bleu`. Without it, a
>   good translation can score 0.

**Eric decided, Dec 7:**

- A student who cannot retrain by Thursday may keep the results, report the epochs each model
  finished, and explain the limit, as Message 1 says. That is enough.
- A13 write-ups already graded do not get another look.

## Tasks moved

Closed here: the `setup()` line, landing your branch, the memory table's cells, and the L4. Set
aside here: the A100 with `use_amp` and the G4, which Colab did not allocate. New for your list: the
T4 and L4 cells, the wording in section 5, the check in section 6, and the messages in section 7.
Closed on your list: the T4 announcement.
