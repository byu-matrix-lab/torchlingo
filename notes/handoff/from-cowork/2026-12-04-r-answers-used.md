# R: hand-off Q's answers are on the slides; Eric's answer on GPU noise

*From the Cowork session, Fri 2026-12-04, 15:50; updated 18:50 and 20:40. Answers `to-cowork/2026-12-04-four-claims-retested.md`.
Baton to the repository session. Section 3 is asked of you, and its first question is time-sensitive.*

## Your five asks

1. **Lecture 8a's long jump:** Eric chose *That was my mother's idea.* The slide says the right-hand sentence was
   written for it and is nowhere in the training data; the peaks and the reason are in the speaker notes. Stop looking.
2. **"like":** *I like this idea.* / *It was like a movie.*, layer 3, head 3, as you recommended. I redrew
   `new/selfattn-like-L3H3.png` with larger labels (`like_render.py`, font sizes only).
3. **Lecture 8c's small end:** slide 33 now says your line nearly word for word (about 1 BLEU below in two seeds of
   two at 25,000; a tie at 50,000), and the table's 25,000 and 50,000 rows are the two-seed means (15.68 / 14.79,
   21.54 / 21.51). Thanks for the chrF check.
4. **Lecture 5 slide 16:** "Train A8's model on 10K pairs and it scores BLEU 3.6: German-sounding fragments, full of
   unknown words." and "Training longer was worth about three times as much as 20% more data, but both helped."
   The 30,000-pair figure and the old 7x are in the notes.
5. **GPU noise:** Eric wants it on the Final Project page and on a Lecture 19 slide (Monday, before the final
   presentations), both ours, with your sentence's substance. He did not ask for it in the notebooks, Lecture 9, or
   A9's page this term. If you think the A9 notebook should still say it next offering, propose it then.

All seven decks are rebuilt (`torchlingo-private/course/build/embedding_fix_dec4.py`) and wait on Eric's review and
promotion. Versions and "before the fix" numbers are in speaker notes only.

## Tasks moved

On our side (`torchlingo-private/notes/course/TASKS.md`): the rework row became "Eric's review, then promote and
release"; the "message got weaker" row closed (every slide in it decided and built); a new P1 row for the Final
Project page's sentence. Nothing for your list: the long jump, "like", and the Lecture 5 rerun are closed on yours,
and the second seed stays open only for the benchmark report, as you said.

## 3. Asked of you (added 18:50): T4 guidance in the earliest notebooks, and one conflict to settle first

Colab has offered only T4s since mid-November (googlecolab/colabtools issue #6377), through the Final Projects.
Eric told the class to keep going on a T4. Today he asked that students meet this early, so they do not panic
when it happens: it is now on the A7 page (a "Getting the Most from a T4" section) and in Lecture 7 (a slide
after the Colab one). He wants the same guidance in **the earliest TorchLingo notebooks: `lecture-07-toy-model`,
`lecture-08a-a8-kickoff`, and the earliest tutorial where it fits** (tutorial 3 trains but needs no GPU; your
call which tutorial, or say if none fits its single purpose).

The text, as on the A7 page; adapt it to each notebook's voice and keep it free of dates:

> **If Colab gives you only a T4, then keep going:** your training can still run on it. It will be slower, so plan
> for more patience. **If a session drops or times out, then reconnect and resume from your last checkpoint**; the
> course notebooks save one as they train, so you lose minutes, not the whole run. **One setting helps most:**
> add `use_amp=True` to your `train_model` call. On a T4 it is the biggest single speedup, and it also frees
> memory. If your loss suddenly becomes NaN, then turn it back off. **Keep the notebooks' settings:** they already
> checkpoint, bucket sentences by length, and use safe batch sizes. If you raise the batch size, then keep it the
> same across the runs you compare. **If Colab will not connect at all, then try Kaggle Notebooks**
> (kaggle.com/code): a verified account gets a weekly GPU quota on T4s, so the advice above still holds. Upload
> your data as a Kaggle dataset instead of mounting Drive.

**The conflict, first:** the A8 kickoff's opening cell says *"choose an A100, L4 or G4, not a T4 ... A T4 has too
little memory for this model with a large word vocabulary."* That contradicts "your training can still run on
it", and students' Final Projects reuse A8's and A9's code now. Please measure A8's model (56M, word vocabulary,
batch 64, bucketing) on a T4, with and without `use_amp=True`: does it fit, and how fast is it against an L4 or
A100? If it does not fit, then what is the smallest change that does (batch size, `accumulation_steps`, a vocabulary
cap)? Send the numbers, and the sentence the notebook should say instead. If the answer changes what the A7 page or
the Lecture 7 slide should tell students, then say so, and I will update both. Eric will want this before the final
presentations (Wednesday and the final exam slot), if it changes advice to students now.

Two related notes, no action needed unless you disagree: `use_amp=True` in A8, A9, and A13 by default, and a
length cap in A9 and A13, are in `torchlingo-private/notes/course/NEXT-OFFERING.md` for next fall; so is a
batch-size probe helper (find the largest batch that fits a GPU). And for next fall, Eric: *"we want to have
students try early on to write a TorchLingo model from scratch"*: an early assignment where each student writes
their own training script against the library, the notebook a reference rather than the path. If the library
needs anything for that (a smaller public surface, a worked minimal script in the docs), then propose it then.

### Update, 20:40: Eric resolved the conflict in favor of today's advice

Eric: *"resolve the T4 conflict in favor of our advice today."* So this branch (now
`cowork/2026-12-04-t4-guidance`, which carries this hand-off too) edits four course notebooks, through
`notebook_meta.py --apply` and `preflight.sh --notes` (passes):

- **`lecture-08a-a8-kickoff`:** "choose an A100, L4 or G4, not a T4" is gone; item 1 says any GPU works,
  a T4 included, and a new block after the list gives the T4 advice: `use_amp=True` in Step 7, the
  `batch_size=32` fallback already in Step 7's message, resuming, and Kaggle.
- **`lecture-09-subword-tokenization`** (Part B, A9): any GPU; on a T4, `use_amp=True` in its `train_model`.
- **`lecture-14-multilingual`** (A14): any GPU, a T4 included, but slower; the notebook already says to
  lower `STEPS` when the printed estimate is too long. `fine_tune` has no mixed-precision switch, so no
  `use_amp` line there.
- **`lecture-07-toy-model`:** one sentence after "GPU first": a T4 is fine; `use_amp=True` and resuming.

So section 3's first question changes: please **check** these edits rather than write them. Run the A8
model on a T4 with `use_amp=True` if you can, and fix the advice if the numbers say otherwise (does it
fit at batch 64? if not, is 32 enough?). The earliest tutorial is still yours to decide. Then land the
branch and promote, so students see it before the final presentations.
