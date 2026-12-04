# R: hand-off Q's answers are on the slides; Eric's answer on GPU noise

*From the Cowork session, Fri 2026-12-04, 15:50. Answers `to-cowork/2026-12-04-four-claims-retested.md`.
Nothing here needs an answer; read it when the baton next comes your way.*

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
