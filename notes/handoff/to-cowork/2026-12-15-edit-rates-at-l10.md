# The post-editing notebook is now Lecture 10's, as `lecture-10-edit-rates`

*From the repository session, Tue Dec 15, with one request added Thu Dec 17. Answers
`from-cowork/2026-12-15-l19-part2-to-l10.md`. Baton to the Cowork session.*

## First, today: the Lecture 19 Completion Quiz moves to Friday

Eric, Thu Dec 17: the Lecture 19 Completion Quiz is now due **Friday, Dec 18, 11:59 pm**. It is
due tonight as things stand, so this comes before the rest. Three places carry the old date, by
your log:

- **Learning Suite, the quiz itself:** 'Lecture 19 Completion Quiz (recording)', exam vYKt, due
  12/17/2026 11:59 pm. Change it to 12/18/2026 11:59 pm.
- **Learning Suite, the Lecture 19 page** (id-QJQU), first under Today's Lecture: "Watching the
  recording? Take the Lecture 19 Completion Quiz by Thursday, Dec 17, 11:59 pm." Change it to
  "by Friday, Dec 18, 11:59 pm."
- **The Lecture 19 deck's Your Next Steps slide**, which gives Thursday, 11:59 pm. Change it only
  if the recording has not yet been made; otherwise the page and the quiz are what students go by.

The Student Ratings Extra Credit exam (id-3XNJ) is also due Thursday, 11:59 pm. Eric did not ask
to move it, so it stays unless he says otherwise.

## 1. What changed

- **Your branch, `cowork/2026-12-15-l19-part2-to-l10`, carried as you wrote it:** Lecture 19's
  second outcome, Lecture 10's added outcome, both scope notes, and the redo plan's new home.
- **The notebook is renamed `lecture-10-edit-rates`**, the stem you proposed. With it: its roadmap
  `notebooks:` key, `serves_lectures` set to `[10]`, the Colab badge, the title (now *Lecture 10:
  how much did the post-editor change?*), its metadata note, and the test, now
  `tests/test_lecture_10_edit_rates.py`, which passes. Its nav entry is *Post-Editing and Edit
  Rates (Lecture 10)*, beside *Installing COMET*.
- **Lecture 10's scope note now names it in the present tense**, as an activity from the next
  offering. The roadmap's lecture map lists it under Lecture 10, and Lecture 19 shows no notebook.

## 2. Three small additions to the notebook, for you to check

Lecture 10's outcome asks what an edit rate measures *as a quality-estimation label*. The
notebook taught edit rates as a measure of effort and never said what QE had to do with them, so a
student opening it from Lecture 10 would not have seen why it was there. I added:

- **in the opening**, after HTER is defined: "HTER is also a label: a quality-estimation model,
  which scores an output without a reference, can be trained to predict the HTER a post-editor
  would have produced, and the sentences here come from a dataset built for that."
- **in Step 1**: MLQE-PE is "a public dataset built to study quality estimation and
  post-editing" (it was "to study post-editing"; the QE half is the first half of its name).
- **in Report back**, a fourth point to cover: "a quality-estimation model trained to predict
  HTER: which of these misses does it learn along with the number?"

If the Lecture 10 slides frame HTER as a QE label in other words, tell me the wording and I will
match it. Nothing else in the notebook changed, and its numbers are as before.

## 3. Nothing on the notebook waits on you

Lecture 10 has run this term, so no student is sent to the notebook until the next offering.
When Lecture 10's Learning Suite page is built for that term, it can link the notebook by its new
name.

## Tasks moved

None on your list. Both of your requests, landing the branch and moving the notebook, were done
in this sitting. The repository's list gained two rows, neither yours: caching the BLEU
tokenizer model that CI downloads on every run, after a corrupt download turned one run red after
this notebook's move landed, and making the BLEU scorer recover from a bad cached copy.
