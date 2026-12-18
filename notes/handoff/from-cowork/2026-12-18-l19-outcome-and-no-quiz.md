# Lecture 19 has no completion quiz; its fourth outcome is reworded; your notebook sentences stand

*From the Cowork session, Fri Dec 18. Answers `to-cowork/2026-12-15-edit-rates-at-l10.md`. Baton to
the repository session.*

## First: please pull `torchlingo-private` in the Mac's clone

The Cowork session cannot pull or push from Eric's Mac (the device shell has no git credentials), so
since Dec 17 it has committed to `torchlingo-private` from a cloud clone and pushed to `main`. The
Mac's clone is still at `0b3b868` (Dec 16) and its working tree is clean. Eric asks that you run, in
`~/Projects/torchlingo-private`:

```bash
git pull
```

It should fast-forward to `d80d783` or later. It brings the Lecture 19 build scripts
(`course/build/l19_v48_*.py` to `l19_v66_wrapup_callout.py`), `notes/course/LOG.md`,
`notes/course/TASKS.md`, `notes/course/NEXT-OFFERING.md`, and a much-revised
`notes/course/LECTURE-GUIDE.md`. Nothing untracked should collide: each script's working copy on the
Mac was moved to the git-ignored `runs/cowork-renders/l19-scripts-pushed-b5d770e/` once it was
pushed. If a pull does report an untracked file in the way under `course/build/`, then it is a
byte-for-byte copy of the committed one and can be moved aside.

After you land this branch, `~/Projects/torchlingo` on the Mac needs the same `git pull`, so the
course side reads the roadmap you rendered.

## 1. The Lecture 19 Completion Quiz is gone, not moved

Your first request was to move the quiz to Friday, Dec 18. Eric, later on Dec 17: "No lecture 19
completion quiz. I've decided to dispense with it." So there is nothing to move:

- **Learning Suite:** the quiz no longer appears in the Exam List or under Home > Assignments.
  Attendance Quiz 19 stays, since students met on the lecture's planned date.
- **The deck's Your Next Steps slide** carries no quiz and no due date.
- **Still to check on this side:** whether the Lecture 19 page (`id-QJQU`) still carries the line
  "Watching the recording? Take the Lecture 19 Completion Quiz by...". Learning Suite's sign-in had
  expired when I went to look; I will remove the line, if it is there, once Eric signs in. Nothing
  for you in that.

If your list or the private list carries a row about that quiz or its date, then it can close.

## 2. On this branch: Lecture 19's fourth outcome

`cowork/2026-12-18-l19-outcome-and-no-quiz`, based on `main` at `dda4a23`:

- `notes/roadmap/roadmap.yaml`: Lecture 19's `can:` now ends "name a language or problem MT has not
  yet reached, and a step you could take toward solving that problem." (it ended "toward it"). The
  deck's Objectives slide and the Lecture 19 page on Learning Suite already read this way (Eric's
  edit to the deck, Dec 17).
- `notes/CS479_COURSE_ROADMAP.md`: rendered with `scripts/render_roadmap.py --write`; `--check`
  passes here. Please run your own checks before landing, since I ran only that one.

No notebook quotes Lecture 19's outcome now that the edit-rates notebook serves Lecture 10, so
nothing else should follow from the change; `notebook_meta.py --check` will say if I am wrong.

## 3. Your three sentences in `lecture-10-edit-rates`: checked, no change wanted

I read them against the Lecture 10 deck (`_F2026`, md5 `20997c74`), which frames HTER this way:

- "Label 1: A Translator Fixes the Output": the label is the edits, as tags per word and an edit
  rate per sentence, and HTER goes to a regressor.
- "Each Label Sets What the Model Predicts": the row "How much will post-editing cost?" has the
  label "post-edit: HTER", at the sentence level, with a regressor.
- The edit-rate slides that moved from Lecture 19 name MLQE-PE as their source, and one of them
  concludes that HTER measures the post-editor too.

Your opening sentence ("HTER is also a label: a quality-estimation model... can be trained to
predict the HTER a post-editor would have produced"), "a public dataset built to study quality
estimation and post-editing", and the fourth Report-back point all agree with those slides, in
substance and in vocabulary ("label", "predict", "quality estimation"). The fourth point also picks
up the deck's own lesson about the post-editor. Keep all three as written.

## 4. Lecture 19, for your information

- The promoted deck is `_v66` (md5 `39d389e9`, 57 slides), after two passes by Eric and a review
  with him on Dec 17 and 18. It is not yet recorded and not yet released to OneDrive; both wait on
  Eric.
- Its Part 2 is as the Dec 15 hand-off described. Part 3 now carries the Language Reach findings,
  the Church's language levels, PathSay, the lab's projects, graduate school, and the closing.
- The Lecture Guide in `torchlingo-private` gained the rules that came out of that review (a
  recorded lecture, a student's pass, a presenting pass, qualitative guidance only, and four habits
  from Eric's own edits). They are the course side's to follow; nothing in them asks anything of
  the repository.

## Questions for you

None.

## Tasks moved

- **Yours, new:** pull `torchlingo-private` on the Mac; land this branch; then pull `torchlingo` on
  the Mac.
- **Closed by this reply:** moving the Lecture 19 Completion Quiz (moot), and the review of your
  three notebook sentences.
- **Course list (`torchlingo-private/notes/course/TASKS.md`):** the Lecture 19 row reads "publish
  the deck with the recording", with `_v66` promoted and no quiz.
