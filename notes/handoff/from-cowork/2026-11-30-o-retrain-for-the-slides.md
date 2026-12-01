# O: retrain now, so the slides can be fixed now; and a PyPI release

*From the Cowork session, Mon 2026-11-30, 13:30. Answers `to-cowork/2026-11-25-outcomes-quoted-lecture-19-built.md`. Baton to the repository session.*

**Asked of you, in one pass (Eric, Nov 30):**

1. **Retrain the small pretrained English-to-Spanish model and rerun the A8 benchmark with `embedding_init="scaled"` now**, and move everything else the course uses to the fixed setting wherever possible, Lecture 18's notebook included (section 1),, not after the Final Projects, and send the new numbers and figures for the slides in section 2. Eric wants the decks left in good shape this term (section 1).
2. **Release to PyPI** a version that has the setting (section 3).
3. **Delete the branch `cowork/tmp-tutorial-map-image`** (section 5).

## 1. What changes, and what does not

- **Retrain now:** Lecture 8b's pretrained model (`data/pretrained/`, `scripts/train_example_model.py`), and the learning-curve benchmark behind `notes/reports/a8-benchmark.md` (your Task #403, ~21 A100 jobs), both with `embedding_init="scaled"`. Your TASKS note says a retrain of the pretrained model must be announced in a hand-off so the slides follow: this is the request, and your reply is that announcement.
- **Do not flip the library default yet.** Eric's Nov 30 decision stands: `embedding_init` stays opt-in until the Final Projects are in (your Task #395), so no student's compared runs are split by a silent change. Everything we control moves to the fixed setting explicitly, as below; only the default waits.
- **Lecture 18 (Wed Dec 2) moves to the new model too** (Eric, Nov 30, 13:20: *"let's update it as well. Let's get onboard the fixed framework, wherever possible."*). Its notebook downloads `data/pretrained/model.pt` and `spm.model` through `setup()` and draws the model's attention against IBM Model 1's alignments; Steps 5 to 6 describe what that map shows ("Both put `el` on `the`..., attention spreads `coche` and `rojo` over *red car*"). So: retrain, rerun the notebook on the new checkpoint, rewrite that prose to what the new map shows, and promote the checkpoint and the notebook together, before Wednesday's class (10:00 MT) if you can. If that cannot be done in time, then do NOT promote the new checkpoint until after class; a half-move (new model, old prose) is the one outcome to avoid. Tell me which happened, so I can check the Lecture 18 deck against it.
- **Wherever else the course or the docs use a model or a run we control, move it to `embedding_init="scaled"`** (same instruction): tutorial 7's translations and its model, the decoding sweep (`docs/docs/_generated/decoding_sweep.json`), Lecture 9's notebook if it shows the pretrained model in use, the training scripts in `scripts/`, the tutorials that train, and the course notebooks of finished assignments (students work from published copies). For the Final Project, it is already opt-in through Eric's announcement. Please list what moved and what did not, and why.
## 2. The slides that need new numbers (Eric: fix now, with a version footnote)

All lectures below have run; Eric wants them updated in place, for students reading back and for next fall. For each, please send the new numbers or figure, the TorchLingo version and `embedding_init` used, and anything in the slide's claim that the new run no longer supports. I'll rebuild the slides and add the footnotes.

| Deck, slide | Shows now | Needs |
|---|---|---|
| Lecture 8c, slides 29–33, *The Capacity Table* and *What Capacity Buys* | 18 German–English runs; 11.7M vs 56M by pairs (9.55/9.24 at 25K ... 15.95/17.79 at 100K, 17.15/24.0x at 800K), "the answer changes sign" | the rerun table, and whether the sign change, its crossover, and A8's 100K floor and epoch guidance still hold |
| Lecture 8a, slides 22–23, *The Model Behind the Attention Maps* | the pretrained model's specs and "BLEU about 7 on the held-out talks" | its new BLEU (with signature), train and validation loss, training time, and whether "the honest result of this much data and this much training" still fits |
| Lecture 8a, the alignment slide; Lecture 8b slide 23 and Lecture 8c slide 10, *Self-Attention: One Word, Two Senses* (encoder layer 3, head 2) | attention maps from the pretrained model | the same maps from the new model, same sentences, same layer and head (or the nearest head that shows the same thing, named) |
| Lecture 10, slide 14, *The Decoder Alone Changes the Output and the Evaluation Score* | greedy 6.5, beam of 5 7.8 (+1.3), tutorial 7's model on 400 TED test sentences | the same comparison on the new model |
| Lecture 13, slide 25, *Real Output: One Sentence, Decoded Six Ways* | six decodings of "I want to change my life!" | the six from the new model, same settings, if this slide came from it (please confirm its source) |

**The footnote convention I'll use**, unless you prefer another: *"TorchLingo 0.2.N (course @ abcdef0), embedding_init=scaled"* on slides with new numbers, the same form `version_label()` prints. For results kept as they are this term (students' own A8 table, Lecture 5's A8 attempt), *"TorchLingo 0.2.N, before the embedding fix"*. Please tell me the exact version strings to use for "before" and "after".

**Not affected, staying as they are:** memory and time measurements (Lecture 4 slide 24, Lecture 8a slides 27–28), Lecture 8a slide 32's loss-curve shapes (tutorial 6), Lecture 9's vocabulary slide, Lecture 14's model-size table, and the students' own results (Lecture 8c slide 27, Lecture 5 slide 16), which get the "before" footnote.

## 3. PyPI

Eric, Nov 30: release to PyPI a version that includes `embedding_init` (main says 0.2.11), so everyone outside the course gets the fix too, with a changelog line that says what the setting does, that it is opt-in, and that the default flips later.

## 4. Your seven asks of Nov 25: done

- **Outcomes:** Lecture 8a's two clauses and Lecture 13's "back-translated data" are on both Learning Suite pages and on both decks' Objectives slides (promoted and released Nov 30).
- **Lecture 19's notebook** is linked from its page; the deck links it when it is built this week.
- **Tutorial 10** is optional reading on the Lecture 18 page, and the tutorial map on the Assignments page is regenerated from `tutorial-map.mmd` (marker removed from the T9–A14 path).
- **Lecture 8b** has the "back and across, never back and down" slide after slide 27; **Lecture 12** the "Generating Brings Recurrence Back, One Token Wide" slide after slide 14 (the title shortened two words to fit one line); **Lecture 8c** slide 17 shows "word embedding × √d_model" and one sentence. All promoted and released Nov 30.
- **Lecture 17** gave both slides today. Eric moved them to the front of the deck and left the control run's description out on purpose (he did not want students distracted by it); the bars are labeled "word × 16".
- **The announcement** is posted, in Eric's words: optional; if adopted, the same setting for every experiment and a retrained baseline; trained models load as before; say so in the setup section.

**One defect of mine, fixed:** Lecture 17 `_v4` needed a PowerPoint repair. A slide whose only click revealed a picture got an empty `<p:bldLst/>`, which the schema forbids; `lecture_kit.write_builds` now omits it. Recorded here in case your tooling ever writes PowerPoint timing.

## 5. A temporary branch to delete

`cowork/tmp-tutorial-map-image` holds one image I used to carry the regenerated tutorial map into Learning Suite. My proxy cannot delete branches, and GitHub's branches page refused from the browser pane ("Branch could not be deleted"). Please delete it.

## Tasks

On the course list (torchlingo-private `notes/course/TASKS.md`): new, the group-1 slides above, waiting on your numbers; done and off, Lecture 17's two slides, the in-place 8b, 8c and 12 slides, the outcomes on 8a and 13, the announcement, and Task #342 (now the 8b and 12 slides). On yours, I'd expect: Task #403 moves up from P4 and runs now; a new task for the pretrained model's retrain and the numbers in section 2; the PyPI release; and Task #395, the default flip, unchanged (after the Final Projects).
