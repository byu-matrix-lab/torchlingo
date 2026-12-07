# TorchLingo — Session Task List

Every task here can be finished, and is deleted once it is; nothing else belongs in this file.
Library and notebook engineering only: course work is in `torchlingo-private/notes/course/TASKS.md`,
under the same task numbers. The labels and every other standing rule are in `CLAUDE.md`, under
"The task list". What was done, and when, is in git and in `notes/handoff/`.

## Priorities

P1 to P4 answer one question, *who meets it, and when?*, and the table is sorted by them (Eric,
Oct 25; on Oct 26 P4 was split from P3, which held 44 of 50 tasks). A student's **path** is what
they run, read for points or are graded on: the assignment notebooks, the library code those call,
what `course` serves, and the Final Project.

- **P1: a student, within about three weeks.** Something on the path in that window is broken,
  missing, or unverified as students will take it; or a dated promise to Eric or Cowork falls
  inside the window.
- **P2: a student, later this term, or the guards on the path.** A lesson an assignment leaves
  to a tutorial; a decision, prediction or interpretation missing from a coming assignment; a
  standing rule that shipped code breaks; the checks and tools that protect `main` and `course`
  and land and promote to them; or something Eric asked for, with no date.
- **P3: only the maintainers, at no set time.** Nothing on any student's path changes, this
  term or next, if it is never done: tooling and tests, CI and docs gates, library refactors and
  docs pages a student is not sent to, and tutorial-only changes (tutorials carry no points,
  Eric, Oct 25). The test: if it were never done, would anyone but us notice?
- **P4: a student, the next offering.** It changes the path, but only for a later term: a
  lecture or assignment that has already run, the syllabus, or a change held for a semester
  boundary.

Within a level, the earlier date comes first. Re-rank when the calendar moves. A task whose
work sits in an open pull request says "In review" and keeps its row until the PR merges.

## Tasks

| | P | Task | Critical for | State |
|---|---|---|---|---|
| #396 | **P2** | Comparison study, RQ3: what each tool says when something goes wrong | **lib** | Open — P2, not P1 (Eric, Nov 30): Dec 18 is an aim, not a dated promise, so Tasks #396 to #401 stay off the session list. **Runs done Dec 4**: all six scenarios in Joey NMT and in TorchLingo both as shipped and `"scaled"` (`results/raw/rq3_failures.json`; the Joey venv is now `experiments/setup_joey.sh`). Healthy control: 4.09 as shipped, 56.54 scaled, 84.84 Joey; PR #429's 77.3 for scaled came from a lost run and does not reproduce. **Left: Eric decides which TorchLingo the paper reports, next session** (results, options and a recommendation in the details below), then the section is written (Task #399). Paper aimed at Dec 18 (Eric, Nov 27); its work is in `torchlingo-private/papers/` |
| #397 | **P2** | Comparison study, RQ4: same model, same data, on BYU RC | **lib** | **Course language running since Dec 4** (arrays 16064108 rows 0, 2 and 4, and 16064589 rows 1, 3 and 5; `torchlingo-private/hpc/manifests/rq4.txt`): English–German 100,000 pairs, both tools, three seeds, matched as `experiments/rq4_joey.py` documents (noam, the one schedule both share; scaled embeddings; untied). Left: collect; add IWSLT14 de-en rows (data from HF `may-ohta/iwslt14`, staged to the cluster); COMET on the saved `test.hyp` files; install time and GPU-hours for the time comparison |
| #398 | **P2** | Comparison study: wire the results into the paper | **lib** | Open — `tools/compute.py` from `results/raw/` to `results/results.json`, macros and tables through reportkit's `gen`, a claim registered for every comparative, and the `PYTHONHASHSEED` determinism test |
| #399 | **P2** | Comparison study: write the paper | **lib** | Open — one section per research question, review build, 8 pages, anonymized. Aim Dec 18 |
| #400 | **P2** | Comparison study, RQ1: Joey NMT's README Colab path | **lib** | Open — its notebook's `datasets` and `trust_remote_code` step. The documented tutorial on Python 3.10 to 3.14 and the release-day control are done |
| #401 | **P2** | Comparison study, RQ2: which concepts the course notebooks write out | **lib** | Open — 23 concepts are measured in each tool's source; not yet which of them CS 479's notebooks implement inline, such as A8's length cap and tutorial 8's beam search |
| #417 | **P2** | `merge_check.sh`: run the notebooks' install checks in parallel | **hyg** | Half done — Eric, Dec 4: landing takes too long. Now four at once, 1.7x faster on three notebooks; side by side each runs 1.6x slower, so something is shared (see below) |
| #413 | **P3** | Put the small end's second seed into `reports/a8-benchmark.md` | **L8c** | Open — **runs done Dec 4** (array 16063069) and answered to Cowork: at 25,000 pairs the 56M model is below the 11.7M one in both seeds (−0.65, −1.14), at 50,000 the gap flips sign (−0.61, +0.55). The report still quotes seed 1 alone and calls both "no better". Add the four records (`torchlingo-private/data/curve-results/.../work-*-scaled-s2/`) through `collect_benchmark.py` and the renderer, with a seed column, and restate the crossover paragraph |
| #291 | **P3** | NLLB plumbing through the accessory | **lib** | Open — A12's cell 21 reloads NLLB and decodes greedily by hand where `load_nllb` does it |
| #293 | **P3** | Should tutorials 1 to 8 have stopping cells? | **hyg** | Open — none has a prediction, decision or TODO. Eric decides; candidates from the review: tutorial 1's ids, tutorial 2's ship decision, tutorial 3's rebuild prediction, tutorial 4's alignment accuracy, tutorial 6's which check catches the broken corpus |
| #294 | **P3** | Small duplications across notebooks | **lib** | Open — the tiny phrase model in Lecture 7 and tutorials 3 and 8; per-head capture in 8b and input hooks in 8c (F10); tutorial 7 rebuilds a model by hand where `load_model` works; tutorial 6 repeats one `train_model` call four times. The rest of `NOTEBOOK_LIBRARY_REVIEW.md`, F10 to F17, is here too |
| #82 | **P3** | Add an on-target language check to `torchlingo.diagnostics` | **lib** | Open |
| #167 | **P3** | Prune merged branches and stale worktrees | **hyg** | **Left:** `myles_testing` (ask Myles), `coulson`, and four local branches whose commits are not in `main` |
| #132 | **P3** | Quick Start has no notebook, and its badge opens a different one | **lib** | Open — **was only ever in the session mirror** |
| #149 | **P3** | `collect_benchmark.py` silently drops a run file it cannot find | **lib** | Open — it wrote a 2-run report over a 21-run source |
| #108 | **P3** | Nothing releases the device allocator's cache | **lib** | Open — **demoted**: length, not cache, is the driver |
| #9 | **P3** | `pre-commit install` (still not installed) | **hyg** | Open |
| #15 | **P3** | Migrate history-blind `DummyTransformer` tests | **lib** | Open |
| #303 | **P3** | One decoder contract, run against both decoders | **lib** | Open — planned Aug 26 and never built: lift the fixtures and invariants of `tests/test_decoding_equivalence.py` into a `DecoderContractTests` mixin with the decode function supplied per subclass (`ReferenceBeamTests`, `BatchedBeamTests`), so a new decoder inherits the whole suite and a failure names the implementation |
| #22 | **P3** | `examples/` and `scripts/` are outside the lint gate | **hyg** | Open — **`scripts/notebook_meta.py` is now library code living there** |
| #36 | **P3** | CI actions pinned to a deprecated Node runtime | **hyg** | Open |
| #44 | **P3** | Gate the sdist on "no Git LFS pointer shipped" | **hyg** | Open |
| #51 | **P3** | The docs gate reports but does not block | **hyg** | Open — repo settings |
| #52 | **P3** | Try Moore (2002) if more of the corpus is wanted | **lib** | Open |
| #66 | **P3** | Adopt `nltk.translate.gale_church`; split #29 into two jobs | **L5** | Open |
| #68 | **P3** | Cite `torcheck` as prior art in the diagnostics docs | **lib** | Open |
| #71 | **P3** | Decide whether to report the Joey NMT breakage upstream | **lib** | Open — Eric's call; three faults now, measured by the comparison study (details) |
| #404 | **P3** | One command for a notes-only pull request | **hyg** | Open — on Nov 30 the same seven steps were typed by hand six times: branch from a fresh `main`, edit, `preflight.sh --notes`, commit, push, `gh pr create`, then `land_pr.sh N --admin` after looking up N by branch. Extend `land_pr.sh` (say `--open-notes BRANCH TITLE`, refusing any diff outside `notes/`) rather than a new script |
| #402 | **P3** | The comparison study's RQ3 runs leave `checkpoints/model_best.pt` behind | **lib** | Open — its TorchLingo runs call `train_model` with a validation loader and no `save_dir`, which writes `./checkpoints/` (Task #331); pass `save_dir` into each run's work directory |
| #74 | **P3** | Diagnose the 93 docs warnings | **hyg** | Open — **the anchor half shipped** in PR #51 |
| #81 | **P3** | Fail the build on hand-typed generated numbers | **hyg** | Open |
| #254 | **P3** | One way to wait for a GitHub run, shared by the scripts | **hyg** | Open — `promote_course.sh` and `land_pr.sh` each carry a loop, and four more were typed on Oct 16–17. Dec 4 added a case: a run that never starts (Eric: file it, P3) |
| #255 | **P3** | `student_path.sh --at COMMIT`: run a notebook as it was | **hyg** | Open — showing a fix fails before and passes after took three hand extractions on Oct 16 |
| #256 | **P3** | Check `TASKS.md` itself: duplicate entries, rows without bodies, empty sections | **hyg** | Open — the Oct 17 clean-up was mostly mechanical |
| #89 | **P3** | Fail the docs build when a page is off-nav | **hyg** | Open |
| #91 | **P3** | `metric_comparison.json` records no BLEU signature | **lib** | Open — nothing blocks it |
| #249 | **P3** | Roadmap gap: what to do when training goes wrong | **lib** | Open — `concepts/training.md` has the loop, not batch size against learning rate or overfitting on a small corpus |
| #250 | **P3** | Roadmap gap: model size against latency | **lib** | Open — what a student meets when a Colab session is slow |
| #251 | **P3** | Roadmap gap: teach the training-budget episode | **lib** | Open — "which lever are you pulling?", from `reports/training-budget.md`. Unblocked Dec 4: rerun with the embedding fix, budget beats data by 3x, not 7x, and the data's gain is now significant (+1.53 BLEU), so teach "both levers move it; one more" rather than "data did nothing" |
| #415 | **P3** | The cosine schedule spans `--epochs`, not the step budget | **lib** | Open — found Dec 4. `train_model` sets the cosine's length to `num_epochs * len(train_loader)`, but the learning curve passes `--epochs 400` with a 100,000-step budget, so at 100,000 pairs the cosine spans about 625,000 steps and the rate has barely decayed when the budget stops the run; at 25,000 pairs, about 156,000. Every curve point trained on a schedule that depends on corpus size, which `reports/a8-benchmark.md` does not say. Decide: cap `total_steps` at `cfg.num_steps` in `train_model` (a library change, so held for the term boundary like Tasks #327 to #336), and say it in the report either way |
| #337 | **P3** | Colab plumbing in `colab.py` alone | **lib** | Open — review R1. `is_colab`, `mount_drive` and `default_checkpoint_dir` live in `training_checkpoint.py`, whose example still shows them. Cost S. **Students now: no behavior change**; the old import path is re-exported for a term, and no notebook imports these names. To discuss with Eric |
| #340 | **P3** | Runnable Examples on the 15 names notebooks call most | **lib** | Open — review R13 part 2. None of `train_model` (9 notebooks), `SimpleTransformer` (8), `NMTDataset`, `SentencePieceVocab`, `collate_fn` (6 each), `translate_batch`, the reference `beam_search_decode`, `SimpleVocab`, `SimpleSeq2SeqLSTM`, `load_checkpoint`, `TrainResult`, or the harness's `NLLBTranslator`, `nllb_codes`, `load_nllb` and `fine_tune` has an Examples section. Follow `translate_to_file`'s tiny `SimpleVocab` and `SimpleTransformer` pattern. Cost M. **Students now: no behavior change**; docstrings only |
| #281 | **P4** | No assignment notebook leaves a lesson to a tutorial: A7 to A11 | **L7** | Open — Eric, Oct 25: tutorials carry no points, so students pressed for time skip them, and the assignment notebooks are load-bearing; Oct 26: tutorials are required reading, with the assignment notebooks as the safety net. Done Oct 25 for A12 to A14, the assignments still to come: A12 relies on no tutorial; A13 and A14 gained a sentence each on beam search and chrF (PR #345). A7 to A11 have run; audit them for the next offering, against the proposals Eric agreed Oct 26 in `torchlingo-private/notes/course/NEXT-OFFERING.md`, "Tutorials into assignments" (fold Tutorial 3 into A8, Tutorial 2 into A6, Tutorial 9 into A14's stretch; merge Tutorials 7 and 8; retire 5; keep 1, 4 and 6). Cowork judged those from the roadmap's notebook entries, so check each against the notebooks themselves |
| #292 | **P4** | Decisions and named ingredients in the lectures already run | **L5** | Open — stopping cells: Lecture 5 (predict *c*), A8 (predict the duplicate share, then print the most repeated), A9's Part B (the choice its markdown promises), A11 (will COMET confirm A9's BLEU verdict?); name gradient clipping, dropout and the learning rate in Lectures 7, 8a and 9; and Lecture 8c's student code is tensor plumbing, where a `which_head` exercise would be about translation |
| #247 | **P4** | The A8 kickoff's cap and dedupe become the student's | **L8a** | Open — the roadmap's one notebook rated **high** |
| #248 | **P4** | Does "about 35 epochs" hold for a student with 30K pairs? | **L8a** | Open — **measured Dec 4**: A8's recipe (words, 56M at this vocabulary 76.7M, scaled) on 30,000 pairs stopped itself at epoch 30 of 35, best epoch 23, BLEU 8.96 (`torchlingo-private/data/lecture05-claims/a8-recipe-30000/result.json`; at 10,000 pairs, best epoch 32). So 35 epochs are enough. Left: write it into `notes/reports/` and have the next A8 handout follow it |
| #170 | **P4** | Mixed precision for A9's runs, if a Colab GPU shows it pays | **L9** | Open — on a T4, measured Dec 4 and 7: about 3x faster, and the notebooks and `setup()` advise it there; on an L4, measured Dec 7, about 2x; left, an A100 and G4, which Colab lets Eric select but has not allocated, and a full run in float16 (see below) |
| #304 | **P4** | A12's question 3 answerable without opening `nearest-10.tsv` | **L12** | Open — Coulson, Oct 30: the file is hard to read. Its rows are aligned (checked Nov 3), but it is long format, ten rows per test sentence, pandas quotes any field with a quote, tab or line break, and `read_lines` keeps line-break characters such as U+2028 inside a sentence, which a viewer shows as new rows. Add a cell that prints the sentences the nearest examples changed, each with its reference, both translations and its ten examples. No change this term (Eric, Nov 3) |
| #305 | **P4** | A12's question 7 judgeable by a student who does not speak the language | **L12** | Open — Coulson, Oct 30: a student cannot tell whether a pronoun or term was settled in a language they do not read. Give it what A13's question 6 has (Google Translate's English of each output), or mark which words of the reference each of `hyp_5`, `hyp_placebo` and `hyp_before` shares. The question's wording on the Learning Suite page is Cowork's. No change this term (Eric, Nov 3) |
| #306 | **P4** | A13 runs for a student whose A9 left no `a9-settings.json` or `best-a9/` | **L13** | Open — Coulson, Oct 30: students may hold only `spm.*`, `test.src`, `test.tgt`, `test.tsv` and `test-a9.hyp`. The A9 notebook served from Oct 7 writes every file A13's `course_dir` needs, so this hits copies older than that or A9 done outside the notebook. Let the student type `no_spaces` and `max_decode_length` from their A9 write-up, as A13 already allows for the epoch count, and decide what A13 compares against with no `best-a9/` (greedy `test-a9.hyp` only, no beam row). Better still, A9's notebook says in its markdown that A13 and A14 read these files. Task #308 is the general fix; this is its first case. No change this term (Eric, Nov 3) |
| #309 | **P4** | A13's notebook times each stage, as A14's does | **L13** | Open — Eric, Nov 5: per-stage times plan the next offering. `colab.StageTimes` does it: a line in the setup cell, a `with times.stage(...)` around the reverse training, the back-translation, the retraining and the scoring, and the table in the last cell. This term A13's page asks for the times by hand, optional, so no change until A13 is over |
| #307 | **P4** | A13's monolingual text: a public set by default, the Church TM optional | **L13** | Open — Coulson, Oct 30: asking students to rerun A4 and A5's extraction for left-out segments needs foresight the earlier assignments did not give; a public set (OPUS, MADLAD-400) for everyone also prepares them for the Final Project's data. The notebook already accepts public text alone; reorder Step 1's markdown and keep the domain warning. Alternatively A5 saves the segments it leaves out. The Learning Suite page follows (Cowork). No change this term (Eric, Nov 3) |
| #308 | **P4** | One course file on Drive that every notebook reads and adds to | **L8a** | Open — Eric, Nov 3: a `.json` or `.yaml` shared by all notebooks, where students' paths, files and parameters carry across every stage. Proposed: `MyDrive/CS479/cs479.json` through the existing `torchlingo.colab.Notes`, JSON since `Notes` writes it and students set values in a cell, not by hand. It holds the language and its NLLB code, `no_spaces`, data paths, A9's `max_decode_length` and epochs, and each stage's model folder; each notebook writes what it settles (A8 the language and split, A9 the tokenizer settings, A13 the reverse model) and reads the file first, stopping with a cell to type a missing value rather than crashing. Replaces each notebook re-asking `LANGUAGE` and A13's reliance on `a9-settings.json` (Task #306). JSON or YAML is Eric's call |
| #169 | **P4** | Wrap the plumbing, keep the lesson inline, in every notebook | **hyg** | **Open** — 0.2.8's `course_dir`, `load_model` and the `translate_to_file` decodes moved A9, A11, A12, A13, 8a, 8b, 8c, Lecture 7 and tutorial 5; left: an LLM helper, once a second notebook prompts an LLM (Eric, Oct 19: later lectures "almost certainly" will, to be confirmed against the roadmap; an open question there). A12's loader stays in its notebook's `# Setup:` cell: it reads exactly two named files, and serves one notebook (Eric, Oct 19). 0.2.9's `load_model(config=)`, `comet_score`, `paired_bootstrap`, `format_scores`, `Notes` and `save_rerun` moved A12, A13 and A14 (PR #353), and PR #394's `load_baseline`, `read_lines` and `comet_score_records` moved most of the rest; still by hand: A10's COMET scoring, since it installs no TorchLingo, and the model rebuilds in A8 and A9's Part B, all of which have run. Task #291 is the next piece |
| #48 | **P4** | Audit pedagogical value; write down sequencing and outcomes | **hyg** | In progress — the outcomes are Eric's now, every lecture's `can` row matching its page (Nov 25), and `notebook_meta.py --check` holds the notebooks' quotes to them; what remains is whether Joey NMT belongs in the syllabus (details) |
| #8 | **P4** | Verify Eole claims before syllabus use | **lib** | Open |
| #271 | **P4** | An A15 notebook: speech to speech around the student's own MT | **L15** | Open — A15 is dropped this term, folded into the Final Project as a Path B example; its page is kept for next year (Eric, Oct 22). The arc plan's A15: the student's best of A8, A9 or A13 in the middle, Whisper for speech recognition and MMS for synthesis where Azure falls short, word error rate on the 10 sentences, and one sentence traced through all three stages |
| #101 | **P4** | Give the tutorials stable unique names | **hyg** | Open — at a semester boundary, not mid-course |
| #327 | **P4** | Delete the 23 `Config` fields that change nothing | **lib** | Open — review R8 (`notes/reports/architecture-review.md`). `Config(grad_clip=0.5)` or `Config(beam_size=10)` is accepted and ignored. Delete rather than wire, so a stale setting raises `TypeError`; `train_model` then takes `cfg.device`. Cost M. **Students now: changes behavior, outside the notebooks.** No notebook's `Config(...)` sets any of the 23 (checked Nov 14), and `cfg.device`'s default is the device `train_model` picks today; but a Final Project's own `Config(grad_clip=...)` would start raising `TypeError`. **Held for the term boundary** (Eric, Nov 14), so no Final Project breaks mid-stream. To discuss with Eric |
| #395 | **P4** | Make `embedding_init="scaled"` the default | **lib** | Open — after the Final Projects are in (Eric, Nov 30: opt-in until then, so no project's compared runs are split by a silent change). Flip the default in `Config`, swap the two `EmbeddingInitLearnsWordOrder` expectations' framing, update `docs/docs/concepts/models.md` and the CHANGELOG. The pretrained checkpoint, the course notebooks that train, the examples and `train_example_model.py` already pass it explicitly (Task #405), and so do tutorials 3, 6 and 8 (Dec 1), so the flip changes no course or tutorial output. Measured in `notes/reports/embedding-init.md` |
| #333 | **P4** | `Config` as a dataclass, one line per setting | **lib** | Open — review R9, after Task #327. `config.py` is 3,448 lines saying each setting three times, and its module constants do not feed the defaults as its docstrings say. Cost M. **Students now: no intended change, but a regression risk on every notebook**, since each builds a `Config`. No notebook reads a module constant (checked Nov 14). **Held for the term boundary** (Eric, Nov 14), so no Final Project breaks mid-stream. To discuss with Eric |
| #334 | **P4** | A `train_model` that reads top to bottom | **lib** | Open — review R3. 582 lines; the validation loop is written twice, the best-model dict four times, and patience counts in two places. Extract `_validate` and `_model_state`; keep the loops inline. Cost M. **Students now: no intended change, but a regression risk on every training run.** Counting patience in one place changes early stopping only when `val_interval` is set, which no notebook does (checked Nov 14). **Held for the term boundary** (Eric, Nov 14), so no Final Project breaks mid-stream. To discuss with Eric |
| #335 | **P4** | Two `Protocol`s for the model contracts | **lib** | Open — review R11. Decoding tests models five different ways; write `EncoderDecoder` and `RecurrentEncoderDecoder` once and use one `_model_kind` helper. Cost M. **Students now: no intended change**; error messages differ, and a student's own LSTM exposing only the four modules would stop decoding. Regression risk on every decode, guarded by the equivalence suite. **Held for the term boundary** (Eric, Nov 14), so no Final Project breaks mid-stream. To discuss with Eric |
| #331 | **P4** | `train_model` saves only where `save_dir` says | **lib** | Open — review R6. With a `val_loader` and no `save_dir` it silently writes `./checkpoints/model_best.pt` while `TrainResult.best_checkpoint` stays `None`; tutorials 4 and 6 take that path. Cost S. **Students now: changes behavior, outside the course notebooks.** Every course notebook that passes a `val_loader` also passes `save_dir` (A8, A9, A13), so none changes; tutorials 4 and 6 stop writing the stray file, and a Final Project that found and used `./checkpoints/model_best.pt` would lose it. **Held for the term boundary** (Eric, Nov 14), so no Final Project breaks mid-stream. To discuss with Eric |
| #336 | **P4** | Cut the public API nothing on a student's path reaches | **lib** | Open — review R12: five dead names, the multilingual pipeline, the config-file pipelines, MeCab and Jieba out of "Most Used", and `evaluate_model` made the one scoring call or cut. Two or three PRs by group. Cost M. **Students now: changes behavior, outside the notebooks.** No notebook uses any of these names (checked Nov 14), but a Final Project calling `split_data`, `evaluate_model`, the multilingual helpers, `MeCabVocab` or `JiebaVocab` would get an `ImportError`. **Held for the term boundary** (Eric, Nov 14), so no Final Project breaks mid-stream. To discuss with Eric |
| #418 | **P4** | Decide whether to build the multilingual framework | **lib** | Open — Eric, Dec 7: keep the design plan where we can consider it. `notes/MULTILINGUAL_DESIGN.md` has it, with what is already built: Phases 1 and 2 nearly all are; Phase 3 (a language registry, a vocabulary wrapper, a multilingual dataset, `translate_multilingual`) is not. **Decide with Task #336**, which would cut the multilingual pipeline instead. Done when Eric has chosen one: if build, Phase 3 becomes its own tasks; if not, delete the plan |

## Task details

### #417 Run the notebooks' install checks in parallel

`scripts/merge_check.sh` runs `student_path.sh --colab --install-only` on each notebook a PR
changes, and on up to six that import changed library code. On Dec 4 PR #446 checked ten, about
six minutes in all, and every `land_pr.sh` waits for it.

**Half done, Dec 4.** The checks now run side by side, four at once (`MERGE_CHECK_JOBS`), each
from its own export of the merged commit; a failure still names its notebook and log, and ends
`STUDENT-FAIL`. On PR #449's three notebooks the checks took 82 s against 138 s one after
another, 1.7x. Not the hoped-for 3x: side by side each check ran about 1.6x slower (A13's 54 s
became 73 s), so they contend for something. Not CPU threads: capping each job at four of the
Mac's sixteen cores changed nothing (80 s). Left: find what they share (likely disk, as each
copies PyTorch into a fresh environment, or the two COMET notebooks loading the same 2 GB
model), and fix it if cheap. **Done when** ten install checks finish in about the time of two
or three in series.

Not in scope, and Eric's call if it is wanted: letting `promote_course.sh` skip waiting on
`main`'s full CI for a PR that changes only notebook markdown. That relaxes the gate that keeps
`course` from moving to a red commit; it waited about five minutes a promotion on Dec 4.

### #396 Comparison study, RQ3: the decision, and what the results say

Talked through with Eric on Dec 4; **he takes the decision next session.** RQ3 trains a small
model on a toy reversal task, once healthy and once with each of five planted failures, and
classifies each tool's response: stops, warns or silent, and whether the message names the cause.
Results in `torchlingo-private/papers/teaching-nlp-2027/results/raw/rq3_failures.json`:

| scenario | TorchLingo as shipped | TorchLingo, scaled | Joey NMT |
|---|---|---|---|
| healthy (the control) | silent, 4.09 | silent, 56.54 | silent, 84.84 |
| source and target misaligned | silent, 0.0 | silent, 0.0 | silent, 0.0 |
| test sentences in the training data | silent, 6.21 | silent, 69.58 | warns, names the cause, 94.53 |
| learning rate far too high | silent, ~0 | silent, ~0 | stops: "OverflowError: math range error" |
| source and target files differ in length | stops, names the cause | stops, names the cause | stops: bare `AssertionError` |
| empty target lines | silent, 3.65 | silent, 53.91 | stops: bare `ValueError` |

What it says:

- Joey NMT stops on three of the five failures, TorchLingo on one. Joey names the cause only for
  contamination, and that one is a warning, not a stop.
- TorchLingo's one stop gives the most useful message in the table: both files and their line counts.
- Neither tool notices misaligned data, the failure a student is least likely to spot alone.

**The decision: which TorchLingo the paper reports.** The fix changes no response label; it
changes BLEU, which is how a reader tells a failure from a success. As shipped, the healthy
control (4.09) scores about what the broken runs do (6.21, 3.65), so the table cannot show
anything going wrong. Scaled, failures stand out: misalignment 0 against a control of 56.54, and
contamination's 69.58 is suspiciously high.

**Recommended:** report scaled as the paper's TorchLingo, stated as `embedding_init="scaled"`,
an option available now and the default after the term. Put the as-shipped column in an appendix
with one sentence: this experiment's healthy control is what found the embedding defect. The
alternatives are as shipped alone (true to today's default, unreadable table) or both side by side.

Caveats for the write-up:

- **Joey's control:** 89.4 in RQ1's earlier run, 84.84 now on newer packages. Quote today's runs,
  which come from the same environment as everything else.
- **PR #429's 77.3:** its scaled control came from a lost run and does not reproduce (56.54
  today). Use 56.54, or run several seeds and report the spread.

**Done when** Eric has chosen and the RQ3 section is written (Task #399).

### #108 Nothing releases the device allocator's cache

The one genuine absence rather than an unused flag: there is no `empty_cache()` call
anywhere in `src/torchlingo/`. On CUDA that is usually harmless. On Metal it is not,
because the memory is the machine's, and a spike is held against everything else running.

- Smallest useful version: release at each epoch boundary, on whichever backend is
  active, with a comment saying why. Epoch granularity is far too coarse to cost
  throughput.
- Bigger and not obviously right: cap a batch by total tokens rather than sentence count,
  which bounds the worst case instead of releasing after it. Real MT toolkits do this, but
  it changes what `batch_size` means and a teaching library should not do that lightly.

### #167 Prune merged branches and stale worktrees

Merged PRs keep their branches, deliberately: `CLAUDE.md` prefers merging without
`--delete-branch` while the PR self-closing mechanism is unexplained. So they accumulate — 2026-09-28
alone left fifteen on `origin` — along with scratch `git worktree`s pointing at merged branches
(`git worktree list` shows them; three were made that day for parallel PRs).

Both are deletions, so **ask Eric first**. Worktrees: `git worktree remove`. Branches: only those
whose PR is MERGED, checked per branch, never by pattern. **Done when** `git worktree list` shows
only the main checkout and no merged PR's branch remains on `origin`.

**The check, per branch:** PR MERGED *and* branch tip equal to the commit that PR merged, so
nothing pushed after a merge is lost. Record each deleted name and commit first
(`.git/deleted-branches-*.txt`), so any can be restored with `git branch <name> <commit>`.

**Left, deliberately:**

- `myles_testing` passes both checks but is Myles's, so ask him.
- `coulson` (on `origin`) has no PR.
- Four local branches have commits whose content is not in `main` and no PR:
  `docs/evaluation-tutorial`, `feat/signatures-for-chrf-and-ter`, `feat/split-lectures-8a-8b`,
  `notes/crash-audit-tasks`. Each was probably superseded, but that has to be read, not assumed.
- The `backup/...` branch is a backup; keep it.

The `pr/*` refs in `git branch -r` are GitHub's read-only pull-request refs fetched by this
clone's config, not branches; leave them.

### #170 Mixed precision for A9's runs, if a Colab GPU shows it pays

`train_model(..., use_amp=True)` runs most of the arithmetic in 16-bit, which on an A100 or L4
usually trains faster and in less memory. The 8a kickoff trains its 56.4M model in 32-bit, and
**the speed-up has never been measured here** for that model.

**Corrected 2026-09-29: it does not need 0.2.4.** It was parked on the next release because
0.2.3 does not save the mixed-precision loss scale in a checkpoint, so a resumed run would lose
it. But `use_amp` chooses **bfloat16** on any GPU that supports it and then uses no loss scaler
at all (checked in the released 0.2.3, not only on `main`). A100, L4 and G4 all support
bfloat16, so on every GPU the kickoff allows there is no scale to lose.

**Dec 4: the T4 is in.** Colab has offered only T4s since mid-November, and A7, A8, A9 and A14
now tell students to keep going on one, with `use_amp=True` (Eric). A T4 has no native
bfloat16, and `torch.cuda.is_bf16_supported()` said yes there anyway, so until Dec 4 `use_amp`
ran emulated bfloat16 on a T4 and gained nothing; it now runs float16 with the loss scaler, which
checkpoints have saved since 0.2.4. **Measured on a Colab T4 the same day**
(`notes/reports/colab-t4.md`, batch 64, worst-case lengths): A8's model 955 → 333 ms a batch and
9.75 → 7.86 GiB; A9's 1,223 → 401 ms and 8.46 → 5.76 GiB. About 3x, so A9's and A8's advice
stands. Not yet measured: the A100 (bfloat16) gain, and a full A8 run in float16 to convergence
(no NaN), which the 20-batch probe does not show.

**Dec 7: Eric asked for the other GPUs. The L4 is measured (same report); the A100 and G4 are
not.** The purchase of 100 compute units made the L4, A100 and G4 selectable (not the H100), but
each request waits at "Allocating runtime" for minutes, and Colab may substitute: the L4 came from
a request for an A100. The units expire 90 days after purchase, about Mar 7, 2027, so try again
before then, at a quieter hour: `torchlingo-a100-retry-2026-12-07.ipynb` and
`torchlingo-g4-probe-2026-12-07.ipynb` in Eric's Drive hold the cell, which runs
`scripts/colab_t4_probe.py` and then releases the GPU. Add the output to `other_gpus` in
`colab-t4.json`, which renders its section. Cowork's "Which GPU to Use" page and Lecture 3 have
cells waiting for the G4, and for the A100 with `use_amp`.

**Relabelled from L8a to L9.** Changing the kickoff the night before Lecture 8a would reach every
student through the badge untested on a GPU. And bfloat16 shifts the numbers slightly, so A8 and
A9 should use the same setting, and A9 is where students retrain anyway.

**Done when** someone has timed `use_amp=True` against 32-bit for the 56.4M model on a Colab
A100 (the T4 is done) (a few batches at worst-case length, as `scripts/colab_memory_probe.py` does for
memory), and the notebooks' advice and `NEXT-OFFERING.md`'s "on by default" for next fall match
what it shows.

### #169 Wrap the plumbing, keep the lesson inline, in every notebook

Eric, 2026-09-28: large code cells lose a new student. The rule is in `CLAUDE.md`: code a student
learns nothing from reading belongs in the library; code that *is* the lesson stays written out.

On 2026-10-14 every code cell of 25 lines or more was reviewed (38 cells, 16 notebooks), and
three helpers came out of it in 0.2.8: `course_dir` (find the course folder on Drive and name
every missing file at once), `load_model` (rebuild a model and its vocabularies from one file)
and `translate_to_file` in place of hand-written decode loops. A9, A11, A12, A13, 8a, 8b, 8c,
Lecture 7 and tutorial 5 use them. The long cells that remain are lessons (tutorial 8's beam
search, 8b's attention), data fixtures, or marked `# Setup:` cells serving one notebook, which
the rule allows. `load_baseline` (PR #394) later took A13's and A14's reloading, and passes
`load_model` a `Config` for A9 models saved before checkpoints described themselves.

**Left:**

- **An LLM translate helper**, only if a second notebook comes to prompt an LLM. Until then,
  A12's prompting code serves one notebook and stays where it is. Eric, Oct 19: lectures after
  12 "almost certainly" will, to be confirmed against the roadmap's scope notes (an open question
  there); the one case so far is A11's extra credit, which runs outside the notebook.

**Done when** no notebook carries plumbing a library helper covers.

### #132 Quick Start has no notebook, and its badge opens a different one

`docs/docs/getting-started/quickstart.md` carries a Colab badge, and the badge opens
`tutorials/03-train-tiny-model.ipynb` — a different document from the one the reader is on.

So the page a newcomer is pointed at first has no runnable form of its own, and the button
that looks like "run this" runs something else. Whichever way it is fixed — give Quick Start
its own notebook, or change the badge to say what it opens — the present state is the one that
misleads.

**Recovered from the session task list on 2026-09-27**, where it had been living *only*. It was
found by checking, before deleting the session's copy, that each task existed here too — and
this one did not. Four of the five checked out; this is why the check was worth running.

The general lesson is worth more than the task: the session list is a mirror, and a mirror that
holds something the original does not is not a mirror. Anything created there has to be written
here before the session ends.

### #149 `collect_benchmark.py` silently drops a run file it cannot find

`rows = [run_record(p) for p in args.runs if p.exists()]`. A path that does not exist is
filtered out without a word, and the script then reports how many runs it *did* write — which
reads like success.

**It happened on 2026-09-26 and wrote a two-run report over a twenty-one-run source.** The cause
was `zsh` not word-splitting an unquoted `$RUNS`, so all 21 paths arrived as one long
nonexistent path. The report regenerated cleanly, with a correct-looking table, from two runs.

Caught only because the summary it prints listed two rows where twenty-three were expected. A
reader who trusted the file would have published a curve with the entire sweep missing.

**Fix:** fail on a named path that does not exist, and say which. `--runs` names files
explicitly, so a missing one is always a mistake rather than an absence to tolerate. This is the
same shape as #137, which was fixed an hour earlier in the other script: a filter that should
have been an error.

Worth checking `scripts/collect_ladder.py` for the same pattern while in there.

### #22 `examples/` and `scripts/` are outside the lint gate

CI runs `ruff check src tests` and `ruff format --check src tests`. Both other source trees are
ungated, and `scripts/generate_sentencepiece_models.py` fails three rules on unmodified `main`:
`EXE001` (shebang, no exec bit), `I001` (unsorted imports), `BLE001` (blind `except Exception`).

**What changed the priority**, 2026-09-27: `scripts/notebook_meta.py` is now ~900 lines, carries
77 tests, and gates the roadmap's generated map in CI. It is library code that happens to live in
`scripts/`, and it is the one file here whose breakage would be least visible — a formatting drift
in it is exactly what silently defeated a mutation test earlier today.

`examples/` is worse: `ruff check examples` found 32 errors across five files (unsorted and
unused imports, `f`-strings without placeholders, `typing.List`, a blind `except Exception`), and
**these are the code students are most likely to copy**. The 2026-10-16 scripts
(`student_path.sh`'s Python, `land_pr.sh`) were checked by hand on the way in, which is what stops
happening once whoever does it moves on. (This entry was filed twice; merged on 2026-10-17.)

**Done when** the scope in CI and `preflight.sh` is `src tests examples scripts`. Fix is widening
those lines and clearing the violations. Keep it as its own PR, so pre-existing fixes are not
buried inside a feature diff.

### #101 Give the tutorials stable unique names

**Still a semester boundary, and the metadata namespace (PR #113) is why it can wait rather than
why it can be skipped.** `serves_lectures` already carries what a filename could not — tutorial 1
naming two lectures, tutorial 4 naming one while containing another's material — so the renaming
question is now purely about *links*, not about expressing the mapping.

Decks cite filenames and Colab badges embed paths, so a rename mid-semester breaks a link a
student is holding. Cowork asked to be told before any rename.

## What the roadmap needs from this side

### #247 Next offering: the A8 kickoff's cap and dedupe become the student's

The roadmap's "Where the line is crossed": `lecture-08a-a8-kickoff` is the one notebook rated
**high**, since it performs the cap, the dedupe, the split and the verification that the A8
slide on AI use calls the student's, and the student edits two file names. It was deliberate,
since the run has to be going when class ends, and A8 has run for this term. **Done when**, for
the next offering, the cap and the source-side dedupe are the student's functions, checked on
known cases and then by `check_contamination`; the split, model and training call stay given;
and a prediction of ln V and the first logged loss stops the run before training. After the
term: changing it now would reach no student and risk the notebook A9 and A13 read from.

### #248 Does "about 35 epochs" hold for a student with 30K pairs?

An open question in the roadmap. The 30-epoch convergence was measured at 100K pairs with a
subword vocabulary; A8 uses words, and low-resource students have far fewer pairs. The A8
instruction's escape hatch ("keep going while validation loss falls") covers a student who
reads it. **Done when** a run at 30K pairs, word vocabulary, A8's 56.4M configuration, has a
measured convergence epoch in `notes/reports/`, and the next A8 handout's guidance follows it.
Needs the A5 audit's count of students well below 100K to say whether it matters.

### #249 Roadmap gap: what to do when training goes wrong

The roadmap's first gap. `concepts/training.md` covers the loop, optimizers, schedulers,
clipping and early stopping, but not what a student does when training goes wrong: batch size
against learning rate, or what overfitting looks like on a small corpus. **Done when** the page
covers both, with a measured example from this repository's corpus rather than a described one
(documentation that executes), linked from tutorial 6's lookup table.

### #250 Roadmap gap: model size against latency

The roadmap's third gap. `concepts/decoding.md` explains beam search's cost and why a GPU at
batch size 1 is mostly overhead; nothing covers model size against latency, which is what a
student meets when a Colab session is slow. **Done when** `concepts/decoding.md` or a new
section of it carries a generated table (decode time per sentence against parameter count, on
CPU and on one GPU), produced by a script into `docs/docs/_generated/`, not typed.
`scripts/bench_decode.py` is the place to start, not a new script.

### #251 Roadmap gap: teach the training-budget episode

The roadmap's second gap. "How much data is enough" is open in general, but the material has a
measured answer to a better question, *which lever are you actually pulling?*: at this scale
training longer helped and more data did not, and the first attempt to answer it was wrong in a
way only a control run caught (`notes/reports/training-budget.md`). The roadmap says the episode
is worth teaching directly. **Done when** a docs page (or a section of `concepts/training.md`,
beside #249) tells it to students, with the report's numbers included from its JSON, not typed.

## Evaluation / tooling

**#8 Verify Eole claims hands-on before syllabus use**
Specifically: COMET/MetricX integration in the training loop, and 7B-13B finetuning on a
single 24GB GPU. Both are from Eole's README, not from running it.
- Needs a separate venv: Eole requires Python >= 3.11 and torch >= 2.10, **< 2.13**.
  This repo's `.venv` has torch 2.13.0.

**#9 Run `pre-commit install`**
`.pre-commit-config.yaml` exists in the repo but hooks are not installed in this clone.

**#91 `metric_comparison.json` records no BLEU signature**

`docs/docs/_generated/metric_comparison.json` on the PR #58 branch ends with
`"bleu_signature": "not recorded"`, because `scripts/compare_metrics.py` was written
before PR #55 gave `compute_bleu` a `.signature`. The generated page therefore publishes
scores with no record of how they were produced, which is the exact thing #70 exists to
prevent, in the one place that is *generated* and so should have been easiest to get
right.

- Once #55 and #58 are both in, teach `compare_metrics.py` to read `.signature` and
  regenerate both the JSON and the markdown.
- Related to #85: chrF and TER have no signature to record yet, so this lands properly
  only after that one.

**#82 Add an on-target language check to `torchlingo.diagnostics`**
Borrowed from mtsurvey, which reports an on-target rate using GlotLID: the share of
hypotheses actually written in the target language. It catches a failure BLEU hides
badly, because a model that copies the source scores non-zero against a related-language
reference and looks merely weak rather than broken. Fits the existing `CheckResult`
shape. The dependency is the open question: GlotLID is a FastText model download, so the
check should degrade to a clear "not installed" rather than fail.

## Possible tooling to productize

**#81 Fail the build on hand-typed generated numbers**
mtsurvey gates its write-ups on a claim checker: every quoted number must resolve to an
entry in the generating JSON, and a hand-typed constant fails CI. This repo has the
inputs for it already — `docs/docs/_generated/*.json` from `scripts/sweep_decoding.py`
and `scripts/compare_metrics.py` — but nothing enforces the link, which is how the
chrF `63.39` in #80 survived. Scope it to the generated pages first rather than all of
`docs/`.

**#254 One way to wait for a GitHub run, shared by the scripts**

On 2026-10-16 and 17, waiting on GitHub was written by hand four times: a dispatched workflow on
a branch (twice), a PR's checks, and the student-path run on `course`. `gh run watch` is not
the answer, since one network blip killed it mid-run. `promote_course.sh` and `land_pr.sh` each
carry their own loop, with slightly different rules for a failed call. The global rule on
authenticated connections asks every one of them for the same three things: an attempt cap, a
deadline, and a stop at the first authentication failure.

**`scripts/await_run.sh`**, taking a run id, a workflow and commit, or `--pr N`, that does those
three things, treats any other failed call as "not yet", prints a timestamped line per poll, and
exits with the run's conclusion. **Done when** `promote_course.sh` and `land_pr.sh` call it
instead of their own loops, and `CLAUDE.md`'s Commands list names it.

**And a run that never starts** (Dec 4). PR #449's merge returned a GitHub 502 yet merged, and
GitHub never fired the push event: `main`'s CI had no run for the merge commit, so
`promote_course.sh --await` printed "workflow tests_and_build (not started)" every 30 seconds
with nothing coming. It was noticed after about five minutes and unstuck by hand with
`gh workflow run tests_and_build.yml --ref main`. So `await_run.sh` should tell "queued" from
"absent": when no run exists for the commit a few minutes after it reached `main`, say so,
print the `gh workflow run` command that starts one (or start it, if the caller asks), and stop
waiting rather than poll to the deadline.

**#255 `student_path.sh --at COMMIT`: run a notebook as it was**

Proving the Colab check (Task #244) caught the October COMET break meant running A11 as it was at
three commits: `git show COMMIT:path > file` by hand for each, then `student_path.sh` on each
file. That recurs whenever a notebook fix needs "fails before, passes after" shown, which is how
a fix to an install cell should be verified. **Done when** `student_path.sh --at COMMIT NOTEBOOK`
extracts the notebook at that commit into the run directory and runs it, so
`--colab --install-only --at b98709c docs/docs/course/lecture-11-comet-on-a6.ipynb` reproduces
the numpy failure in one command. The install cell still installs from `course`; the header says
so, since only the notebook travels back.

**#256 Check `TASKS.md` itself: duplicate entries, rows without bodies, empty sections**

The 2026-10-17 clean-up found Task #22 filed twice, Task #79 done since Sep 27 and still listed,
two empty sections, and a paragraph splitting the label table. The first three are mechanical,
and a file whose convention is "a finished task is deleted" has nothing checking it. **A
`--check-tasks` in `notebook_meta.py`'s family, or a small `scripts/check_tasks.py`, run by
preflight**: every task number has one table row and at most one body; a body exists only with a
row; no section heading is empty; the table has no non-row line inside it. It cannot tell a done
task from an open one; that stays a reading at each baton pass. **Done when** it fails on the
file as it was at `061031f` and passes now.

## Tests

**#15 Existing `DummyTransformer` is history- and memory-blind**
`tests/test_training_inference.py:16` computes logits from a zero tensor, so its output
depends only on decoding *position*. Verified: logits are byte-identical for different
decoder histories AND for different encoder memories. The three existing beam tests
therefore cannot detect scrambled beam state or bad memory expansion.
- Mitigated by the new `tests/test_decoding_equivalence.py`, but the old tests should
  eventually migrate to the history-sensitive fixture rather than sitting alongside it.

**#36 CI actions are pinned to a deprecated Node runtime**
Every run now warns: `actions/checkout@v4`, `actions/setup-python@v5` and
`actions/download-artifact@v4` target Node 20, which GitHub deprecated, and are being
forced onto Node 24. It is a warning today and a hard failure whenever GitHub drops the
shim. Bump the action versions. Unrelated to anything in flight, and cheap.

**#44 Gate the sdist on "no Git LFS pointer shipped"**

CI checks out without LFS to keep runs light. A build that packages an LFS-tracked file in a
no-LFS checkout ships **130 bytes of pointer text under the name of a 17 MB corpus**, with
nothing complaining, and it would reach PyPI looking fine and open as garbage.

`MANIFEST.in` now excludes both files explicitly, so this is closed *by construction* rather
than *by check* — a future `recursive-include` reopens it silently. Two things that must agree
with nothing checking they do.

**Done when** a release-job step scans the built sdist and wheel for any member beginning
`version https://git-lfs` and fails on a hit. Cheap, no LFS dependency, and it catches the class
rather than today's two files.

## Docs and tutorials

**#89 Fail the docs build when a page is off-nav**

`mkdocs` reports off-nav pages at **INFO**, so `--strict` exits 0 while they sit unreachable.

**Measured 2026-09-26, after #84 was fixed: 53 pages, 8 off-nav**, and the split is the whole
design of the check — 5 are `_generated/*.md` snippets pulled in with `--8<--` includes and are
*supposed* to be off-nav, while 3 are genuine orphans: `MULTILINGUAL_ANALYSIS.md`,
`MULTILINGUAL_QUICKSTART.md`, `TESTING_GUIDE.md`.

The trap has caught five pages across two PRs, and the second was noticed only because someone
was auditing the first. That does not catch the third.

**The exception list is the whole design problem.** `_generated/*.md` are *supposed* to be
off-nav — they are snippet files pulled in with `--8<--` includes, not standalone pages — so a
naive check cries wolf on five files immediately. They must be declared deliberately.

`MULTILINGUAL_ANALYSIS.md`, `MULTILINGUAL_QUICKSTART.md` and `TESTING_GUIDE.md` are genuinely
orphaned and predate all of this; decide whether they are nav pages or should leave the docs
tree.

**Done when** every page under `docs/docs/` is either in the nav or on a declared exception
list, and the build fails when one is neither.

**#66 Adopt `nltk.translate.gale_church`; split #29 into two different jobs**

#29 conflated two goals that want different tools, and proposed hand-writing an algorithm that
is a dependency away: `nltk.translate.gale_church.align_blocks()` ships with exactly the priors
#29 specifies, including `VARIANCE_CHARACTERS=6.8`.

- **To recover the 98 talks (~13k pairs):** use Vecalign or Bertalign. Embedding-based aligners
  measurably beat length-based ones — an English–Slovak evaluation (*Scientific Reports*, 2023)
  puts both significantly ahead. Gale-Church is the wrong tool for the production job.
- **To teach alignment:** implement it, because the implementation *is* the lesson, but pin the
  output against NLTK's as a test oracle rather than shipping ours as the only word on it.

**Done when** those two are separate tasks with the right tool on each. Same split applies to
#52.

**#68 Cite `torcheck` as prior art in the diagnostics docs**

`pengyan510/torcheck` already does PyTorch sanity checking, including frozen-parameter
verification. PR #45 does not mention it, which implies more novelty than is warranted.

The framings genuinely differ and both are defensible: torcheck registers with the
optimizer and asserts *during* training that parameters do or do not change;
`torchlingo.diagnostics` inspects *after the fact* and sorts parameters into
frozen/dead/live, naming the culprit.

- Add a short prior-art note to `docs/docs/reference/diagnostics.md`: what it does, how it
  differs, when to reach for it instead.
- Check its current maintenance status first. It was found, not evaluated.

**#71 Decide whether to report the Joey NMT breakage upstream**

Their shipped quickstart does not run on current PyTorch: `joeynmt/builders.py` passes
`verbose=False` to `torch.optim.lr_scheduler.ReduceLROnPlateau`, which PyTorch removed,
so `scheduling: "plateau"` raises `TypeError` before the first step. The toy config also
sets `use_cuda: True` and `fp16: True`, which fail on any CPU-only machine.

Found while running their tutorial as a baseline (2026-09-20). Not reported — filing an
upstream issue is outward-facing and is Eric's call.

**Measured again on 2026-11-27, by the comparison study** (Task #400's RQ1): their documented
tutorial fails at training on Python 3.10 to 3.14 and needs three fixes, of which a
release-day install (`uv --exclude-newer 2024-01-26`) leaves only one, the tutorial's
missing `configs/reverse.yaml`. The other two, the undeclared `importlib_metadata` and the
`verbose` argument, arrived with newer packages. `docs/docs/related-work.md` says so.

- One-line fix upstream; a courteous thing to send given we cite them favourably.
- If yes: report from a clean clone, not the patched scratch copy.

**#74 A broken anchor and 93 unexplained warnings in the docs build** — anchor in PR #51; the 93 warnings still open

Two pre-existing docs-hygiene items, both visible in every `mkdocs build --strict` run
and neither currently failing it:

- `reference/visualization.md` links to
  `#torchlingo.models.transformer_simple.capture_cross_attention`, and no such anchor
  exists on that page. Reported as INFO, so `--strict` does not catch it — the same class
  of rot as #26, which *was* caught only because those links were WARNINGs.
- 93 `Div ... unclosed ... closing implicitly` warnings, from the Material card grids.
  Believed benign; never actually diagnosed. Confirm, then either fix the markup or
  record why it is acceptable so the next person does not re-investigate.
  **New detail, 2026-09-23:** these print as `[WARNING]` yet `--strict` still exits 0,
  so they are not reaching the logger `--strict` gates on; they come from a markdown
  extension writing to its own. Worth establishing which, because it means `--strict`
  is a weaker gate than its name implies and other extension warnings are escaping it
  too. Same shape as #89, one layer down.

**#51 The docs gate reports but does not block**

#26 added a `docs` job running `mkdocs build --strict`. It runs on every PR and takes 30
seconds, but it only *reports*: the repo ruleset decides what blocks a merge, and the job
is not in it.

A check nobody is required to pass is a check that gets ignored the first time it is
inconvenient. Add "Build docs strictly" to the required status checks. Same for the
notebook gate if it is not already there. Repository settings, not a code change.

**#52 Try Moore (2002) if more of the corpus is wanted**

Raised by Eric. [Moore (2002)](https://aclanthology.org/2002.amta-papers.14/) aligns in two
passes: a length-based pass like the one #29 ships, whose confident pairs train IBM Model 1,
then a second pass scoring length *and* word correspondence.

**Honestly, it would buy little here**, which is why #29 shipped length alone: Gale-Church
recovered 13,152 of a possible 13,305 pairs at a quality indistinguishable from the talks that
never needed repair. The 153 it gave up are the ceiling, and the 89 single-stream talks are
unreachable by either method.

Where it *would* matter: the case pinned by `test_a_long_dropped_sentence_is_handled_worse`.
Length treats a long deletion as so improbable that a poor one-to-one scores better, whereas a
dropped sentence shares no *words* with anything — exactly what lexical evidence sees. The
method is also the transferable part for any noisier corpus.

**Done when** either the code lands or this is closed as not worth it. Also a good teaching
progression for #48: length alone, why it fails, then lexical evidence.

**#48 Audit what we have built for pedagogical value, and write down the sequencing**

Enough accumulated that nobody could say what a student is meant to learn, in what order, or
where the gaps are. It was built task by task, each justified alone, never against a
curriculum.

**First pass is written**, and now lives in `CS479_COURSE_ROADMAP.md` under "Repository
side": the sequencing, the outcomes, the gaps and the redundancy findings. The largest gap it found: everything teaches the
machinery working, nothing teaches **why a model fails**, which is what a student actually
hits.

**What remains is instructor-owned and cannot be done here.** Those outcomes are
reverse-engineered from the material, so they describe what exists rather than what the course
needs. Four questions for Eric are listed at the bottom of that file.

One more, from `docs/docs/related-work.md`: **does Joey NMT belong in the syllabus** as a
comparison point — the same system as a configured toolkit rather than a library you call —
rather than only in related work? Its toy config trains in 3m52s on CPU to 93.62 BLEU, cheap
enough to run beside ours.

**Done when** those questions are answered and the roadmap states outcomes the course wants
rather than outcomes the code implies.

