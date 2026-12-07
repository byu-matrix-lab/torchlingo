# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.14] - 2026-12-07

### Added
- **`colab.setup(gpu=True)` says how to train faster on a T4.** When the GPU is a T4, it prints
  one more line: add `use_amp=True` where a notebook calls `train_model`, about three times
  faster as measured on Colab. Other GPUs get no such line, since nothing is measured there.
- **`train_model` says when `num_steps` will end a run before its epochs are done**, at the start,
  and how to train them all. When it stops is unchanged. This reaches notebooks students copied
  before the A8, A9 and A13 notebooks set `num_steps` themselves.
- **The docs build fails on a page that is not in the navigation**, and a test fails on a relative
  link in a notebook, which works neither on the site nor in Colab.

### Fixed
- **Tutorial 9 keeps each data source's results and checkpoints apart, and reads the fine-tuned
  model after a dropped session.** It could reuse the built-in sample's scores for a student's own
  data, and show the untuned model's translations as the fine-tuned one's.
- **Tutorial 6 cuts each translation at its end token.** Its BLEU scores counted tokens written
  after the sentence had ended.
- **Links in the tutorials work on the site.** All 33 relative ones led to missing pages.
- **The documentation matches the code**: the concept pages, the API reference, the tutorials, and
  the contributing, testing and multilingual guides, the last two now in the navigation.
- **A run that cannot resume really starts fresh.** When a checkpoint came from a model of
  another size, `train_model` said "starting fresh" but trained a model that already held every
  weight of the old one that fit, so a comparison of two model sizes sharing one experiment name
  was not fair. It now puts the model, the optimizer and the schedule back first.
- **`Config(min_freq=...)` reaches the vocabularies that `NMTDataset` and `create_dataloaders`
  build**, and so do the config's special tokens. Both were ignored: the vocabulary came out the
  same whatever was set. Nothing changes for a config that leaves them at their defaults.
- **The cosine schedule counts optimizer steps under `accumulation_steps`.** It counted batches,
  so with accumulation the learning rate barely fell before training ended.
- **`save_data` accepts a path given as a string**, as its documentation shows.
- **The reference beam search's warning says how to silence it correctly.** The filter it named
  had no effect.

### Changed
- **The A8, A9 and A13 notebooks train for `EPOCHS`, however long that is.** The library's default
  of `num_steps=100000` ended a run on a large corpus early, without saying why.
- **A14 leaves out training pairs that hold a test sentence on either side**, rather than stopping
  when two English sentences share a translation, and says to delete its old translations before
  scoring a model trained further.
- **The A6 homework scores a language written without spaces with spBLEU.** The default BLEU gave
  good translations 0, and the notebook said `compute_bleu` handled it.

## [0.2.13] - 2026-12-04

### Fixed
- **`train_model(..., use_amp=True)` uses float16 on a T4, not bfloat16.** It chose bfloat16
  whenever `torch.cuda.is_bf16_supported()` said yes, which it does on a T4 (compute
  capability 7.5), where bfloat16 arithmetic is emulated and gains nothing. It now uses
  bfloat16 only from compute capability 8.0 (A100, L4 and later) and float16 with gradient
  scaling below, so mixed precision speeds a T4 up through its tensor cores.
  `torchlingo_harness.nllb.fine_tune`, which has no loss scaling, runs float32 on a T4.
- **A run checkpointed without float16 resumes with it.** A 32-bit run saves its disabled loss
  scaler's state, which is empty; resuming it with `use_amp=True` on a T4, where the scaler is
  on, raised `RuntimeError` in `GradScaler.load_state_dict`. `TrainingCheckpointer.load` now
  skips an empty scaler state, and the scaler starts fresh.

### Changed
- **Tutorials 3, 6 and 8 train with `embedding_init="scaled"`**, so every notebook that trains
  a Transformer now starts its embeddings the fixed way. Their committed outputs are
  regenerated and the prose that quotes them updated. Tutorial 3 also stops saying a word
  vocabulary cannot be saved with a checkpoint: since 0.2.8, `save_checkpoint` records it when
  passed, `train_model` records it always, and `load_model` rebuilds it.

## [0.2.12] - 2026-11-30

### Added
- **`embedding_init`, on `Config` and `SimpleTransformer`: `"pytorch"` (the default) or
  `"scaled"`.** The Transformer multiplies its token embeddings by sqrt(d_model) before adding
  the positional encoding, and left them at `nn.Embedding`'s N(0, 1), so they started
  sqrt(d_model) times the size of the position signal and the model learned word order
  slowly. `"scaled"` starts them at N(0, 1/d_model), as Vaswani et al. (2017) do, keeping the
  padding row at zero. On 100,000 English–German pairs at A8's model size it nearly doubled
  test BLEU in the same 100,000 steps (`notes/reports/embedding-init.md`). Opt-in until
  Final Projects are in, so runs a student compares are not split by a silent change; the
  default then becomes `"scaled"`. Training from scratch only: a loaded checkpoint keeps its
  weights, and the setting is not saved in `model_config`, so checkpoints stay loadable by
  earlier versions.

### Changed
- **The pretrained English–Spanish model in `data/pretrained/` is retrained with
  `embedding_init="scaled"`.** Same 64,311 pairs, model, tokenizer and held-out talks; 40
  epochs, 26.9 minutes. Validation loss 3.70 → 2.92, and greedy BLEU on tutorial 7's 200
  held-out sentences 7.2 → 22.5; none of those 200 outputs loops, where 33 did. Tutorials 5
  and 7, the decoding sweep and the Lecture 8b, 8c and 18 notebooks are rewritten to what the
  new model does. `scripts/train_example_model.py` takes `--embedding-init`, default `"scaled"`,
  and records it in the checkpoint, outside `model_config`.
- **The course notebooks that train a Transformer pass `embedding_init="scaled"`** (Lecture 7,
  the A8 kickoff, A9 and A13), each with a note at the top on matching runs made from an
  earlier copy.

## [0.2.11] - 2026-11-15

**Upgrading from 0.2.10:** `compute_bleu` no longer guesses its tokenizer from the text (see
Changed). If you score a language written without spaces, pass
`tokenize=bleu_tokenizer(written_without_spaces(references))`; an explicit
`tokenization="auto"` now raises `ValueError` saying so. Decoding also raises, rather than
returning text that never stopped, when a vocabulary's special-token ids differ from the
config's (see Fixed).

### Added
- **`colab.StageTimes(path, device=)`**, with `with times.stage(name):` and `.table()`: how long
  each long stage of a notebook took, and on which GPU, saved to Drive at its start, each minute
  while it runs and at its end, so a dropped session keeps the time so far and a stage run again
  adds to it. A14 times each stage, prints the table in its last cell and records the times in
  `a14-rerun.json`.
- **API reference pages for training, decoding and the NLLB harness.** `train_model`, both
  decoder modules and `torchlingo_harness.nllb` had no page; `read_lines`, `write_lines` and
  `written_without_spaces` join the preprocessing page. The docs no longer name
  `train_test_split`, `set_default_config` or `SimpleLSTM`, which do not exist, nor build a
  `Config` with fields it rejects; the examples use `split_exact` and `SimpleSeq2SeqLSTM`.

### Fixed
- **Beam search through the fast path decodes an LSTM.** `inference_fast.beam_search_decode`
  raised `ValueError` on any model without `encode` and `decode`, so
  `translate_to_file(..., decode_strategy="beam")` failed on a `SimpleSeq2SeqLSTM` while the
  reference `translate_batch` decoded it, and both docstrings promised the same output for
  either architecture. Such a model now goes to the reference beam search, so the output is
  identical by construction.
- **Resuming onto a GPU no longer fails on the saved random-number state.** A
  `TrainingCheckpointer.load` with `map_location` set to the GPU moved the generator states
  there too, and `torch.set_rng_state` accepts only CPU tensors, so A14's Step 4 raised
  `TypeError: RNG state must be a torch.ByteTensor` whenever it resumed. The checkpoint on Drive
  was never touched, so running Step 4 again now picks up where it stopped. Reported by a CS 479
  student, Nov 13.
- **Decoding raises when a vocabulary and the config disagree on special-token ids.** The
  decoders start at `config.sos_idx` and stop at `config.eos_idx`, while the vocabulary reads
  the output with its own ids. When the two differed, every translation ran to `max_len` and
  came back as plausible-looking text, with no error. `translate_batch` (both modules) and
  `translate_to_file` now raise a `ValueError` naming each id that differs, and
  `translate_to_file` does so before creating its output file. Vocabularies built by the
  library take their ids from the config, so this meets only a vocabulary built some other way.

### Changed
- **`compute_bleu` uses the `tokenize` you pass, always.** Its default was
  `tokenization="auto"`: one Chinese, Japanese, Thai, Lao, Khmer or Burmese character in the
  first ten references switched the whole corpus to character BLEU and replaced `tokenize` with
  `"none"`. An explicit `tokenize="flores200"` was ignored, and an English test set naming one
  Chinese city scored 90.5 where sacreBLEU gives 72.9. The default is now `"word"`;
  `tokenization="char"` still asks for character BLEU, and `"auto"` raises `ValueError` naming
  the replacement, `tokenize=bleu_tokenizer(written_without_spaces(references))`.
  `evaluate_model` takes `tokenize` too. A11 and A12 now score BLEU that way, so their BLEU is
  the one A9 reported. A score from 0.2.10 or earlier whose signature reads `tokenization:char`
  was scored by characters.

## [0.2.10] - 2026-11-05

### Added
- **`torchlingo_harness.nllb.NLLBTranslator.between(model, tokenizer, src_lang, tgt_lang, device)`**:
  a translator for one direction of a model in memory, which sets the source language each time
  it is called, so translators sharing a tokenizer cannot change each other's direction. And
  **`nllb_codes(tokenizer)`**, the language codes a tokenizer knows.
- **`colab.load_baseline(env)`**: a student's finished A9, as A13, A14 and a Final Project change
  one thing against: its folder, settings, vocabulary, split and a `Config`, whose model shape
  is read from A9's own checkpoint so that "the same configuration" cannot drift.
- **`preprocessing.read_lines(path, n=None)`** and **`write_lines(path, lines)`**: one way to read
  and write one-sentence-per-line files. `read_lines` drops a byte-order mark and splits on the
  newline alone, so a sentence holding U+2028 stays one sentence. `parallel_txt_to_dataframe`
  uses it, so a byte-order mark no longer joins the first sentence.
- **`evaluation.bleu_tokenizer(no_spaces)`**, **`bleu_name(no_spaces)`** and
  **`preprocessing.written_without_spaces(sentences)`**: the choice of BLEU for a language, and
  the check for one written without spaces, each once.
- **`evaluation.comet_score_records(records, model=)`**: COMET on its own input records, so a
  reference-free model such as COMETKiwi can run, with a usable message when a license has not
  been accepted.
- **`evaluation.comet_scores_in_new_process(jobs)`**: `comet_score` on several jobs in a new
  Python process, for a session that imported transformers before installing COMET. The
  install changes the files on disk while the session still holds the newer version, and
  COMET then fails to import. The model loads once, and each job prints a line as it finishes.

### Changed
- **`compute_chrf` defaults to plain chrF, `word_order=0`**, sacreBLEU's own default, where it
  was chrF++ (`word_order=2`). Scores move slightly: 78.40 becomes 76.97 on Lecture 6's Part 1
  example. `paired_bootstrap` already used plain chrF, so one library reported two different
  scores as "chrF". Every path now reads `evaluation.CHRF_WORD_ORDER`, and a test holds them
  together. `word_order=2` still gives chrF++.

### Added
- **`evaluation.sentence_chrf(predictions, references)`**: each translation's chrF on its own,
  with the same setting as `compute_chrf`.

### Fixed
- **`train_model(device="cpu")`** works: a device given by name is turned into a
  `torch.device`. It raised `AttributeError` at `device.type`.
- **`comet_score`** no longer says COMET "is not installed" when it is installed but will not
  load in the session, since reinstalling cannot help; the message now names
  `comet_scores_in_new_process`. It also always gives COMET workers, without which it could not
  run on a Mac without CUDA.
- **`preprocessing.load_data`** reads every TSV and CSV cell as text. A sentence reading `NA`,
  `null`, `None`, `nan` or `N/A` was read as missing, so `NMTDataset` dropped the pair without a
  word, and a column of numbers became numbers, `1984` turning into `1984.0`. A blank cell is now
  an empty string, not NaN, so `.astype(str)` no longer writes the word `nan` into training text.

## [0.2.9] - 2026-10-25

### Added
- **`colab.Notes(path)`**, with `.load()` and `.save(**items)`: a notebook's notes in one JSON
  file on Drive, so a write-up runs after a dropped session with only the setup cell. Each
  save merges into what is there and writes the file whole or not at all.
  **`colab.save_rerun(path, **settings)`** writes a notebook's rerun record and adds the
  versions itself, under `"versions"`: `torchlingo.version_label()` and torch, sacrebleu and
  transformers (or the `packages` given). A13 and A14 keep their notes with `Notes`, and A12,
  A13 and A14 write their rerun records with `save_rerun`.
- **`evaluation.comet_score(sources, translations, references)`**: COMET's system score and
  each sentence's, as a `CometScores`. COMET is imported only when it runs, and a missing
  install raises an `ImportError` that says how to install it without replacing Colab's numpy.
  The model (default `Unbabel/wmt22-comet-da`, the constant `COMET_MODEL`) loads once per
  session; an already-loaded model may be passed instead.
- **`evaluation.paired_bootstrap(systems, references, baseline=None, tokenize="13a")`**: BLEU
  and chrF for each system, each with a 95% interval and a *p* against the baseline, from
  sacreBLEU's paired bootstrap, rounded for JSON. Identical outputs get *p* = 1 rather than
  sacreBLEU's smallest *p*. **`evaluation.format_scores(scores, comet=None)`** prints the
  result as a table, with a COMET column if given. A13 and A14 score with `paired_bootstrap`
  and `format_scores`, and A14 with `comet_score` (A13 keeps COMET's command line).
- **`load_model(path, config=..., src_vocab=..., tgt_vocab=...)` loads a checkpoint saved
  before TorchLingo recorded the model's settings** (before October 14, 2026, such as early A8
  and A9 models, or a bare `state_dict`). Given the `Config` the model was trained with and
  its vocabularies, it builds the model (`model_class="SimpleTransformer"` by default, or
  `"SimpleSeq2SeqLSTM"`) and loads the weights; weights that do not fit raise a `ValueError`
  naming the likely cause. Without `config=`, such a file is refused as before, and the
  message now names the option. A13 and A14 load the student's own models with it, so an A9
  model of either age loads.
- **Two decoding strategies for back-translation, `decode_strategy="sample"` and
  `"beam+noise"`**, in `translate_batch` (both modules) and `translate_to_file`. Edunov et
  al. (2018) found that synthetic sources made either way train a better forward model than
  greedy or beam ones in all but resource-poor settings. `"sample"` draws each token in
  proportion to its probability, with `temperature` (default 1.0) and optional `top_k`, and is
  batched like greedy, within a few percent of its speed. `"beam+noise"` runs beam search, then
  the paper's noise: each word deleted with probability 0.1, replaced by `<blank>` with
  probability 0.1, and words shuffled no more than three places. Both take a `seed` (default
  0). Each sentence has its own random stream, so its output does not depend on batch size,
  chunking or a resume, and `translate_to_file` records the seed (and the sampling settings)
  in the job's fingerprint. New public functions: `inference.sample_decode`,
  `inference.add_noise`, and the constant `inference.DECODE_STRATEGIES`.
- **`inference.translate_lines_to_file(translate, sentences, path, settings)`**: the resumable
  half of `translate_to_file`, for any translator: `translate(chunk, first)` is called a chunk at
  a time, and a rerun continues after the last finished line, refusing a file from another job.
  `translate_to_file` is now built on it, its behaviour unchanged.
- **`torchlingo_harness`, an accessory package shipped beside `torchlingo`, not part of it.**
  `import torchlingo` never loads it (Eric: keep TorchLingo lean and pedagogical). Its one
  module, `torchlingo_harness.nllb`, loads NLLB-200 (`load_nllb(src_lang, tgt_lang)`) and
  decodes it with TorchLingo's four strategies, for A12's comparison row and A13's
  back-translation. It needs `transformers`, which Colab ships and TorchLingo does not require.
- **`torchlingo_harness.nllb.fine_tune(model, tokenizer, train, val, checkpointer, steps=...)`**
  fine-tunes NLLB on pairs that carry their language codes (`src_code`, `tgt_code`), for A14.
  It uses Adafactor, whose small state keeps a checkpoint near the size of the weights (about
  2.3 GB for the 600M model, against about 7 GB with AdamW), gradient accumulation, warmup,
  and bfloat16 where the GPU has it. It resumes through a `TrainingCheckpointer`, seeds the
  data order per pass so a resumed run sees the same batches, keeps the best checkpoint by
  validation loss, and checks for free disk space before it trains.
  **`nllb.coded_batch(tokenizer, frame, device)`** builds one such batch, each sentence led
  by its row's code, so one batch can hold both directions.

### Fixed
- **An unknown `decode_strategy` is now an error.** `translate_batch` used to decode greedily
  under any name it did not recognize, `"Beam"` included, so a misspelled strategy produced
  greedy output labelled as something else. A greedy or beam job's `translate_to_file` record
  is unchanged, so a decode interrupted before this release still resumes.

## [0.2.8] - 2026-10-14

### Added
- **`TrainResult.first_logged_loss`, also kept in `TrainingCheckpointer`'s state**: the value on
  a run's first `Train Loss` line, the mean of its first `log_every` batches, so it can be set
  beside `ln(V)` in a later session without anyone copying it down. A resumed run keeps the
  original run's value; a state saved before this loads it as `None`.
- **`torchlingo.colab.course_dir`**: finds a course folder on Drive (`MyDrive/CS479/<assignment>`)
  and checks the files a notebook needs from it, all at once. When any are missing it stops with
  a message naming each one, the folder, and what writes them, in place of the check every
  assignment notebook from A9 on writes out by hand. `create=True` makes the folder for a
  notebook that writes there.
- **`torchlingo.checkpoint.load_model(path, device=None)`**: one call rebuilds a trained model
  and both its vocabularies from its file, with nothing re-declared, so a new session needs
  only the path. It returns `(model, src_vocab, tgt_vocab)`, the model in `eval()` mode, and
  refuses a vocabulary whose size does not match the model's.
- **`train_model` writes self-describing model files.** Every file it saves (`save_dir`'s
  `model_best.pt` and `model_last.pt`, or `config.checkpoint_path`) now also holds the
  model's class, every setting it was built with (`model.model_config`, which both models now
  record) and its vocabularies, taken from `train_loader.dataset` or from the new
  `src_vocab=`/`tgt_vocab=` arguments. `SimpleVocab`, `CharVocab` and `SentencePieceVocab`
  are recorded; a shared vocabulary is stored once.
- `SentencePieceVocab(model_proto=...)` builds a vocabulary from a model's bytes.

### Changed
- Files saved before this load exactly as before through `load_checkpoint`; `load_model`
  refuses them with instructions rather than guess their settings. `load_checkpoint` now
  returns a new `train_model` file's full contents (training state included) rather than the
  legacy wrapper, and `save_checkpoint`'s `model_config` defaults to `model.model_config`.

## [0.2.7] - 2026-10-13

### Added
- **`torchlingo.inference.translate_to_file`**: a bulk decode that survives an interruption.
  It appends each chunk of translations to the output file as soon as it is decoded, one line
  per sentence, and a rerun with the same arguments resumes after the last complete line, so a
  dropped Colab session loses at most one chunk. A `.progress.json` beside the output
  fingerprints the sentences and decoding settings, and a rerun from a different job is refused
  rather than appended to. For Assignment 13's back-translation of 100,000 sentences or more.

## [0.2.6] - 2026-10-05

### Added
- **`torchlingo.version_label()`**, printed by `colab.setup()`: the release number plus where
  the install came from, e.g. `0.2.5 (course @ 11aa496)` for the course notebooks' install from
  the `course` branch, `0.2.5 (editable checkout)`, or `0.2.5` alone from PyPI. It reads pip's
  `direct_url.json`. `__version__` is unchanged.
- **`CharVocab`, and `create_dataloaders(..., target_units="characters")`**: one target token
  per character, for languages written without spaces between words. The source side stays
  words. `use_sentencepiece=True` overrides `target_units`, so adding the SentencePiece
  settings to a character-level call switches it to subword pieces: Assignment 9's settings
  work unchanged on a character-level A8 notebook.
- **`SimpleVocab.build_vocab` warns when most of a corpus will become `<unk>`**
  (`MostlyUnknownWarning`): at least half of all word occurrences below `min_freq`, on 200
  sentences or more. The usual cause is a language written without spaces (Chinese, Japanese,
  Thai), where each sentence counts as one word and nearly none repeat; the trained model then
  writes little but `<unk>`. Two A8 students hit exactly that. The warning names the cause when
  sentences average under three words, and points at SentencePiece, `JiebaVocab` and
  `MeCabVocab`. English and Spanish corpora measure 24-28% at 200 sentences, well under the
  threshold.

### Changed
- **Decoding shows `<unk>` instead of dropping it.** `decode(..., skip_special_tokens=True)`, and
  so `translate_batch`, now removes only `<pad>`, `<sos>` and `<eos>`, in every vocabulary.
  `<unk>` is something the model wrote; dropping it made a model that writes nothing else print
  empty lines, which is how the two A8 students' failure looked. `SentencePieceVocab` shows it as
  `<unk>` rather than SentencePiece's `⁇`. **BLEU can move slightly** for a model that outputs
  `<unk>`: the token never matches a reference, and the hypothesis is longer. To compare with a
  score from an earlier version, re-score the same model; no retraining is needed.

## [0.2.5] - 2026-10-05

### Added
- **`capture_self_attention(encoder, average_heads=True)`**, the encoder's counterpart to
  `capture_cross_attention`: one self-attention map per encoder layer, heads averaged or kept
  separate. It needs a different mechanism, because in eval mode under `torch.no_grad()`
  PyTorch's encoder layers take a fused path that never calls `self_attn`, so a pre-hook repeats
  each layer's attention call on the same input. Tested exact against the slow path, pre- and
  post-norm, with padding.

### Fixed
- The visualization reference page now renders `capture_cross_attention`, which it linked to
  but never showed.

## [0.2.4] - 2026-09-30

### Fixed
- **`create_dataloaders(use_sentencepiece=True, sp_model_path=...)` uses that one model for both
  sides.** Without `sp_tgt_model_path` it used to load the target vocabulary from the configured
  default path, `data/sp_model.model`, and fail with a file-not-found error wherever that file
  did not exist, which is every Colab runtime. This is exactly Assignment 9's call.
  `sp_tgt_model_path` still selects a separate target model.
- **A resumed run now draws what an unbroken one would have.** Training checkpoints save the
  random number generators (torch, CUDA, Python's `random`, NumPy), so a run resumed at an epoch
  boundary gets the same data order and dropout masks, and on a CPU ends on identical weights.
  `load(..., restore_rng=False)` leaves the caller's generators alone.
- Training checkpoints save the mixed-precision `GradScaler`, so a resumed `use_amp` run keeps
  its loss scale instead of restarting it. Checkpoints from earlier versions still load.
- `SimpleSeq2SeqLSTM` with `num_layers=1` uses no recurrent dropout instead of accepting a rate
  PyTorch would ignore with a warning: one layer has no "between layers" to apply it.

## [0.2.3] - 2026-09-28

### Changed
- `train_sentencepiece` is quiet by default: SentencePiece's per-merge training log, thousands of
  lines at an 8,000-piece vocabulary, no longer fills a notebook cell. Warnings and errors still
  appear; `verbose=True` restores the full log.

## [0.2.2] - 2026-09-28

### Added
- `torchlingo.colab.setup(gpu=, drive=, data=)` prepares a notebook in one call: the device,
  the Google Drive mount, and downloads of repository files a pip install does not ship. It
  behaves the same in Colab and in a clone.
- `torchlingo.colab.fetch_data(paths)` downloads missing repository files, fetching Git LFS
  files from the LFS host by itself; it also replaces LFS pointer files a clone left behind.
- `preprocessing.split_exact(df, n_val, n_test, seed)` splits by exact counts, which
  `split_data`'s ratios cannot express.
- `diagnostics.padding_report(loader)` measures a loader's padded tokens against a plain
  shuffle, and the examples its batches drop.

### Fixed
- `evaluate_model` and `save_translations` are tested against the metric wrappers they
  aggregate; no behaviour changed.

## [0.2.1] - 2026-09-28

### Fixed
- **Resuming mid-epoch no longer skips the rest of that epoch.** A periodic checkpoint recorded
  the epoch in progress as complete, so a resumed run trained fewer steps and ended on the wrong
  learning rate. Checkpoints now carry `batches_into_epoch`; older checkpoints still load.
- A run with no `val_loader` now writes its epoch-boundary checkpoint, so its loss history
  survives a resume.
- `create_dataloaders` forwards its `Config` to the datasets it builds.
- One causal-mask convention throughout, which removes a PyTorch deprecation warning from decoding.

### Added
- `check_contamination(..., name="val")` names the held-out set in its report; the default is
  unchanged.
- `norm_first` on `SimpleTransformer` and `Config` for pre-norm Transformers. The default stays
  post-norm, the 2017 arrangement, and is now pinned by a test.
- chrF and TER results carry a sacreBLEU `.signature`, as BLEU already did.

### Changed
- Beam search's length penalty is documented as applying at final selection only, since
  pruning cannot see `alpha`.

## Earlier changes, never assigned to a release

This block was the `[Unreleased]` section until 0.2.1. Some of it shipped in 0.1.x and 0.2.0,
but this file was not updated when those versions were tagged, so which release carried which
change is not recorded here.

### Added
- py.typed marker file for PEP 561 compliance (enables type checking for downstream users)
- pytest configuration and migration from unittest
- mypy configuration in pyproject.toml
- pre-commit hooks configuration
- Python 3.13 support and classifier
- Comprehensive CHANGELOG.md
- **ML**: Standard sinusoidal positional encoding (Vaswani et al., 2017) for Transformer models
- **ML**: LSTM weight initialization with Xavier uniform (input-hidden) and orthogonal (hidden-hidden) initialization
- **ML**: Embedding dropout layer for Transformer models (standard 0.1 dropout rate)
- **ML**: Default learning rate scheduler with warmup and inverse square root decay (Transformer schedule)
- **ML**: Weight decay (L2 regularization) support with default value of 1e-4
- **ML**: Full training state checkpointing (optimizer, scheduler, epoch, losses)
- **ML**: Evaluation module with BLEU, chrF, and TER metrics using sacrebleu

### Changed
- **BREAKING**: Moved training scripts (train_ceb_cmn.py, train_ceb_cmn_simple.py, inference_ceb_cmn.py) to examples/
- **BREAKING**: Moved documentation guides (MULTILINGUAL_*.md, TESTING_GUIDE.md) to docs/docs/
- **BREAKING ML**: Replaced broken RoPE (Rotary Position Embeddings) with standard sinusoidal positional encoding
- **BREAKING ML**: Optimizer changed from Adam to AdamW with weight_decay parameter
- Fixed CI/CD runner from non-standard ubuntu-slim to ubuntu-latest
- Version management now uses single-source pattern via importlib.metadata
- MANIFEST.in now includes data files and py.typed marker
- Fixed .gitignore conflicting patterns for data directory
- Unified ruff version constraint to >=0.12 across all extras
- Removed ruff and black from docs extra (moved to dev only)
- Removed redundant pyarrow from CI install command
- Improved CI permissions with job-level scoping
- Updated docs workflow to use setup-python@v5
- **ML**: Checkpoints now save full training state (model, optimizer, scheduler) for proper resumption
- **ML**: Learning rate scheduler is now always active (defaults to Transformer schedule if not provided)

### Fixed
- Critical: CI/CD pipeline was broken due to invalid ubuntu-slim runner
- Critical: sdist packages were missing data files causing FileNotFoundError
- Version duplication between pyproject.toml and __init__.py
- .gitignore patterns that could prevent data files from being tracked
- **Critical ML**: RoPE was applied to embeddings instead of Q/K matrices, causing positional encoding to be lost
- **Critical ML**: No weight decay caused overfitting on small datasets
- **Critical ML**: Missing LSTM weight initialization led to suboptimal convergence
- **ML**: No default learning rate scheduler caused training instability without manual configuration
- **ML**: Checkpoints missing optimizer/scheduler state prevented proper training resumption

## [0.0.7] - 2024-02-13

### Added
- Multilingual training support
- Enhanced documentation with tutorials
- Example training scripts for Cebuano-Mandarin translation

### Changed
- Improved package structure and organization
- Updated dependencies

## [0.0.6] - 2024-02-XX

### Added
- Initial public release
- Core transformer and LSTM models
- SentencePiece tokenization support
- Data processing utilities
- TensorBoard integration
- Comprehensive documentation
- CI/CD pipeline for automated testing and publishing

### Features
- Educational-focused API design
- Support for multiple language pairs
- Back-translation for data augmentation
- Multilingual training capabilities

[Unreleased]: https://github.com/byu-matrix-lab/torchlingo/compare/v0.0.7...HEAD
[0.0.7]: https://github.com/byu-matrix-lab/torchlingo/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/byu-matrix-lab/torchlingo/releases/tag/v0.0.6
