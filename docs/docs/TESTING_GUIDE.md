# Testing

How TorchLingo's tests are organised, and which to run when. To set up a development environment
first, see [Contributing](contributing.md).

## Run everything CI runs

```bash
scripts/preflight.sh            # about two minutes: lint, tests, doctests, docs
scripts/preflight.sh --quick    # about a second: the static checks only
scripts/preflight.sh --all      # also executes the notebooks that can run here
```

It runs the cheapest check first and stops at the first failure. Run it before you push.

## Run some of the tests

The tests are written with `unittest` and live in `tests/`. Both `pytest` and `unittest` run them,
and `preflight.sh` uses both, since each has caught a failure the other missed.

```bash
pytest tests/                        # all of them
pytest tests/ -n 4                   # on four workers, with pytest-xdist
pytest tests/test_vocab.py           # one file
python -m unittest discover tests    # all of them, the other way
python -m unittest tests.test_models -v
```

| You changed | Start with |
| --- | --- |
| a model | `test_models.py`, `test_positional.py`, `test_model_convergence.py` |
| the training loop | `test_training_inference.py`, `test_model_convergence.py` |
| a decoder | `test_decoding_equivalence.py`, which holds the fast decoders to the reference ones |
| preprocessing | `test_preprocessing.py`, `test_sentencepiece.py` |
| datasets, batches or vocabularies | `test_dataset.py`, `test_batching.py`, `test_vocab.py` |
| `Config` | `test_config.py` |
| several of these | `test_integration_robust.py`, from raw text to translations |

Some tests are skipped when an optional package is missing. The Japanese and Chinese vocabularies
need theirs:

```bash
pip install -e ".[asian]"    # or ".[japanese]", or ".[chinese]"
```

## Examples in docstrings are tests too

```bash
pytest --doctest-modules src/torchlingo
```

An example that shows output must produce exactly that output.

## Notebooks

```bash
python scripts/execute_notebooks.py --only 04-attention-and-alignment
```

runs one notebook the way CI does. A notebook that needs Colab or a GPU cannot run there, so it has
a test that runs its own cells with the missing parts replaced. `tests/test_tutorial_09.py` is an
example, and `tests/notebook_cells.py` holds the helpers.

## Writing a test

- Name it for the behavior it checks: `test_a_rerun_reuses_the_saved_results`.
- Write files only inside a `tempfile.TemporaryDirectory()`.
- For a bug fix, write the test first and watch it fail. A test that has never failed may not be
  able to.
- Set a seed, and run on the CPU, when you assert exact numbers. A GPU can give slightly different
  ones from run to run.
- To show that a model learns, check that it overfits a tiny dataset, as `test_model_convergence.py`
  does.

## If the tests cannot import `torchlingo`

Install the package from your checkout, in the active environment:

```bash
pip install -e ".[dev]"
```
