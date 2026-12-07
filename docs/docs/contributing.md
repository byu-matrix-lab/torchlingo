# Contributing to TorchLingo

Thank you for your interest in contributing to TorchLingo! This guide will help you get started.

## Ways to Contribute

- 🐛 **Report bugs** and 💡 **suggest features** in [GitHub issues](https://github.com/byu-matrix-lab/torchlingo/issues)
- 📖 **Improve documentation** — typos, clarifications, examples
- 🧪 **Add tests** — increase coverage
- 🚀 **Submit code** — bug fixes, new features

## Development Setup

### 1. Fork and Clone

Fork the repository on GitHub, then clone your fork. Install [Git LFS](https://git-lfs.com) first, or
the example corpus and the pretrained model arrive as short text pointers instead of data.

```bash
git lfs install
git clone https://github.com/YOUR-USERNAME/torchlingo.git
cd torchlingo
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# or: .venv\Scripts\activate  # Windows
```

### 3. Install in Development Mode

```bash
pip install -e ".[dev,docs]"
```

### 4. Run Tests

```bash
pytest tests/
```

## Code Style

We use **Ruff** for linting and formatting:

```bash
# Check style
ruff check src tests

# Auto-fix issues
ruff check --fix src tests

# Format code
ruff format src tests
```

### Style Guidelines

- **Line length**: 88 characters, as `ruff format` wraps it
- **Docstrings**: Google style
- **Type hints**: Required for public APIs
- **Imports**: Sorted by Ruff

```python
# Good example
def encode(self, sentence: str, add_special_tokens: bool = True) -> list[int]:
    """Encode a sentence to vocabulary indices.

    Args:
        sentence: Raw text to encode.
        add_special_tokens: Whether to add SOS/EOS tokens.

    Returns:
        List of integer indices.

    Raises:
        ValueError: If sentence is empty.
    """
    ...
```

## Running Tests

Before you push, run everything CI runs:

```bash
scripts/preflight.sh
```

[Testing](TESTING_GUIDE.md) says which tests to run while you work, and how to write one.

### Writing Tests

Tests live in `tests/`. They are written with `unittest`, and both `pytest` and `unittest` run them:

```python
import unittest
from torchlingo.data_processing import SimpleVocab


class TestSimpleVocab(unittest.TestCase):
    def test_build_vocab(self):
        vocab = SimpleVocab(min_freq=2)
        vocab.build_vocab(["hello world", "hello friend"])

        self.assertIn("hello", vocab.token2idx)
        self.assertNotIn("world", vocab.token2idx)  # seen only once

    def test_encode_decode(self):
        vocab = SimpleVocab(min_freq=1)
        vocab.build_vocab(["hello world"])

        indices = vocab.encode("hello world", add_special_tokens=True)
        text = vocab.decode(indices, skip_special_tokens=True)
        
        self.assertEqual(text, "hello world")


if __name__ == "__main__":
    unittest.main()
```

## Documentation

### Building Docs Locally

The `docs` extra you installed above has what this needs:

```bash
mkdocs serve -f docs/mkdocs.yml
```

Visit `http://localhost:8000` to preview.

### Documentation Guidelines

- Use **clear, simple language** — imagine explaining to a beginner
- Include **code examples** for every concept
- Add **type hints** to all public functions
- Use **admonitions** for tips, warnings, notes

```markdown
!!! tip "Helpful Tip"
    Use this format for tips.

!!! warning "Watch Out"
    Use this for common mistakes.
```

## Submitting Changes

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
```

### 2. Make Your Changes

- Keep commits focused and atomic
- Write clear commit messages
- Add tests for new functionality
- Update documentation if needed

### 3. Push and Create PR

```bash
git push origin feature/your-feature-name
```

Then create a Pull Request on GitHub.

### PR Guidelines

- **Title**: Clear, descriptive (e.g., "Add beam search decoding")
- **Description**: Explain what and why
- **Tests**: Include tests for new code
- **Docs**: Update docs if behavior changes

## Issue Guidelines

### Bug Reports

Include:

1. TorchLingo version
2. Python version
3. Minimal code to reproduce
4. Expected vs actual behavior
5. Full error traceback

### Feature Requests

Include:

1. What problem does this solve?
2. Proposed solution
3. Alternatives considered

## Project Structure

```
torchlingo/
├── src/torchlingo/          # Main package
│   ├── config.py            # Configuration
│   ├── data_processing/     # Datasets, vocab, batching
│   ├── models/              # Neural network architectures
│   ├── preprocessing/       # Data loading, tokenization
│   ├── training.py          # The training loop
│   ├── inference.py         # The decoders, written to be read
│   └── evaluation.py        # BLEU, chrF, TER, COMET
├── src/torchlingo_harness/  # Helpers for NLLB and other pretrained models
├── tests/                   # Test suite
├── examples/                # Runnable example scripts
├── scripts/                 # Developer tooling (benchmarks, notebook checks)
├── notes/                   # Design notes and the task list
└── docs/                    # Documentation (MkDocs), tutorials and course notebooks
```

The notebooks for BYU's CS 479 are in `docs/docs/course/`. The assignments' instructions, due dates
and grading are in the course's Learning Suite site, not here.

## Questions?

Search the [issues](https://github.com/byu-matrix-lab/torchlingo/issues), and open one if yours is new.

Thank you for helping make TorchLingo better! 🎉
