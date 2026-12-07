"""Data loading, saving, and splitting utilities for neural machine translation.

This module provides functions for loading parallel corpora from various file
formats (TSV, CSV, Parquet, JSON), saving preprocessed data, and splitting
datasets into train/val/test splits. It serves as the foundational layer for
all downstream preprocessing operations.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config, get_default_config


def read_lines(path: Path | str, n: int | None = None) -> list[str]:
    """Read a file of one sentence per line.

    The careful way, in one place. A byte-order mark, which Windows tools often add, is
    dropped, or it would join the first sentence. Lines split on the newline only, because
    ``str.splitlines`` also breaks on rarer characters, such as U+2028, that can occur inside
    a sentence, and that shifts every line after it. One final newline ends the last line; a
    blank line before it is kept, since a blank translation is still a line.

    Args:
        path: The file, in UTF-8.
        n: Keep only the first ``n`` lines. Defaults to all of them.

    Returns:
        The lines, without their newlines.

    Examples:
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "lines.txt"
        >>> write_lines(path, ["one\\u2028two", "", "three"])
        >>> read_lines(path)
        ['one\\u2028two', '', 'three']
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    if not text:
        return []
    lines = text.removesuffix("\n").split("\n")
    return lines if n is None else lines[:n]


def write_lines(path: Path | str, lines: list[str]) -> None:
    """Write sentences to a file, one per line, as :func:`read_lines` reads them.

    Args:
        path: The file, written in UTF-8. Its folder is made if it does not exist.
        lines: The sentences.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def written_without_spaces(sentences: Iterable[str]) -> bool:
    """Guess whether a language is written without spaces, from its sentences.

    On text without spaces, a whole sentence reads as one or two "words". Such a language
    needs ``bleu_tokenizer(True)`` and a vocabulary of characters.

    Args:
        sentences: Sentences in the language.

    Returns:
        True if they average fewer than three space-separated words.

    Examples:
        >>> written_without_spaces(["今天天气很好", "我喜欢读书"])
        True
        >>> written_without_spaces(["the cat sat on the mat", "good morning to you"])
        False
    """
    sentences = list(sentences)
    return sum(len(s.split()) for s in sentences) / len(sentences) < 3


def parallel_txt_to_dataframe(
    src_path: Path,
    tgt_path: Path,
    src_col: str | None = None,
    tgt_col: str | None = None,
    config: Config | None = None,
) -> pd.DataFrame:
    """Convert parallel .txt files into a single DataFrame with src/tgt columns.

    Reads two aligned text files (source and target) and combines them into a
    single DataFrame with 'src' and 'tgt' columns. Files must have an equal
    number of lines. Each line is stripped of whitespace.

    Args:
        src_path (Path): Path to source language file (one sentence per line).
        tgt_path (Path): Path to target language file (one sentence per line).
        src_col (str, optional): Column name for source text. Falls back to
            config.src_col if not provided. Defaults to None.
        tgt_col (str, optional): Column name for target text. Falls back to
            config.tgt_col if not provided. Defaults to None.
        config (Config, optional): Configuration object. If None, uses default
            config. Explicit parameters take priority over config values.

    Returns:
        pd.DataFrame: DataFrame with columns defined by src_col and tgt_col,
            containing one parallel pair per row.

    Raises:
        ValueError: If src_path and tgt_path have different number of lines.
        FileNotFoundError: If either file does not exist.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     en = Path(tmp) / 'en.txt'
        ...     es = Path(tmp) / 'es.txt'
        ...     _ = en.write_text('hello world\\ngood morning\\n')
        ...     _ = es.write_text('hola mundo\\nbuenos dias\\n')
        ...     df = parallel_txt_to_dataframe(en, es)
        >>> list(df.columns)
        ['src', 'tgt']
        >>> len(df)
        2
    """
    cfg = config if config is not None else get_default_config()
    src_col = src_col if src_col is not None else cfg.src_col
    tgt_col = tgt_col if tgt_col is not None else cfg.tgt_col

    src_path = Path(src_path)
    tgt_path = Path(tgt_path)
    src_lines, tgt_lines = read_lines(src_path), read_lines(tgt_path)
    if len(src_lines) != len(tgt_lines):
        raise ValueError(
            f"Parallel files have different number of lines: {src_path} ({len(src_lines)}), {tgt_path} ({len(tgt_lines)})"
        )
    pairs = []
    for s, t in zip(src_lines, tgt_lines):
        pairs.append({src_col: s.strip(), tgt_col: t.strip()})
    return pd.DataFrame(pairs)


def load_data(filepath: Path | str, format: str | None = None) -> pd.DataFrame:
    """Load a single structured data file containing src/tgt columns.

    Supports multiple file formats and automatically detects format from file
    extension if not explicitly specified. Single-file inputs only; for
    parallel .txt corpora, use parallel_txt_to_dataframe first.

    Args:
        filepath (Path | str): Path to the data file.
        format (str, optional): File format ('tsv', 'csv', 'parquet', 'json').
            If None, inferred from file extension. Defaults to None.

    Returns:
        pd.DataFrame: Loaded data with src/tgt columns. TSV and CSV cells are
        always text, exactly as written: a sentence reading "NA" or "1984" stays
        that string, and a blank cell is an empty string.

    Raises:
        ValueError: If format is 'txt' (must use parallel_txt_to_dataframe),
            or if format is unsupported.
        FileNotFoundError: If filepath does not exist.

    Examples:
        Format is taken from the extension unless you say otherwise.

        >>> df = load_data('data.tsv')                    # doctest: +SKIP
        >>> df = load_data('data.csv', format='csv')      # doctest: +SKIP
        >>> df = load_data('data.parquet')                # doctest: +SKIP
    """
    filepath = Path(filepath)
    if format is None:
        format = filepath.suffix.lstrip(".")
    # Every cell is text. By default pandas reads "NA", "null" or "None" as missing, so such a
    # sentence vanished without a word, and reads a column of numbers as numbers.
    if format == "tsv":
        return pd.read_csv(filepath, sep="\t", dtype=str, keep_default_na=False)
    elif format == "csv":
        return pd.read_csv(filepath, dtype=str, keep_default_na=False)
    elif format == "parquet":
        return pd.read_parquet(filepath)
    elif format == "json":
        return pd.read_json(filepath, lines=True)
    elif format == "txt":
        raise ValueError(
            "Single-file 'txt' format is not supported. Convert parallel txt files to a DataFrame first using parallel_txt_to_dataframe."
        )
    else:
        raise ValueError(f"Unsupported format: {format}")


def save_data(df: pd.DataFrame, filepath: Path | str, format: str | None = None):
    """Save a DataFrame to disk in the specified format.

    Creates parent directories as needed. Automatically detects format from
    file extension if not explicitly specified. Prints a confirmation message
    with record count and output path.

    Args:
        df (pd.DataFrame): DataFrame to save with src/tgt columns.
        filepath (Path | str): Destination file path.
        format (str, optional): Output format ('tsv', 'csv', 'parquet', 'json').
            If None, inferred from file extension. Defaults to None.

    Raises:
        ValueError: If format is unsupported.

    Examples:
        >>> import pandas as pd
        >>> import tempfile
        >>> from pathlib import Path
        >>> frame = pd.DataFrame({'src': ['hello'], 'tgt': ['hola']})
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     save_data(frame, Path(tmp) / 'output.tsv')
        Saved 1 records to ...output.tsv
    """
    filepath = Path(filepath)
    if format is None:
        format = filepath.suffix.lstrip(".")
    filepath.parent.mkdir(parents=True, exist_ok=True)
    if format == "tsv":
        df.to_csv(filepath, sep="\t", index=False)
    elif format == "csv":
        df.to_csv(filepath, index=False)
    elif format == "parquet":
        df.to_parquet(filepath, index=False)
    elif format == "json":
        df.to_json(filepath, orient="records", lines=True)
    else:
        raise ValueError(f"Unsupported format: {format}")
    print(f"Saved {len(df)} records to {filepath}")


def split_data(
    df: pd.DataFrame,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
    seed: int | None = None,
    config: Config | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train, validation, and test sets.

    Shuffles the entire DataFrame using the provided seed for reproducibility,
    then partitions by ratio. Test set is the remainder after train and val.

    Args:
        df (pd.DataFrame): Input DataFrame to split.
        train_ratio (float, optional): Fraction of data for training. Falls back
            to config.train_ratio if not provided. Defaults to None.
        val_ratio (float, optional): Fraction of data for validation. Falls back
            to config.val_ratio if not provided. Defaults to None.
            Remaining (1 - train_ratio - val_ratio) goes to test.
        seed (int, optional): Random seed for reproducibility. Falls back to
            config.seed if not provided. Defaults to None.
        config (Config, optional): Configuration object. If None, uses default
            config. Explicit parameters take priority over config values.

    Returns:
        tuple: (train_df, val_df, test_df) as pandas DataFrames.

    Examples:
        >>> import pandas as pd
        >>> frame = pd.DataFrame(
        ...     {'src': [f's{i}' for i in range(10)],
        ...      'tgt': [f't{i}' for i in range(10)]}
        ... )
        >>> train, val, test = split_data(frame, train_ratio=0.8, val_ratio=0.1)
        >>> len(train), len(val), len(test)
        (8, 1, 1)
    """
    cfg = config if config is not None else get_default_config()
    train_ratio = train_ratio if train_ratio is not None else cfg.train_ratio
    val_ratio = val_ratio if val_ratio is not None else cfg.val_ratio
    seed = seed if seed is not None else cfg.seed

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    return train_df, val_df, test_df


def split_exact(
    df: pd.DataFrame,
    n_val: int,
    n_test: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train, validation and test sets of exact sizes.

    Assignments specify held-out sets by count ("2,000 validation and 2,000 test pairs"),
    which :func:`split_data`'s ratios cannot express exactly. Everything not held out is
    training data.

    The shuffle is seeded and nothing else is random, so the same seed on the same rows
    gives the same test set every time: the only way a score measured tomorrow is
    comparable with one measured today.

    Args:
        df (pd.DataFrame): The rows to split.
        n_val (int): Validation rows.
        n_test (int): Test rows.
        seed (int): Seed for the shuffle. Required rather than defaulted, because an
            unseeded split silently changes the test set on every run.

    Returns:
        tuple: ``(train_df, val_df, test_df)``, each with a fresh 0-based index.

    Raises:
        ValueError: If the held-out sets would leave no training rows.

    Examples:
        >>> import pandas as pd
        >>> frame = pd.DataFrame({'src': [f's{i}' for i in range(10)],
        ...                       'tgt': [f't{i}' for i in range(10)]})
        >>> train, val, test = split_exact(frame, n_val=2, n_test=3, seed=0)
        >>> len(train), len(val), len(test)
        (5, 2, 3)
        >>> list(split_exact(frame, 2, 3, seed=0)[2].src) == list(test.src)
        True
    """
    if n_val + n_test >= len(df):
        raise ValueError(
            f"{n_val} validation + {n_test} test rows leaves no training rows "
            f"from {len(df)}"
        )
    # Test first, then validation: the order the A8 kickoff notebook used before this
    # function existed, so a seed gives the same test set either way.
    order = np.random.default_rng(seed).permutation(len(df))
    test_df = df.iloc[order[:n_test]].reset_index(drop=True)
    val_df = df.iloc[order[n_test : n_test + n_val]].reset_index(drop=True)
    train_df = df.iloc[order[n_test + n_val :]].reset_index(drop=True)
    return train_df, val_df, test_df


# (No train_test_split alias here; use `split_data`.)


def preprocess_base(
    raw_data_file: Path | None = None,
    train_file: Path | None = None,
    val_file: Path | None = None,
    test_file: Path | None = None,
    src_col: str | None = None,
    tgt_col: str | None = None,
    data_format: str | None = None,
    train_ratio: float | None = None,
    val_ratio: float | None = None,
    seed: int | None = None,
    config: Config | None = None,
):
    """Execute base preprocessing pipeline on raw data.

    Loads raw data from raw_data_file, renames columns if needed
    (auto-detects 2-column format), and splits into train/val/test using
    split_data(). Saves each split to its configured path.

    Args:
        raw_data_file (Path, optional): Path to raw data file. Falls back to
            config.raw_data_file if not provided. Defaults to None.
        train_file (Path, optional): Output path for training data. Falls back
            to config.train_file if not provided. Defaults to None.
        val_file (Path, optional): Output path for validation data. Falls back
            to config.val_file if not provided. Defaults to None.
        test_file (Path, optional): Output path for test data. Falls back to
            config.test_file if not provided. Defaults to None.
        src_col (str, optional): Source column name. Falls back to
            config.src_col if not provided. Defaults to None.
        tgt_col (str, optional): Target column name. Falls back to
            config.tgt_col if not provided. Defaults to None.
        data_format (str, optional): Output format (tsv, csv, etc). Falls back
            to config.data_format if not provided. Defaults to None.
        train_ratio (float, optional): Fraction of data for training. Falls back
            to config.train_ratio if not provided. Defaults to None.
        val_ratio (float, optional): Fraction of data for validation. Falls back
            to config.val_ratio if not provided. Defaults to None.
        seed (int, optional): Random seed for splitting. Falls back to
            config.seed if not provided. Defaults to None.
        config (Config, optional): Configuration object. If None, uses default
            config. Explicit parameters take priority over config values.

    Raises:
        ValueError: If data does not have exactly 2 columns or cannot be renamed.

    Side Effects:
        - Prints diagnostic messages about column renaming and completion.
        - Creates train_file, val_file, test_file.
    """
    cfg = config if config is not None else get_default_config()
    raw_data_file = raw_data_file if raw_data_file is not None else cfg.raw_data_file
    train_file = train_file if train_file is not None else cfg.train_file
    val_file = val_file if val_file is not None else cfg.val_file
    test_file = test_file if test_file is not None else cfg.test_file
    src_col = src_col if src_col is not None else cfg.src_col
    tgt_col = tgt_col if tgt_col is not None else cfg.tgt_col
    data_format = data_format if data_format is not None else cfg.data_format
    train_ratio = train_ratio if train_ratio is not None else cfg.train_ratio
    val_ratio = val_ratio if val_ratio is not None else cfg.val_ratio
    seed = seed if seed is not None else cfg.seed

    if not raw_data_file.exists():
        print(f"Error: Raw data file not found at {raw_data_file}")
        print(
            f"Create a TSV/CSV file with columns '{src_col}' and '{tgt_col}' at that "
            "path, or pass raw_data_file= explicitly. For parallel .txt corpora, "
            "convert with preprocessing.base.parallel_txt_to_dataframe first."
        )
        return
    df = load_data(raw_data_file)
    if src_col not in df.columns or tgt_col not in df.columns:
        if len(df.columns) == 2:
            print(f"Renaming columns {df.columns.tolist()} to {src_col}, {tgt_col}")
            df.columns = [src_col, tgt_col]
        else:
            raise ValueError(f"Data must have columns '{src_col}' and '{tgt_col}'")
    train, val, test = split_data(
        df, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed
    )
    save_data(train, train_file, data_format)
    save_data(val, val_file, data_format)
    save_data(test, test_file, data_format)
    print("Base preprocessing complete.")
