"""Evaluation utilities for assessing translation quality.

This module provides functions for computing standard machine translation metrics
including BLEU, chrF, and TER using the sacrebleu library. These metrics allow
objective assessment of translation quality beyond simple loss values.

Typical usage:
    >>> from torchlingo.evaluation import compute_bleu, evaluate_model
    >>> predictions = ["Hello world", "How are you"]
    >>> references = ["Hello world", "How are you doing"]
    >>> bleu = compute_bleu(predictions, references)
    >>> print(f"BLEU: {bleu.score:.2f}")
    BLEU: 0.00

Read that zero before trusting any BLEU number you compute. One prediction is
*exactly* right and the other is close, yet the score is zero.

Standard BLEU is a geometric mean of 1- to 4-gram precisions, and a geometric
mean is zero if any term is zero. These sentences are two and three words long,
so they contain no 4-grams to match, the 4-gram precision is zero, and the whole
score collapses regardless of how good the translations are.

BLEU is a **corpus-level** metric. On a few short sentences it is not merely
noisy, it is meaningless. Use it on a real test set of hundreds of sentences, or
use `compute_chrf`, which scores character n-grams and degrades gracefully on
short text.
"""

import collections
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

import sacrebleu
import torch

from .data_processing.vocab import BaseVocab

COMET_MODEL = "Unbabel/wmt22-comet-da"

# Plain chrF, sacreBLEU's own default: characters only. Every chrF this module reports
# uses this one value, so two numbers called chrF are always comparable. Word n-grams
# (chrF++, word_order=2) also depend on spaces, which many languages do not write.
CHRF_WORD_ORDER = 0


def bleu_tokenizer(no_spaces: bool) -> str:
    """The sacreBLEU tokenizer for a language: spBLEU's without spaces, else the default.

    SacreBLEU's default tokenizer splits on spaces, so a language written without them
    becomes one long "word", and BLEU says little. FLORES-200's tokenizer, spBLEU, does not
    depend on spaces.

    Args:
        no_spaces: Whether the language is written without spaces.

    Returns:
        ``"flores200"`` or ``"13a"``, for the ``tokenize`` argument of :func:`compute_bleu`
        and :func:`paired_bootstrap`.

    Examples:
        >>> bleu_tokenizer(True), bleu_tokenizer(False)
        ('flores200', '13a')
    """
    return "flores200" if no_spaces else "13a"


def bleu_name(no_spaces: bool) -> str:
    """How to name the BLEU :func:`bleu_tokenizer` gives, in a report.

    Args:
        no_spaces: Whether the language is written without spaces.

    Returns:
        The name.

    Examples:
        >>> bleu_name(True)
        'spBLEU (flores200)'
    """
    return "spBLEU (flores200)" if no_spaces else "SacreBLEU, default tokenizer"


_COMET_INSTALL = (
    "COMET is not installed. In Colab, install it as the course notebooks do (A14's "
    "COMET cell): its other requirements first, then `%pip install --no-deps "
    "unbabel-comet`, because a plain install replaces Colab's numpy. Elsewhere: "
    "pip install unbabel-comet."
)

_COMET_WONT_LOAD = (
    "COMET is installed but will not load in this session, usually because its install "
    "replaced a package this session had already imported, such as transformers. Score "
    "with comet_scores_in_new_process, which starts from what is on disk. Installing "
    "again will not help."
)

# Each job this prints as it finishes; the caller shows these lines and no others.
_COMET_PROGRESS = "COMET scored "

# Loaded COMET models by name: loading one takes most of a minute, so it happens once.
_comet_models: dict[str, Any] = {}


def _char_tokenize(text: str) -> str:
    """Tokenize text at character level by inserting spaces.

    Args:
        text: Input text.

    Returns:
        Character-tokenized text with spaces between each character.
    """
    text = text.replace(" ", "")  # Remove existing spaces
    return " ".join(list(text))


def _as_reference_streams(
    references: list[str] | list[list[str]],
) -> list[list[str]]:
    """Reshape references into the *streams* sacreBLEU's corpus metrics expect.

    This is the shape that everyone gets wrong once. The natural way to hold
    references is one list per sentence::

        [["ref for sentence 1"], ["ref for sentence 2"]]

    sacreBLEU wants the transpose -- one list per *reference slot*, each
    running the length of the corpus::

        [["ref for sentence 1", "ref for sentence 2"]]

    Pass the first shape and sacreBLEU reads it as two separate reference
    streams holding one sentence each, scores against that, and returns a
    number rather than an error. ``compute_chrf`` and ``compute_ter`` did
    exactly that: on a three-sentence corpus chrF read 54.85 where the truth
    was 67.91, and TER read 50.00 where the truth was 25.00. Nothing noticed,
    because nothing used them.

    Hence one helper rather than the same transposition written three times.

    Args:
        references: Either one reference per sentence, or a list of
            equally-sized reference lists, one per sentence.

    Returns:
        list[list[str]]: Reference streams, ready for ``corpus_*``.

    Raises:
        ValueError: If sentences carry differing numbers of references, which
            sacreBLEU cannot represent and would otherwise silently truncate.

    Example:
        >>> _as_reference_streams(["a", "b"])
        [['a', 'b']]
        >>> _as_reference_streams([["a1", "a2"], ["b1", "b2"]])
        [['a1', 'b1'], ['a2', 'b2']]
    """
    if not references:
        return [[]]
    if isinstance(references[0], str):
        return [list(references)]

    counts = {len(refs) for refs in references}
    if len(counts) > 1:
        raise ValueError(
            "every sentence must carry the same number of references; got "
            f"{sorted(counts)}"
        )
    return [list(slot) for slot in zip(*references)]


def compute_bleu(
    predictions: list[str],
    references: list[str] | list[list[str]],
    lowercase: bool = False,
    tokenize: str = "13a",
    tokenization: str = "word",
) -> sacrebleu.metrics.bleu.BLEUScore:
    """Compute corpus-level BLEU score for translations.

    Uses sacrebleu's implementation of BLEU (Papineni et al., 2002), which is
    the standard metric for machine translation evaluation. BLEU measures n-gram
    overlap between predictions and references, with scores from 0-100 (higher is better).

    **Always report ``.signature`` next to ``.score``.** BLEU is notoriously
    sensitive to tokenization, so the same translations can score several points
    apart under different settings. A bare "BLEU 26" is not comparable to
    anyone else's BLEU 26, and is not reproducible by someone who was not there
    -- which is why sacreBLEU defines a signature at all. This function attaches
    it to the result so there is nothing extra to remember.

    Args:
        predictions: List of predicted translations (one string per sample).
        references: List of reference translations. Can be either:
            - List[str]: Single reference per sample
            - List[List[str]]: Multiple references per sample
        lowercase: If True, lowercase both predictions and references before scoring.
        tokenize: sacreBLEU's tokenizer: "13a" (default), "flores200" (spBLEU, for a
            language written without spaces), "intl", "zh", "ja-mecab", "none". Choose it
            with :func:`bleu_tokenizer`, so it matches the BLEU your other numbers used.
        tokenization: "word" (default) scores with ``tokenize`` as given. "char" splits
            every sentence into characters first and scores those, overriding ``tokenize``;
            the signature then says ``tokenization:char``.

    Returns:
        BLEUScore with ``.score`` (0-100), detailed n-gram statistics, and a
        ``.signature`` string recording how the score was produced.

    Raises:
        ValueError: If ``tokenization`` is not "word" or "char". "auto" was the default
            through 0.2.10: it switched to characters on finding one Chinese, Japanese, Thai,
            Lao, Khmer or Burmese character in the first ten references, and then ignored
            ``tokenize``. One Chinese name in an English test set scored all of it by
            characters, with no error.

    Example:
        >>> preds = ["The cat sat on the mat", "Hello world"]
        >>> refs = ["A cat sat on a mat", "Hello world"]
        >>> result = compute_bleu(preds, refs)
        >>> print(f"BLEU: {result.score:.2f}")
        BLEU: 35.36

        Report the signature with it. ``tok:13a`` is the part that most often
        explains why two BLEU numbers disagree:

        The trailing version is elided here so a sacreBLEU upgrade does not
        break this example -- but do not elide it when reporting a score, since
        the metric's own version is part of what makes it reproducible:

        >>> print(result.signature)
        nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:...

        Character-level tokenization for CJK is applied by TorchLingo before
        sacreBLEU sees the text, so the signature records it explicitly rather
        than reporting the ``tok:none`` that sacreBLEU alone would show:

        >>> preds_zh = ["你好世界"]
        >>> refs_zh = ["你好世界"]
        >>> result = compute_bleu(preds_zh, refs_zh, tokenization="char")
        >>> print(f"BLEU: {result.score:.2f}")
        BLEU: 100.00
        >>> "tokenization:char" in result.signature
        True
    """
    # Ensure references are in the format sacrebleu expects
    if references and isinstance(references[0], str):
        # Single reference: convert to List[List[str]]
        references = [[ref] for ref in references]

    # The caller chooses; nothing here guesses from the text. The guess this replaced
    # overrode an explicit `tokenize`, breaking the rule that an explicit argument wins.
    if tokenization not in ("word", "char"):
        raise ValueError(
            f'tokenization must be "word" or "char", got {tokenization!r}. For a language '
            "written without spaces, pass tokenize=bleu_tokenizer(written_without_spaces("
            "references)) instead, as the course notebooks do."
        )
    use_char_tokenization = tokenization == "char"

    # Apply character tokenization if asked for
    if use_char_tokenization:
        predictions = [_char_tokenize(p) for p in predictions]
        references = [
            [_char_tokenize(ref) for ref in ref_list] for ref_list in references
        ]
        # Use 'none' tokenizer since we've already tokenized at char level
        tokenize = "none"

    # Shared with compute_chrf and compute_ter, so the three cannot disagree
    # about what a reference list means. They did: see _as_reference_streams.
    transposed_refs = _as_reference_streams(references)

    # Use metrics.BLEU class (newer API)
    bleu_metric = sacrebleu.metrics.BLEU(lowercase=lowercase, tokenize=tokenize)
    bleu_result = bleu_metric.corpus_score(predictions, transposed_refs)

    # Attach the signature to the score. sacreBLEU keeps them on separate
    # objects -- the metric knows its settings, the score does not -- so a
    # caller who only holds the result has no way to say how it was produced.
    # That is the whole failure the signature exists to prevent, so we close it
    # here rather than asking every caller to remember.
    signature = bleu_metric.get_signature()

    # When char tokenization is used we tokenize the text ourselves and hand
    # sacreBLEU `tokenize="none"`, so its signature would honestly report
    # `tok:none` and thereby hide the step that actually happened. A signature
    # that omits a tokenization decision is worse than no signature, because it
    # invites a comparison that is not valid. Record it.
    if use_char_tokenization:
        signature.update("tokenization", "char")

    bleu_result.signature = str(signature)
    return bleu_result


def compute_chrf(
    predictions: list[str],
    references: list[str] | list[list[str]],
    word_order: int = CHRF_WORD_ORDER,
) -> sacrebleu.metrics.CHRF:
    """Compute corpus-level chrF score for translations.

    chrF (character n-gram F-score) is more robust to morphological differences
    and works better for morphologically rich languages than BLEU. Scores range
    from 0-100 (higher is better).

    Args:
        predictions: List of predicted translations.
        references: List of reference translations (single or multiple per sample).
        word_order: Include word n-grams up to this order. The default, 0, is
            plain chrF, characters only, as in sacreBLEU. 2 gives chrF++; a score
            from it is not comparable with a plain chrF.

    Returns:
        CHRF object with ``.score`` (0-100) and a ``.signature`` string recording
        how the score was produced, including ``nw:`` for ``word_order``.

    Example:
        >>> preds = ["Le chat est assis", "Bonjour"]
        >>> refs = ["Le chat s'est assis", "Bonjour monde"]
        >>> result = compute_chrf(preds, refs)
        >>> print(f"chrF: {result.score:.2f}")
        chrF: 60.24

        An old reference-shape bug once made this example read too high: the
        wrong number was documented and nothing noticed, because nothing called
        this function. See :func:`_as_reference_streams`.

        chrF is the metric to reach for on short text, where BLEU collapses:

        >>> compute_chrf(["Hello world"], ["Hello world"]).score
        100.0
        >>> compute_bleu(["Hello world"], ["Hello world"]).score
        0.0

        The signature declares ``word_order``, which is the setting most likely to
        make two chrF numbers incomparable:

        >>> "nw:0" in compute_chrf(["Hello world"], ["Hello world"]).signature
        True
        >>> "nw:2" in compute_chrf(["a b"], ["a c"], word_order=2).signature
        True
    """
    # The class API rather than `corpus_chrf`, for the signature. The functional
    # form returns a score with no way back to the metric that produced it, so
    # `get_signature()` is unreachable from it.
    chrf_metric = sacrebleu.metrics.CHRF(word_order=word_order)
    chrf_result = chrf_metric.corpus_score(
        predictions, _as_reference_streams(references)
    )

    # chrF needs its signature MORE than BLEU does. Until Nov 2026 `word_order`
    # defaulted to 2 here and to 0 in sacreBLEU, and that one undeclared parameter
    # caused two separate confusions in this repository: a correct implementation
    # judged broken by 0.45 points against the wrong baseline, and a bug note
    # stating the right value beside a snippet returning the wrong one. The
    # signature says `nw:`, so neither can recur silently.
    chrf_result.signature = str(chrf_metric.get_signature())
    return chrf_result


def sentence_chrf(predictions: list[str], references: list[str]) -> list[float]:
    """Score each translation on its own, with the same chrF as :func:`compute_chrf`.

    Use this to rank or compare single sentences. The scores are for one sentence
    each, so they do not average to the corpus score, which pools the counts.

    Args:
        predictions: List of predicted translations.
        references: One reference for each prediction.

    Returns:
        Each sentence's chrF, 0-100, in order.

    Raises:
        ValueError: If the two lists differ in length.

    Example:
        >>> sentence_chrf(["Hello world", "abc"], ["Hello world", "xyz"])
        [100.0, 0.0]
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"sentence_chrf needs one reference per translation; got "
            f"{len(predictions)} translations and {len(references)} references."
        )
    metric = sacrebleu.metrics.CHRF(word_order=CHRF_WORD_ORDER)
    return [
        metric.sentence_score(prediction, [reference]).score
        for prediction, reference in zip(predictions, references)
    ]


def compute_ter(
    predictions: list[str],
    references: list[str] | list[list[str]],
    normalized: bool = False,
) -> sacrebleu.metrics.TER:
    """Compute corpus-level TER (Translation Error Rate) score.

    TER measures the minimum number of edits (insertions, deletions, substitutions,
    shifts) needed to transform predictions into references, per 100 reference words.
    Lower scores are better and 0 is perfect. There is no upper limit: a translation
    much longer than its reference can need more than 100.

    Args:
        predictions: List of predicted translations.
        references: List of reference translations (single or multiple per sample).
        normalized: If True, split punctuation from words and decode XML entities
            before comparing. TER lowercases either way, and removes no punctuation.

    Returns:
        TER object with ``.score`` (lower is better) and a ``.signature``
        string recording how the score was produced.

    Example:
        Note the direction: TER is an error rate, so **lower is better** and a
        perfect translation scores 0.

        >>> preds = ["Hello world", "How are you"]
        >>> refs = ["Hello world", "How are you doing"]
        >>> print(f"TER: {compute_ter(preds, refs).score:.2f}")
        TER: 16.67

        >>> print(f"TER: {compute_ter(refs, refs).score:.2f}")
        TER: 0.00

        That first example is chosen to discriminate. The previous one here
        scored 80.00 both correctly and under the old reference-shape bug, so
        it could never have caught it; this one reads 16.67 correctly and 0.00
        when the references are misread.

        TER lowercases by default and BLEU does not, which the signature is the
        only place to find out:

        >>> "case:lc" in compute_ter(preds, refs).signature
        True
        >>> "case:mixed" in compute_bleu(preds, refs).signature
        True
    """
    # Class API for the signature, as in compute_chrf above.
    ter_metric = sacrebleu.metrics.TER(normalized=normalized)
    ter_result = ter_metric.corpus_score(predictions, _as_reference_streams(references))

    # TER's signature records `norm`, `punct` and `asian`, all of which change the
    # score and none of which are visible in the number. It also records
    # `case:lc` -- TER lowercases by default where BLEU does not, so a TER and a
    # BLEU quoted side by side were computed on differently-cased text. A reader
    # cannot know that from two bare numbers.
    ter_result.signature = str(ter_metric.get_signature())
    return ter_result


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader | None = None,
    src_vocab: BaseVocab | None = None,
    tgt_vocab: BaseVocab | None = None,
    device: torch.device | None = None,
    decode_strategy: str = "greedy",
    beam_size: int = 5,
    max_decode_length: int | None = None,
    lowercase: bool = False,
    compute_chrf_score: bool = True,
    compute_ter_score: bool = False,
    tokenize: str = "13a",
    tokenization: str = "word",
    src_sentences: list | None = None,
    tgt_sentences: list | None = None,
    batch_size: int = 32,
    config: object | None = None,
) -> dict[str, float]:
    """Evaluate a trained model on a dataset using multiple metrics.

    Generates translations for all samples and computes BLEU, chrF, and
    optionally TER scores against reference translations.

    Important:
        ``decode_strategy`` defaults to ``"greedy"``. Greedy decoding is fast
        but usually scores lower than beam search, so a BLEU figure produced
        with the defaults is **not** this model's best achievable score. Pass
        ``decode_strategy="beam"`` when reporting results, and say which you
        used -- comparing a greedy BLEU against a published beam BLEU is not a
        like-for-like comparison.

    Args:
        model: Trained seq2seq model (Transformer or LSTM).
        dataloader: DataLoader yielding (src, tgt) batches.
            Alternative: provide src_sentences and tgt_sentences directly.
        src_vocab: Source vocabulary for encoding/decoding.
        tgt_vocab: Target vocabulary for encoding/decoding.
        device: Torch device. Defaults to CUDA if available, else CPU.
        decode_strategy: "greedy" or "beam" search decoding. Defaults to
            "greedy"; see the note above before reporting scores.
        beam_size: Beam width for beam search (ignored if greedy).
        max_decode_length: Maximum length for generated translations.
        lowercase: If True, lowercase before computing BLEU.
        compute_chrf_score: Whether to compute chrF score (recommended).
        compute_ter_score: Whether to compute TER score (slower).
        tokenize: sacreBLEU's tokenizer for BLEU, as in :func:`compute_bleu`; choose it
            with :func:`bleu_tokenizer`.
        tokenization: "word" (default) or "char", as in :func:`compute_bleu`.
        src_sentences: List of source sentences (alternative to dataloader).
        tgt_sentences: List of target sentences (alternative to dataloader).
        batch_size: Batch size when using src_sentences/tgt_sentences.
        config: TorchLingo Config object.

    Returns:
        Dictionary with metric scores:
            - "bleu" or "bleu_char": BLEU score (0-100)
            - "chrf": chrF score (0-100) if compute_chrf_score=True
            - "ter": TER score (0-100, lower is better) if compute_ter_score=True

    Example:
        Needs a trained model and vocabularies, so this one is illustrative
        rather than executable.

        >>> scores = evaluate_model(              # doctest: +SKIP
        ...     model, src_sentences=src_texts, tgt_sentences=tgt_texts,
        ...     src_vocab=src_vocab, tgt_vocab=tgt_vocab,
        ...     tokenize=bleu_tokenizer(written_without_spaces(tgt_texts)),
        ... )
        >>> print(f"BLEU: {scores['bleu']:.2f}")  # doctest: +SKIP
    """
    from .config import get_default_config
    from .inference import translate_batch

    # Resolve from config rather than carrying a literal. This function used to
    # default to 200 while every decoder defaulted to 100, so the same model
    # scored differently through here than through a decoder called directly, on
    # any target between the two lengths.
    cfg = config if config is not None else get_default_config()
    if max_decode_length is None:
        max_decode_length = cfg.max_decode_length

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model = model.to(device)

    predictions = []
    references = []

    # Use src_sentences/tgt_sentences if provided (recommended)
    if src_sentences is not None and tgt_sentences is not None:
        references = list(tgt_sentences)

        # Translate in batches
        with torch.no_grad():
            for i in range(0, len(src_sentences), batch_size):
                batch_src = src_sentences[i : i + batch_size]

                batch_translations = translate_batch(
                    model=model,
                    sentences=batch_src,
                    src_vocab=src_vocab,
                    tgt_vocab=tgt_vocab,
                    decode_strategy=decode_strategy,
                    beam_size=beam_size,
                    max_len=max_decode_length,
                    device=device,
                    config=config,
                )

                predictions.extend(batch_translations)

    # Fallback to dataloader (legacy support, but limited)
    elif dataloader is not None:
        # Note: This only works if you can decode the source tensors back to text
        # For robust evaluation, use src_sentences/tgt_sentences instead
        with torch.no_grad():
            for src_batch, tgt_batch in dataloader:
                # Decode references
                for tgt_seq in tgt_batch:
                    ref_tokens = [
                        idx.item()
                        for idx in tgt_seq
                        if idx.item()
                        not in [tgt_vocab.pad_idx, tgt_vocab.sos_idx, tgt_vocab.eos_idx]
                    ]
                    ref_text = tgt_vocab.decode(ref_tokens)
                    references.append(ref_text)

                # Decode source to text for translation
                src_texts = []
                for src_seq in src_batch:
                    src_tokens = [
                        idx.item()
                        for idx in src_seq
                        if idx.item()
                        not in [src_vocab.pad_idx, src_vocab.sos_idx, src_vocab.eos_idx]
                    ]
                    src_text = src_vocab.decode(src_tokens)
                    src_texts.append(src_text)

                # Translate
                batch_translations = translate_batch(
                    model=model,
                    sentences=src_texts,
                    src_vocab=src_vocab,
                    tgt_vocab=tgt_vocab,
                    decode_strategy=decode_strategy,
                    beam_size=beam_size,
                    max_len=max_decode_length,
                    device=device,
                    config=config,
                )

                predictions.extend(batch_translations)
    else:
        raise ValueError(
            "Must provide either dataloader or src_sentences+tgt_sentences"
        )

    results = {}

    bleu_result = compute_bleu(
        predictions,
        references,
        lowercase=lowercase,
        tokenize=tokenize,
        tokenization=tokenization,
    )

    # Character BLEU gets its own name, so it is never compared with word BLEU by mistake.
    if tokenization == "char":
        results["bleu_char"] = bleu_result.score
    else:
        results["bleu"] = bleu_result.score

    if compute_chrf_score:
        chrf_result = compute_chrf(predictions, references)
        results["chrf"] = chrf_result.score

    if compute_ter_score:
        ter_result = compute_ter(predictions, references)
        results["ter"] = ter_result.score

    return results


def save_translations(
    predictions: list[str],
    references: list[str] | None = None,
    output_path: str | Path = "translations.txt",
    include_metrics: bool = True,
) -> None:
    """Save predictions and optionally references to a file.

    Args:
        predictions: List of predicted translations.
        references: Optional list of reference translations.
        output_path: Path to save translations.
        include_metrics: If True and references provided, append BLEU score.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     save_translations(
        ...         predictions=["Hello world", "Goodbye"],
        ...         references=["Hello there", "Bye"],
        ...         output_path=Path(tmp) / "translations.txt",
        ...     )
        Translations saved to ...translations.txt
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for i, pred in enumerate(predictions):
            f.write(f"Prediction {i + 1}: {pred}\n")
            if references:
                f.write(f"Reference {i + 1}:  {references[i]}\n")
            f.write("\n")

        if include_metrics and references:
            f.write("=" * 50 + "\n")
            f.write("METRICS\n")
            f.write("=" * 50 + "\n")

            bleu = compute_bleu(predictions, references)
            f.write(f"BLEU: {bleu.score:.2f}\n")

            chrf = compute_chrf(predictions, references)
            f.write(f"chrF: {chrf.score:.2f}\n")

    print(f"Translations saved to {output_path}")


class CometScores(NamedTuple):
    """What :func:`comet_score` returns: the system score and each sentence's."""

    system: float
    sentences: list[float]


def comet_score(
    sources: list[str],
    translations: list[str],
    references: list[str],
    model: str | Any = COMET_MODEL,
    batch_size: int = 64,
    gpus: int | None = None,
) -> CometScores:
    """Score translations with COMET, a learned metric that reads the source too.

    BLEU and chrF count overlapping words and characters; COMET is a neural
    model trained to predict how people rate a translation, given the source,
    the translation and a reference. It catches a fluent paraphrase that BLEU
    misses, but it was trained mostly on high-resource languages, so treat its
    scores *into* a low-resource language with care.

    COMET is an optional, heavy dependency, imported only when this runs. The
    first call downloads and loads the model (most of a minute); later calls
    with the same name reuse it.

    Args:
        sources: The source sentences.
        translations: The system's translations, one per source.
        references: The reference translations, one per source.
        model: A COMET model name from the Hugging Face Hub (default
            ``Unbabel/wmt22-comet-da``, which needs no token), or a model already
            loaded with ``comet.load_from_checkpoint``.
        batch_size: Sentences per batch.
        gpus: GPUs to use. Defaults to 1 if CUDA is available, else 0.

    Returns:
        A :class:`CometScores`: ``system``, the mean, and ``sentences``, one
        score per sentence, in order.

    Raises:
        ValueError: If the three lists differ in length.
        ImportError: If COMET is not installed, with how to install it; or if it
            is installed but will not load in this session, with what to do.

    Examples:
        >>> scores = comet_score(["Hallo Welt"], ["Hello world"],
        ...                      ["Hello, world"])          # doctest: +SKIP
        >>> round(scores.system, 2)                         # doctest: +SKIP
        0.95
    """
    if not len(sources) == len(translations) == len(references):
        raise ValueError(
            f"comet_score needs one translation and one reference per source; got "
            f"{len(sources)} sources, {len(translations)} translations and "
            f"{len(references)} references."
        )
    records = [
        {"src": s, "mt": m, "ref": r}
        for s, m, r in zip(sources, translations, references)
    ]
    return comet_score_records(records, model, batch_size, gpus)


def comet_score_records(
    records: list[dict[str, str]],
    model: str | Any = COMET_MODEL,
    batch_size: int = 64,
    gpus: int | None = None,
) -> CometScores:
    """Score COMET's own input records, for a metric that needs no reference.

    :func:`comet_score` builds these records from three lists and always has a reference.
    This takes them as COMET does, so a record without ``ref`` works, with a reference-free
    model such as ``Unbabel/wmt22-cometkiwi-da``.

    Args:
        records: One ``{"src": ..., "mt": ...}`` per sentence, with ``"ref"`` if the model
            uses references.
        model: As for :func:`comet_score`.
        batch_size: Sentences per batch.
        gpus: GPUs to use. Defaults to 1 if CUDA is available, else 0.

    Returns:
        A :class:`CometScores`.

    Raises:
        ImportError: If COMET is not installed, or will not load in this session.
        RuntimeError: If the model will not download, usually a license not yet accepted.
            COMET reports that as "not supported", which hides the cause.

    Examples:
        >>> records = [{"src": "Hallo Welt", "mt": "Hello world"}]
        >>> scores = comet_score_records(
        ...     records, "Unbabel/wmt22-cometkiwi-da")          # doctest: +SKIP
    """
    if isinstance(model, str):
        if model not in _comet_models:
            try:
                from comet import download_model, load_from_checkpoint
            except ImportError as missing:
                if importlib.util.find_spec("comet") is not None:
                    raise ImportError(_COMET_WONT_LOAD) from missing
                raise ImportError(_COMET_INSTALL) from missing
            try:
                _comet_models[model] = load_from_checkpoint(download_model(model))
            except KeyError as error:
                raise RuntimeError(
                    f"{model} did not download. Logged in, the usual cause is that this "
                    "Hugging Face account has not accepted its license: accept it at "
                    f"https://huggingface.co/{model} with the account the token belongs "
                    "to, then run this cell again."
                ) from error
        model = _comet_models[model]
    if gpus is None:
        gpus = 1 if torch.cuda.is_available() else 0
    # Two workers per GPU is COMET's own default. Without a GPU it would use none, and on
    # an Apple GPU machine COMET cannot run with none.
    out = model.predict(
        records,
        batch_size=batch_size,
        gpus=gpus,
        num_workers=2 * max(gpus, 1),
        progress_bar=False,
    )
    return CometScores(float(out.system_score), [float(x) for x in out.scores])


def comet_scores_in_new_process(
    jobs: dict[str, tuple[list[str], list[str], list[str]]],
    model: str = COMET_MODEL,
    batch_size: int = 64,
    gpus: int | None = None,
) -> dict[str, CometScores]:
    """Run :func:`comet_score` on several jobs, in a new Python process.

    Use this when COMET was installed after the session imported transformers, as
    in a notebook that loads NLLB first. COMET needs an older transformers than
    Colab ships, so its install changes the files on disk while the session still
    holds the newer version in memory, and importing COMET there fails. A new
    process has only what is on disk. All the jobs share it, so the model loads
    once, and each prints a line as it finishes.

    Args:
        jobs: For each name, its ``(sources, translations, references)``.
        model: A COMET model name from the Hugging Face Hub.
        batch_size: Sentences per batch.
        gpus: GPUs to use. Defaults to 1 if CUDA is available, else 0.

    Returns:
        Each job's :class:`CometScores`, under its name.

    Raises:
        ValueError: If a job's three lists differ in length.
        RuntimeError: If the new process fails, with the end of its output.

    Examples:
        >>> jobs = {"A14": (["Hallo Welt"], ["Hello world"], ["Hello, world"])}
        >>> scores = comet_scores_in_new_process(jobs)      # doctest: +SKIP
        >>> round(scores["A14"].system, 2)                  # doctest: +SKIP
        0.95
    """
    for name, (sources, translations, references) in jobs.items():
        if not len(sources) == len(translations) == len(references):
            raise ValueError(
                f"{name}: needs one translation and one reference per source; got "
                f"{len(sources)} sources, {len(translations)} translations and "
                f"{len(references)} references."
            )
    with tempfile.TemporaryDirectory() as folder:
        request, reply = Path(folder, "request.json"), Path(folder, "reply.json")
        request.write_text(
            json.dumps(
                {
                    "jobs": jobs,
                    "model": model,
                    "batch_size": batch_size,
                    "gpus": gpus,
                }
            ),
            encoding="utf-8",
        )
        code = (
            "from torchlingo.evaluation import _comet_worker; "
            f"_comet_worker({str(request)!r}, {str(reply)!r})"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        last_lines: collections.deque[str] = collections.deque(maxlen=20)
        for line in process.stdout:
            last_lines.append(line)
            if line.startswith(_COMET_PROGRESS):
                print(line, end="", flush=True)
        if process.wait() != 0:
            raise RuntimeError(
                "COMET failed in its new process. The end of its output:\n"
                + "".join(last_lines)
            )
        results = json.loads(reply.read_text(encoding="utf-8"))
    return {
        name: CometScores(system, sentences)
        for name, (system, sentences) in results.items()
    }


def _comet_worker(request: str, reply: str) -> None:
    """The new process's side of :func:`comet_scores_in_new_process`."""
    asked = json.loads(Path(request).read_text(encoding="utf-8"))
    results = {}
    for name, (sources, translations, references) in asked["jobs"].items():
        results[name] = comet_score(
            sources,
            translations,
            references,
            model=asked["model"],
            batch_size=asked["batch_size"],
            gpus=asked["gpus"],
        )
        print(f"{_COMET_PROGRESS}{name}: {results[name].system:.4f}", flush=True)
    Path(reply).write_text(json.dumps(results), encoding="utf-8")


def paired_bootstrap(
    systems: dict[str, list[str]],
    references: list[str],
    baseline: str | None = None,
    tokenize: str = "13a",
    n_samples: int = 1000,
) -> dict[str, dict[str, float | None]]:
    """BLEU and chrF for several systems, each with a 95% interval and a p against one.

    A difference of a point or two between two systems on a test set of a few
    hundred sentences can be luck: which sentences happened to be in the test
    set. The paired bootstrap resamples the test set ``n_samples`` times, scores
    every system on each resample, and reports how often the gap against the
    baseline vanishes. A small p (below 0.05, say) means the difference is
    unlikely to be luck. This is sacreBLEU's own test, seeded by sacreBLEU, so
    the same inputs give the same numbers.

    Two systems with identical outputs get p = 1 (no difference at all), where
    sacreBLEU would report its smallest p and call them different.

    Args:
        systems: Each system's name and its translations, in test-set order.
        references: One reference per test sentence.
        baseline: The system the others are tested against. Defaults to the
            first in ``systems``.
        tokenize: sacreBLEU's BLEU tokenizer: ``"13a"`` (its default) for
            languages written with spaces, ``"flores200"`` for spBLEU on those
            without.
        n_samples: Resamples of the test set.

    Returns:
        For each system, in the order given with the baseline first:
        ``bleu``, ``bleu_ci`` (the interval's half-width), ``bleu_p``, and the
        same three for chrF (character n-grams only, sacreBLEU's default), each
        rounded to four places so the result saves to JSON as shown. The
        baseline's p values are ``None``.

    Raises:
        ValueError: If there are fewer than two systems, the baseline is not one
            of them, or a system's translations and the references differ in
            length.

    Examples:
        >>> refs = ["the cat sat on the mat", "a dog ran in the park"] * 10
        >>> scores = paired_bootstrap(
        ...     {"mine": list(refs), "copy": list(refs), "short": ["the cat"] * 20},
        ...     refs, n_samples=100)
        >>> list(scores), scores["copy"]["bleu_p"], scores["mine"]["bleu_p"]
        (['mine', 'copy', 'short'], 1.0, None)
    """
    from sacrebleu.metrics import BLEU, CHRF
    from sacrebleu.significance import PairedTest

    if len(systems) < 2:
        raise ValueError("paired_bootstrap compares systems; give it at least two.")
    baseline = baseline if baseline is not None else next(iter(systems))
    if baseline not in systems:
        raise ValueError(
            f"baseline {baseline!r} is not one of the systems: {sorted(systems)}"
        )
    for name, hyps in systems.items():
        if len(hyps) != len(references):
            raise ValueError(
                f"{name!r} has {len(hyps)} translations for {len(references)} "
                "references."
            )
    names = [baseline] + [n for n in systems if n != baseline]
    metrics = {
        "BLEU": BLEU(tokenize=tokenize),
        "chrF": CHRF(word_order=CHRF_WORD_ORDER),
    }
    _, result = PairedTest(
        [(n, list(systems[n])) for n in names],
        metrics,
        [list(references)],
        test_type="bs",
        n_samples=n_samples,
    )()
    bleu, chrf = (result[key] for key in result if key != "System")

    def number(x: Any) -> float | None:
        return None if x is None else round(float(x), 4)

    scores = {
        n: {
            "bleu": number(b.score),
            "bleu_ci": number(b.ci),
            "bleu_p": number(b.p_value),
            "chrf": number(c.score),
            "chrf_ci": number(c.ci),
            "chrf_p": number(c.p_value),
        }
        for n, b, c in zip(names, bleu, chrf)
    }
    for n in names[1:]:
        if list(systems[n]) == list(systems[baseline]):
            scores[n].update(bleu_p=1.0, chrf_p=1.0)
    return scores


def format_scores(
    scores: dict[str, dict[str, float | None]],
    comet: dict[str, float] | None = None,
) -> str:
    """Lay out :func:`paired_bootstrap`'s result as a table, one system a line.

    Args:
        scores: What :func:`paired_bootstrap` returned (or the same read back
            from JSON).
        comet: Optionally, each system's COMET score, as
            ``comet_score(...).system``; a system missing from it shows
            "not scored".

    Returns:
        The table, as text to print.

    Examples:
        >>> print(format_scores(
        ...     {"A14": {"bleu": 30.1, "bleu_ci": 1.2, "bleu_p": None,
        ...              "chrf": 55.0, "chrf_ci": 0.9, "chrf_p": None},
        ...      "A9": {"bleu": 22.4, "bleu_ci": 1.1, "bleu_p": 0.001,
        ...             "chrf": 48.2, "chrf_ci": 1.0, "chrf_p": 0.001}},
        ...     comet={"A14": 0.8123}))
        A14   BLEU  30.10 +/- 1.20  chrF  55.00 +/- 0.90  COMET 0.8123
        A9    BLEU  22.40 +/- 1.10  chrF  48.20 +/- 1.00  COMET not scored   p = 0.001 (BLEU), 0.001 (chrF)
    """
    width = max(len(name) for name in scores) + 2
    lines = []
    for name, s in scores.items():
        line = (
            f"{name:<{width}}BLEU {s['bleu']:6.2f} +/- {s['bleu_ci']:<5.2f} "
            f"chrF {s['chrf']:6.2f} +/- {s['chrf_ci']:<5.2f}"
        )
        if comet is not None:
            value = comet.get(name)
            line += f"  COMET {'not scored' if value is None else f'{value:.4f}'}"
        if s.get("bleu_p") is not None:
            line += f"   p = {s['bleu_p']:.3f} (BLEU), {s['chrf_p']:.3f} (chrF)"
        lines.append(line.rstrip())
    return "\n".join(lines)
