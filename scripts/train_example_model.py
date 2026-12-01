"""Train the small en-es model the real-data tutorial loads.

Run:
    python scripts/train_example_model.py

Trains on `data/example.tsv`, held out **by talk** so the evaluation set is
genuinely unseen text rather than neighbouring sentences from talks the model
already memorized. Writes a SentencePiece model and a checkpoint under
`data/pretrained/`, both small enough to commit.

This exists because every tutorial before it trained on a dozen toy phrases, so
a student could finish the whole sequence without once seeing a model translate
a sentence it had not been trained on.

Note:
    The resulting model is **far from good**. 64,311 sentence pairs and under half
    an hour of training buys output that is recognisably Spanish, often
    grammatical, and often wrong somewhere: greedy BLEU about 22 on the held-out
    talks. That is the honest result at this scale and the tutorial says so.
    Tuning until the numbers looked respectable would take far longer than a
    tutorial should and would misrepresent what this much data can do.

    The CS 479 decks quote this checkpoint (its size, pairs, epochs, minutes,
    losses and BLEU), and tutorials 5 and 7, the decoding sweep and the Lecture
    8b, 8c and 18 notebooks read off it. So a retrain is announced in a hand-off
    to the Cowork session, so the slides follow, and keeps writing
    `trained_minutes` and `train_pairs`.
"""

import argparse
import random
import tempfile
import time
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from torch import optim
from torch.utils.data import DataLoader

from torchlingo.config import Config
from torchlingo.data_processing.batching import collate_fn
from torchlingo.data_processing.dataset import NMTDataset
from torchlingo.data_processing.vocab import SentencePieceVocab
from torchlingo.models import SimpleTransformer
from torchlingo.preprocessing.sentencepiece import train_sentencepiece
from torchlingo.training import train_model
from torchlingo.training_checkpoint import TrainingCheckpointer

CORPUS = Path("data/example.tsv")
OUT_DIR = Path("data/pretrained")

# How many trailing epochs to look at when deciding whether validation had
# flattened by the time the run ended, and how much per-epoch improvement still
# counts as "going somewhere".
#
# Calibrated against the three curves this corpus has actually produced:
#
#   20 epochs, 53.5k pairs   -0.0038/epoch   still improving -- and it was:
#                                            16 more epochs bought 2 BLEU
#   36 epochs, 53.5k pairs   -0.0019/epoch   flattened
#   36 epochs, 64.3k pairs   -0.0014/epoch   flattened
#
# 0.003 separates them with room on both sides. This is a heuristic for
# catching the egregious case -- a run that stopped well short -- not a
# convergence test.
STOPPING_WINDOW = 5
CONVERGED_DRIFT = 0.003


def split_by_talk(
    frame: pd.DataFrame,
    seed: int,
    val_talks: int,
    test_talks: int,
    pinned_test: set[str] | None = None,
):
    """Split along talk boundaries so held-out text is genuinely unseen.

    Args:
        frame (pd.DataFrame): Corpus carrying a ``talk`` column.
        seed (int): Shuffle seed for choosing held-out talks.
        val_talks (int): How many talks to hold out for validation.
        test_talks (int): How many talks to hold out for test.
        pinned_test (set[str] | None): Use exactly these talks as the test set
            instead of drawing them. See ``--hold-out-talks-from``.

    Returns:
        tuple: Train, validation and test frames.
    """
    talks = sorted(frame["talk"].unique())
    if pinned_test is not None:
        missing = pinned_test - set(talks)
        if missing:
            raise SystemExit(
                f"{len(missing)} pinned test talks are not in this corpus, so the "
                f"comparison would not be like-for-like: {sorted(missing)[:3]}"
            )
        test = set(pinned_test)
        remaining = [talk for talk in talks if talk not in test]
        random.Random(seed).shuffle(remaining)
        val = set(remaining[:val_talks])
        train = set(remaining[val_talks:])
    else:
        random.Random(seed).shuffle(talks)
        test = set(talks[:test_talks])
        val = set(talks[test_talks : test_talks + val_talks])
        train = set(talks[test_talks + val_talks :])

    pick = lambda group: frame[frame["talk"].isin(group)]
    return pick(train), pick(val), pick(test)


def main() -> None:
    """Train, evaluate on held-out talks, and save what the tutorial needs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--vocab-size", type=int, default=3000)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--d-ff", type=int, default=512)
    # A ceiling, not a target. `train_model` stops early once validation stops
    # improving (config.patience), so this bounds the run rather than defining
    # it. The old default of 20 was neither: validation was still falling when
    # it ran out, and the resulting undertrained checkpoint made a later
    # experiment look like it was short of *data* when it was short of
    # *training*. A default that stops before convergence teaches the wrong
    # thing about training, so this one is set past where the curve flattens.
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-words", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    # "scaled" starts the embeddings at N(0, 1/d_model), as Vaswani et al. do,
    # rather than nn.Embedding's N(0, 1), which drowned the positional encoding
    # (notes/reports/embedding-init.md). The library default is still "pytorch"
    # until the Final Projects are in; the shipped checkpoint uses the fix now.
    parser.add_argument(
        "--embedding-init", choices=["pytorch", "scaled"], default="scaled"
    )
    parser.add_argument(
        "--hold-out-talks-from",
        type=Path,
        default=None,
        help="A TSV with a `talk` column whose talks become the test set, "
        "instead of drawing one by seed. Use this to score a new model on the "
        "same held-out text as an older one: the split is drawn from the talk "
        "list, so adding talks to the corpus silently changes which are held "
        "out, and two models measured on different test sets cannot be "
        "compared.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.corpus, sep="\t", dtype=str, keep_default_na=False)
    frame = frame[frame["kind"] == "transcript"]
    # Long sentences cost quadratic attention for little teaching value here.
    keep = (frame["src"].str.split().str.len() <= args.max_words) & (
        frame["tgt"].str.split().str.len() <= args.max_words
    )
    frame = frame[keep]

    pinned = None
    if args.hold_out_talks_from:
        previous = pd.read_csv(
            args.hold_out_talks_from, sep="\t", dtype=str, keep_default_na=False
        )
        pinned = set(previous["talk"].unique())
        print(
            f"holding out the {len(pinned)} talks from "
            f"{args.hold_out_talks_from}, so this model is scored on exactly "
            "the text the previous one was",
            flush=True,
        )

    train_df, val_df, test_df = split_by_talk(frame, args.seed, 20, 20, pinned)
    print(
        f"train {train_df['talk'].nunique()} talks / {len(train_df):,} pairs | "
        f"val {len(val_df):,} | test {len(test_df):,}",
        flush=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        train_file = tmp_path / "train.tsv"
        val_file = tmp_path / "val.tsv"
        train_df[["src", "tgt"]].to_csv(train_file, sep="\t", index=False)
        val_df[["src", "tgt"]].to_csv(val_file, sep="\t", index=False)
        # Keep the talk column on the held-out set. It is what lets anyone
        # verify the split was taken by talk rather than by sentence, which is
        # the claim the whole tutorial rests on.
        test_df[["src", "tgt", "talk"]].to_csv(
            args.out_dir / "test.tsv", sep="\t", index=False
        )

        # One joint model over both languages: en and es share an alphabet and
        # plenty of vocabulary, and one model is half the embedding rows.
        prefix = args.out_dir / "spm"
        train_sentencepiece(
            input_files=[train_file],
            model_prefix=str(prefix),
            vocab_size=args.vocab_size,
            model_type="bpe",
        )
        vocab = SentencePieceVocab(str(prefix) + ".model")
        print(f"sentencepiece vocab: {len(vocab):,}", flush=True)

        cfg = Config(batch_size=args.batch_size, learning_rate=3e-4)
        collate = partial(collate_fn, pad_idx=vocab.pad_idx)
        train_ds = NMTDataset(
            train_file, src_vocab=vocab, tgt_vocab=vocab, max_length=args.max_words * 3
        )
        val_ds = NMTDataset(
            val_file, src_vocab=vocab, tgt_vocab=vocab, max_length=args.max_words * 3
        )
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=collate)

        model = SimpleTransformer(
            src_vocab_size=len(vocab),
            tgt_vocab_size=len(vocab),
            d_model=args.d_model,
            n_heads=4,
            num_encoder_layers=args.layers,
            num_decoder_layers=args.layers,
            d_ff=args.d_ff,
            dropout=0.1,
            embedding_init=args.embedding_init,
            config=cfg,
        )
        params = sum(p.numel() for p in model.parameters())
        print(
            f"parameters: {params:,} ({params * 4 / 1e6:.1f} MB as float32)", flush=True
        )

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        started = time.time()
        # Checkpointed unconditionally, not behind a flag. A flag makes it optional, and
        # the run that skips it is always the long one you could least afford to lose: a
        # 36-epoch benchmark here once produced a BLEU number and no model at all, so a
        # longer run could not start from it and had to begin again from scratch.
        #
        # It also means this script demonstrates the practice rather than only documenting
        # it. `training_checkpoint` exists precisely so a Colab disconnect costs minutes
        # instead of a session, and a student reading the script that trains the shipped
        # checkpoint should see it in use.
        result = train_model(
            model,
            train_loader,
            val_loader,
            num_epochs=args.epochs,
            optimizer=optim.Adam(model.parameters(), lr=3e-4, betas=(0.9, 0.98)),
            device=device,
            config=cfg,
            gradient_clip=1.0,
            checkpointer=TrainingCheckpointer(
                experiment_name="example-model",
                checkpoint_dir=args.out_dir / "checkpoints",
                verbose=True,
            ),
        )
        minutes = (time.time() - started) / 60

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "d_model": args.d_model,
                "n_heads": 4,
                "num_encoder_layers": args.layers,
                "num_decoder_layers": args.layers,
                "d_ff": args.d_ff,
            },
            "vocab_size": len(vocab),
            "train_losses": result.train_losses,
            "val_losses": result.val_losses,
            "trained_minutes": round(minutes, 1),
            "train_pairs": len(train_df),
            # Recorded so a later comparison can check these two models were
            # trained the same way. `epochs_run` is the honest count -- early
            # stopping may end the run before `epochs_requested` -- and reading
            # an epoch count off the wrong field is exactly how a previous
            # comparison ended up varying two things at once.
            "epochs_requested": args.epochs,
            "epochs_run": len(result.train_losses),
            "seed": args.seed,
            # Outside model_config on purpose: loading needs only the shapes,
            # and a key there that an older TorchLingo does not know would
            # stop it loading this checkpoint.
            "embedding_init": args.embedding_init,
        },
        args.out_dir / "model.pt",
    )

    size_mb = (args.out_dir / "model.pt").stat().st_size / 1e6
    epochs_run = len(result.train_losses)
    print(f"\ntrained {epochs_run} epochs in {minutes:.1f} min", flush=True)

    # Say *why* it stopped. "Ran out of epochs while still improving" and
    # "stopped improving" are different outcomes with different fixes, and a
    # line reporting only the epoch count hides which one happened.
    if epochs_run < args.epochs:
        print(
            f"stopped early: validation stopped improving before the "
            f"{args.epochs}-epoch ceiling",
            flush=True,
        )
    else:
        tail = result.val_losses[-STOPPING_WINDOW:]
        drift = (tail[-1] - tail[0]) / max(1, len(tail) - 1)
        if drift < -CONVERGED_DRIFT:
            print(
                f"WARNING: hit the {args.epochs}-epoch ceiling while validation "
                f"was still improving ({drift:+.4f}/epoch over the last "
                f"{len(tail)}). This model is undertrained -- raise --epochs.",
                flush=True,
            )
        else:
            print(
                f"reached the {args.epochs}-epoch ceiling; validation had "
                f"flattened ({drift:+.4f}/epoch over the last {len(tail)})",
                flush=True,
            )

    print(f"final val loss {result.val_losses[-1]:.4f}", flush=True)
    print(f"wrote {args.out_dir}/model.pt ({size_mb:.1f} MB) and spm.model", flush=True)


if __name__ == "__main__":
    main()
