"""Tests for resumable training checkpoints.

The Colab and Drive paths cannot be exercised here: GitHub runners have no Drive
to mount. What is tested is everything else, plus that the Colab helpers degrade
safely off-Colab, which is the behavior a local user actually depends on.
"""

import contextlib
import io
import random
import re
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn, optim

from torchlingo.training import train_model
from torchlingo.training_checkpoint import (
    CheckpointState,
    TrainingCheckpointer,
    _restore_rng,
    default_checkpoint_dir,
    is_colab,
    mount_drive,
)


def _model() -> nn.Module:
    torch.manual_seed(0)
    return nn.Linear(8, 8)


class TestColabHelpers(unittest.TestCase):
    """The environment helpers must be safe to call anywhere."""

    def test_is_colab_is_false_off_colab(self):
        """This suite never runs in Colab, so this is the honest answer."""
        self.assertFalse(is_colab())

    def test_mount_drive_is_a_noop_off_colab(self):
        """Notebooks call this unconditionally; it must not raise locally."""
        self.assertFalse(mount_drive())

    def test_default_checkpoint_dir_is_local_off_colab(self):
        """Off Colab the default must not point into a Drive path."""
        path = default_checkpoint_dir("demo")
        self.assertEqual(path, Path("checkpoints") / "demo")
        self.assertNotIn("drive", str(path).lower())


class TestCheckpointState(unittest.TestCase):
    """State must survive a round trip, including from a newer writer."""

    def test_round_trip(self):
        state = CheckpointState(epoch=3, global_step=100, train_losses=[1.0, 0.5])
        restored = CheckpointState.from_dict(state.to_dict())
        self.assertEqual(restored.epoch, 3)
        self.assertEqual(restored.global_step, 100)
        self.assertEqual(restored.train_losses, [1.0, 0.5])

    def test_unknown_keys_are_ignored(self):
        """A checkpoint from a newer version must still load."""
        restored = CheckpointState.from_dict({"epoch": 1, "invented_later": 42})
        self.assertEqual(restored.epoch, 1)


class TestTrainingCheckpointer(unittest.TestCase):
    """Save, load and the interval logic."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _checkpointer(self, **kwargs):
        kwargs.setdefault("verbose", False)
        return TrainingCheckpointer("demo", checkpoint_dir=self.dir, **kwargs)

    def test_reports_no_checkpoint_before_saving(self):
        self.assertFalse(self._checkpointer().has_checkpoint())

    def test_save_then_load_restores_weights_and_progress(self):
        """The whole point: a fresh process picks up where the last one stopped."""
        model, optimizer = _model(), None
        saver = self._checkpointer()
        saver.update(epoch=2, global_step=50, train_loss=1.5, val_loss=1.2)
        saver.save(model, optimizer)

        restored_model = nn.Linear(8, 8)
        state = self._checkpointer().load(restored_model)

        self.assertEqual(state.epoch, 2)
        self.assertEqual(state.global_step, 50)
        self.assertEqual(state.best_val_loss, 1.2)
        torch.testing.assert_close(model.weight, restored_model.weight)

    def test_optimizer_state_round_trips(self):
        """Resuming weights without optimizer state loses momentum silently."""
        model = _model()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        model.weight.sum().backward()
        optimizer.step()

        self._checkpointer().save(model, optimizer)

        restored_model = nn.Linear(8, 8)
        restored_opt = optim.Adam(restored_model.parameters(), lr=1e-3)
        self._checkpointer().load(restored_model, restored_opt)
        self.assertEqual(
            restored_opt.state_dict()["state"].keys(),
            optimizer.state_dict()["state"].keys(),
        )

    def test_best_is_written_only_when_asked(self):
        saver = self._checkpointer()
        saver.save(_model())
        self.assertFalse(saver.has_checkpoint("best"))
        saver.save(_model(), is_best=True)
        self.assertTrue(saver.has_checkpoint("best"))

    def test_loading_a_missing_checkpoint_raises(self):
        with self.assertRaises(FileNotFoundError):
            self._checkpointer().load(_model())

    def test_path_for_rejects_unknown_names(self):
        with self.assertRaises(ValueError):
            self._checkpointer().path_for("penultimate")

    def test_step_interval_controls_saving(self):
        saver = self._checkpointer(save_every_seconds=0, save_every_steps=10)
        self.assertIsNone(saver.maybe_save(_model(), global_step=5))
        self.assertIsNotNone(saver.maybe_save(_model(), global_step=10))
        # Immediately after saving the counter resets.
        self.assertIsNone(saver.maybe_save(_model(), global_step=11))

    def test_intervals_can_both_be_disabled(self):
        """With both off, automatic saving never fires; explicit save still works."""
        saver = self._checkpointer(save_every_seconds=0, save_every_steps=0)
        self.assertIsNone(saver.maybe_save(_model(), global_step=10_000))
        saver.save(_model())
        self.assertTrue(saver.has_checkpoint())

    def test_partial_write_does_not_replace_a_good_checkpoint(self):
        """latest.pt is written via a temporary file and moved into place.

        A runtime that dies mid-write must not leave a corrupt checkpoint, which
        would fail at load time -- exactly when the work is already gone.
        """
        saver = self._checkpointer()
        saver.save(_model())
        good = saver.path_for("latest").read_bytes()

        staging = saver.path_for("latest").with_suffix(".tmp")
        staging.write_bytes(b"truncated garbage")
        self.assertEqual(saver.path_for("latest").read_bytes(), good)

    class _Scaler:
        """Stands in for torch.amp.GradScaler, which needs a GPU to be enabled."""

        def __init__(self, scale):
            self.scale = scale

        def state_dict(self):
            return {"scale": self.scale}

        def load_state_dict(self, state):
            self.scale = state["scale"]

    def test_amp_scaler_round_trips(self):
        """Without it a resumed AMP run restarts its loss scale and can overflow."""
        self._checkpointer().save(_model(), scaler=self._Scaler(1024.0))
        restored = self._Scaler(65536.0)
        self._checkpointer().load(_model(), scaler=restored)
        self.assertEqual(restored.scale, 1024.0)

    def test_a_run_without_float16_resumes_with_it(self):
        """A 32-bit run resumed with use_amp=True on a T4: the saved scaler state is empty."""
        saved_off = torch.amp.GradScaler("cpu", enabled=False)
        self._checkpointer().save(_model(), scaler=saved_off)
        resumed_on = torch.amp.GradScaler("cpu", enabled=True)
        self._checkpointer().load(_model(), scaler=resumed_on)  # raised RuntimeError
        self.assertEqual(
            resumed_on.get_scale(), 65536.0
        )  # a fresh scaler's starting scale

    def test_random_generators_round_trip(self):
        """After a load, every generator draws what it would have drawn at the save."""
        import numpy as np

        self._checkpointer().save(_model())
        expected = (torch.rand(3), random.random(), np.random.rand())

        model = _model()
        torch.manual_seed(123)
        random.seed(123)
        np.random.seed(123)
        self._checkpointer().load(model)
        drawn = (torch.rand(3), random.random(), np.random.rand())

        torch.testing.assert_close(drawn[0], expected[0])
        self.assertEqual(drawn[1:], expected[1:])

    def test_random_generators_restore_when_loaded_onto_the_gpu(self):
        """map_location=device puts the saved states on the GPU; restoring must still work.

        A14's fine_tune resumes this way, and raised "RNG state must be a
        torch.ByteTensor" on every resume (Nov 13).
        """
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            self.skipTest("needs a GPU")
        self._checkpointer().save(_model())
        expected = torch.rand(3)

        model = _model()
        torch.manual_seed(123)
        self._checkpointer().load(model, map_location=device)
        torch.testing.assert_close(torch.rand(3), expected)

    def test_rng_states_are_moved_to_the_cpu_before_restoring(self):
        """The same as the GPU test above, for a machine without one, such as CI."""

        class _OnAnotherDevice:
            def __init__(self, state):
                self.state = state

            def cpu(self):
                return self.state

        self._checkpointer().save(_model())
        expected = torch.rand(3)
        payload = torch.load(
            self._checkpointer().path_for("latest"), weights_only=False
        )
        rng = dict(payload["rng"], torch=_OnAnotherDevice(payload["rng"]["torch"]))

        torch.manual_seed(123)
        _restore_rng(rng)
        torch.testing.assert_close(torch.rand(3), expected)

    def test_restore_rng_false_leaves_the_generators_alone(self):
        self._checkpointer().save(_model())
        model = _model()  # built first: initialising its weights draws from torch
        torch.manual_seed(7)
        expected = torch.rand(3)
        torch.manual_seed(7)
        self._checkpointer().load(model, restore_rng=False)
        torch.testing.assert_close(torch.rand(3), expected)

    def test_a_checkpoint_from_before_scaler_and_rng_still_loads(self):
        """Checkpoints written by 0.2.3 and earlier carry neither key."""
        saver = self._checkpointer()
        saver.update(epoch=4)
        saver.save(_model())
        path = saver.path_for("latest")
        payload = torch.load(path, weights_only=False)
        del payload["scaler"], payload["rng"]
        torch.save(payload, path)

        scaler = self._Scaler(8.0)
        state = self._checkpointer().load(_model(), scaler=scaler)
        self.assertEqual(state.epoch, 4)
        self.assertEqual(scaler.scale, 8.0)


class TestTrainModelIntegration(unittest.TestCase):
    """The training loop must resume rather than restart."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    @staticmethod
    def _loader():
        src = torch.tensor([[2, 5, 3], [2, 6, 3]], dtype=torch.long)
        tgt = torch.tensor([[2, 8, 3], [2, 9, 3]], dtype=torch.long)
        dataset = torch.utils.data.TensorDataset(src, tgt)
        return torch.utils.data.DataLoader(dataset, batch_size=2)

    @staticmethod
    def _tiny_model():
        from tests.test_training_inference import DummyTransformer

        return DummyTransformer()

    def test_training_without_a_checkpointer_is_unchanged(self):
        """The parameter is optional and must not perturb existing callers."""
        result = train_model(
            self._tiny_model(), self._loader(), num_epochs=2, save_dir=None
        )
        self.assertEqual(len(result.train_losses), 2)

    def test_checkpointer_records_progress(self):
        checkpointer = TrainingCheckpointer(
            "demo", checkpoint_dir=self.dir, verbose=False, save_every_seconds=0
        )
        train_model(
            self._tiny_model(),
            self._loader(),
            val_loader=self._loader(),
            num_epochs=2,
            checkpointer=checkpointer,
        )
        self.assertTrue(checkpointer.has_checkpoint())
        self.assertEqual(checkpointer.state.epoch, 1)
        self.assertEqual(len(checkpointer.state.train_losses), 2)

    def test_second_run_resumes_instead_of_restarting(self):
        """The behavior the whole module exists for.

        A run that stopped after epoch 2 of 4 should train only the remaining
        epochs on the next invocation, not start over.
        """
        first = TrainingCheckpointer(
            "demo", checkpoint_dir=self.dir, verbose=False, save_every_seconds=0
        )
        train_model(
            self._tiny_model(),
            self._loader(),
            val_loader=self._loader(),
            num_epochs=2,
            checkpointer=first,
        )

        second = TrainingCheckpointer(
            "demo", checkpoint_dir=self.dir, verbose=False, save_every_seconds=0
        )
        result = train_model(
            self._tiny_model(),
            self._loader(),
            val_loader=self._loader(),
            num_epochs=4,
            checkpointer=second,
        )

        # Two epochs restored from the checkpoint plus two newly run.
        self.assertEqual(len(result.train_losses), 4)
        self.assertEqual(second.state.epoch, 3)

    class _Interruptible:
        """Four batches per epoch; raises after ``die_after`` batches in total.

        Stands in for a Colab disconnect, which kills the loop wherever it is.
        """

        def __init__(self, die_after=None):
            src = torch.tensor([[2, 5, 3], [2, 6, 3]], dtype=torch.long)
            tgt = torch.tensor([[2, 8, 3], [2, 9, 3]], dtype=torch.long)
            self.batches = [(src, tgt)] * 4
            self.die_after = die_after
            self.served = 0

        def __len__(self):
            return len(self.batches)

        def __iter__(self):
            for batch in self.batches:
                if self.die_after is not None and self.served >= self.die_after:
                    raise KeyboardInterrupt("simulated disconnect")
                self.served += 1
                yield batch

    def _run(self, loader, num_epochs, checkpointer=None):
        """Train a fresh model; return the result and the final learning rate."""
        from torchlingo.config import Config

        torch.manual_seed(0)
        model = self._tiny_model()
        opt = optim.Adam(model.parameters(), lr=1e-3)
        result = train_model(
            model,
            loader,
            num_epochs=num_epochs,
            optimizer=opt,
            config=Config(warmup_steps=2, num_workers=0),
            checkpointer=checkpointer,
        )
        return result, opt.param_groups[0]["lr"]

    def _checkpointer(self, **kwargs):
        return TrainingCheckpointer(
            "demo",
            checkpoint_dir=self.dir,
            verbose=False,
            save_every_seconds=0,
            **kwargs,
        )

    def test_resume_restores_the_scheduler(self):
        """A resumed run must land on the same learning rate as an unbroken one.

        If the scheduler were not restored, the resumed run would restart its
        warmup, and on a real run that is a wrong learning rate for thousands of
        steps with nothing printed to say so.
        """
        _, unbroken_lr = self._run(self._Interruptible(), num_epochs=3)

        self._run(
            self._Interruptible(), num_epochs=2, checkpointer=self._checkpointer()
        )
        _, resumed_lr = self._run(
            self._Interruptible(), num_epochs=3, checkpointer=self._checkpointer()
        )
        self.assertAlmostEqual(resumed_lr, unbroken_lr)

    def test_mid_epoch_resume_finishes_the_interrupted_epoch(self):
        """A save partway through an epoch must not make the resume skip its rest.

        A periodic save almost always lands mid-epoch. This run dies six batches
        in: epoch 0 finished, epoch 1 half done. The resume must train exactly
        the twelve steps an unbroken three-epoch run takes, record all three
        epochs, and end on the same learning rate.
        """
        _, unbroken_lr = self._run(self._Interruptible(), num_epochs=3)

        with self.assertRaises(KeyboardInterrupt):
            self._run(
                self._Interruptible(die_after=6),
                num_epochs=3,
                checkpointer=self._checkpointer(save_every_steps=1),
            )
        state = self._checkpointer().load(self._tiny_model())
        self.assertEqual((state.epoch, state.batches_into_epoch), (0, 2))

        checkpointer = self._checkpointer()
        result, resumed_lr = self._run(
            self._Interruptible(), num_epochs=3, checkpointer=checkpointer
        )
        self.assertEqual(checkpointer.state.global_step, 12)
        self.assertEqual(len(result.train_losses), 3)
        self.assertAlmostEqual(resumed_lr, unbroken_lr)

    def test_resume_at_an_epoch_boundary_matches_an_unbroken_run(self):
        """Same data order and dropout after the resume, so the same final weights.

        The loader shuffles and the model has dropout, so both draw from torch's
        generator every epoch. Before the generators were checkpointed, the
        resumed run drew from wherever a fresh process's seed left them.
        """
        from torchlingo.config import Config
        from torchlingo.models import SimpleTransformer

        config = Config(
            d_model=16,
            n_heads=2,
            num_encoder_layers=1,
            num_decoder_layers=1,
            d_ff=32,
            dropout=0.1,
            num_workers=0,
            # A real learning rate from the first step: under the default warmup
            # these twelve steps barely move the weights, and any two runs match.
            learning_rate=1e-2,
            warmup_steps=1,
        )
        src = torch.tensor([[2, 4 + i, 5 + i % 3, 3] for i in range(8)])
        tgt = torch.tensor([[2, 11 - i, 6 + i % 2, 3] for i in range(8)])
        dataset = torch.utils.data.TensorDataset(src, tgt)

        class Dies:
            """A shuffled loader that raises after ``after`` batches in total."""

            def __init__(self, after=None):
                self.loader = torch.utils.data.DataLoader(
                    dataset, batch_size=2, shuffle=True
                )
                self.after, self.served = after, 0

            def __len__(self):
                return len(self.loader)

            def __iter__(self):
                for batch in self.loader:
                    if self.after is not None and self.served >= self.after:
                        raise KeyboardInterrupt("simulated disconnect")
                    self.served += 1
                    yield batch

        def run(loader, checkpointer=None):
            torch.manual_seed(0)
            model = SimpleTransformer(12, 12, config=config)
            train_model(
                model,
                loader,
                num_epochs=3,
                config=config,
                checkpointer=checkpointer,
            )
            return model

        unbroken = run(Dies())
        with self.assertRaises(KeyboardInterrupt):
            run(Dies(after=8), checkpointer=self._checkpointer())  # dies after epoch 2
        resumed = run(Dies(), checkpointer=self._checkpointer())

        for (name, a), (_, b) in zip(
            unbroken.state_dict().items(), resumed.state_dict().items()
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0, msg=name)  # CPU: exact

    def test_a_run_without_validation_still_records_its_epochs(self):
        """The epoch-boundary save used to sit after validation, so it never ran."""
        checkpointer = self._checkpointer()
        self._run(self._Interruptible(), num_epochs=2, checkpointer=checkpointer)
        state = self._checkpointer().load(self._tiny_model())
        self.assertEqual(state.epoch, 1)
        self.assertEqual(len(state.train_losses), 2)

    def test_corrupt_checkpoint_does_not_prevent_training(self):
        """Failing to resume should cost the history, not the ability to train."""
        checkpointer = TrainingCheckpointer(
            "demo", checkpoint_dir=self.dir, verbose=False
        )
        checkpointer.path_for("latest").write_bytes(b"not a torch file")

        result = train_model(
            self._tiny_model(),
            self._loader(),
            num_epochs=1,
            checkpointer=checkpointer,
        )
        self.assertEqual(len(result.train_losses), 1)

    def test_a_checkpoint_from_another_size_leaves_no_weights_behind(self):
        """load_state_dict copies what fits before it raises, so "fresh" must undo that."""
        from torchlingo.models import SimpleTransformer

        def model(layers: int, fill: float | None = None) -> nn.Module:
            torch.manual_seed(0)
            built = SimpleTransformer(
                src_vocab_size=12,
                tgt_vocab_size=12,
                d_model=8,
                n_heads=2,
                num_encoder_layers=layers,
                num_decoder_layers=layers,
                d_ff=16,
            )
            if fill is not None:
                for parameter in built.parameters():
                    nn.init.constant_(parameter, fill)
            return built

        TrainingCheckpointer("demo", checkpoint_dir=self.dir, verbose=False).save(
            model(1, fill=9.0)
        )
        start, resumed = model(2), model(2)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            train_model(
                resumed,
                self._loader(),
                num_epochs=1,
                optimizer=optim.SGD(resumed.parameters(), lr=0.0),
                checkpointer=TrainingCheckpointer(
                    "demo", checkpoint_dir=self.dir, verbose=False
                ),
            )
        self.assertIn("starting fresh", printed.getvalue())
        after = {k: v.cpu() for k, v in resumed.state_dict().items()}
        for name, value in start.state_dict().items():
            self.assertTrue(torch.equal(after[name], value), name)


class TestFirstLoggedLoss(unittest.TestCase):
    """The first "Train Loss" line is kept, so it can be set beside ln(V) later."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    @staticmethod
    def _loader():
        """Four single-pair batches, so a two-batch log window has a real mean."""
        src = torch.tensor([[2, 5, 3], [2, 6, 3], [2, 7, 3], [2, 5, 3]])
        tgt = torch.tensor([[2, 8, 3], [2, 9, 3], [2, 7, 3], [2, 8, 3]])
        dataset = torch.utils.data.TensorDataset(src, tgt)
        return torch.utils.data.DataLoader(dataset, batch_size=1)

    def _checkpointer(self):
        return TrainingCheckpointer(
            "demo", checkpoint_dir=self.dir, verbose=False, save_every_seconds=0
        )

    @staticmethod
    def _model():
        from tests.test_training_inference import DummyTransformer

        return DummyTransformer()

    def _train(self, num_epochs, checkpointer=None):
        """Train the tiny model with a two-batch log window; return result and lines."""
        from tests.test_training_inference import DummyTransformer

        torch.manual_seed(0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result = train_model(
                DummyTransformer(),
                self._loader(),
                num_epochs=num_epochs,
                log_every=2,
                checkpointer=checkpointer,
            )
        logged = [
            float(m) for m in re.findall(r"Train Loss: ([0-9.]+)", out.getvalue())
        ]
        return result, logged

    def test_records_the_first_printed_line(self):
        result, logged = self._train(num_epochs=2)
        self.assertEqual(len(logged), 4, "two lines per epoch")
        self.assertAlmostEqual(result.first_logged_loss, logged[0], places=4)

    def test_is_recorded_in_the_checkpoint(self):
        checkpointer = self._checkpointer()
        result, _ = self._train(num_epochs=1, checkpointer=checkpointer)
        from tests.test_training_inference import DummyTransformer

        state = self._checkpointer().load(DummyTransformer(), restore_rng=False)
        self.assertEqual(state.first_logged_loss, result.first_logged_loss)

    def test_a_resumed_run_keeps_the_original_runs_value(self):
        """A resumed run prints lines of its own, and must not take its first as the run's.

        The tiny model barely learns, so its lines are nearly equal; the saved value is
        replaced by one no line could print, to tell the two apart.
        """
        self._train(num_epochs=1, checkpointer=self._checkpointer())
        path = self._checkpointer().path_for("latest")
        payload = torch.load(path, weights_only=False)
        payload["state"]["first_logged_loss"] = 99.0
        torch.save(payload, path)

        resumed, logged = self._train(num_epochs=3, checkpointer=self._checkpointer())
        self.assertEqual(len(logged), 4, "the resumed run trained epochs 2 and 3")
        self.assertEqual(resumed.first_logged_loss, 99.0)

    def test_resuming_a_trained_state_without_the_value_records_none(self):
        """A state from before the field existed: the resumed run's first line is not the run's."""
        self._train(num_epochs=1, checkpointer=self._checkpointer())
        path = self._checkpointer().path_for("latest")
        payload = torch.load(path, weights_only=False)
        self.assertTrue(
            payload["state"]["train_losses"], "the planted state has trained"
        )
        del payload["state"]["first_logged_loss"]
        torch.save(payload, path)

        resumed, logged = self._train(num_epochs=3, checkpointer=self._checkpointer())
        self.assertEqual(len(logged), 4, "the resumed run did print lines of its own")
        self.assertIsNone(resumed.first_logged_loss)
        state = self._checkpointer().load(self._model(), restore_rng=False)
        self.assertEqual(len(state.train_losses), 3)
        self.assertIsNone(state.first_logged_loss)

    def test_a_state_saved_before_the_field_loads_as_none(self):
        saver = self._checkpointer()
        saver.update(epoch=2)
        saver.save(_model())
        path = saver.path_for("latest")
        payload = torch.load(path, weights_only=False)
        del payload["state"]["first_logged_loss"]
        torch.save(payload, path)

        state = self._checkpointer().load(_model())
        self.assertEqual(state.epoch, 2)
        self.assertIsNone(state.first_logged_loss)

    def test_update_records_it_only_once(self):
        checkpointer = self._checkpointer()
        checkpointer.update(first_logged_loss=9.5)
        checkpointer.update(first_logged_loss=4.0)
        self.assertEqual(checkpointer.state.first_logged_loss, 9.5)


if __name__ == "__main__":
    unittest.main()
