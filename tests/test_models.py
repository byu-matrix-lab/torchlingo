import unittest
import warnings

import torch

from torchlingo import config
from torchlingo.config import Config
from torchlingo.models import SimpleSeq2SeqLSTM, SimpleTransformer
from torchlingo.models.transformer_simple import (
    create_causal_mask,
    create_key_padding_mask,
    create_masks,
)


class TestTransformerInitialization(unittest.TestCase):
    """Test SimpleTransformer initialization."""

    def test_transformer_init_default_params(self):
        """Transformer should initialize with default parameters."""
        model = SimpleTransformer(src_vocab_size=100, tgt_vocab_size=100)
        self.assertIsNotNone(model)
        self.assertEqual(model.d_model, config.D_MODEL)

    def test_transformer_init_custom_params(self):
        """Transformer should accept custom parameters."""
        model = SimpleTransformer(
            src_vocab_size=100,
            tgt_vocab_size=100,
            d_model=256,
            n_heads=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            d_ff=1024,
        )
        self.assertEqual(model.d_model, 256)

    def test_transformer_has_required_components(self):
        """Transformer should have all required components."""
        model = SimpleTransformer(
            src_vocab_size=100, tgt_vocab_size=100, d_model=32, n_heads=4
        )
        self.assertIsNotNone(model.src_tok_emb)
        self.assertIsNotNone(model.tgt_tok_emb)
        self.assertIsNotNone(model.pos_encoding)
        self.assertIsNotNone(model.transformer)
        self.assertIsNotNone(model.generator)


class TestTransformerForward(unittest.TestCase):
    """Test SimpleTransformer forward pass."""

    def test_transformer_forward_output_shape(self):
        """Transformer forward should produce correct output shape."""
        src_vocab_size = 100
        tgt_vocab_size = 100
        model = SimpleTransformer(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=32,
            n_heads=4,
            num_encoder_layers=2,
            num_decoder_layers=2,
            d_ff=64,
        )

        batch_size = 5
        src_len = 10
        tgt_len = 12

        src = torch.randint(0, src_vocab_size, (batch_size, src_len))
        tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))

        output = model(src, tgt)
        self.assertEqual(output.shape, (batch_size, tgt_len, tgt_vocab_size))

    def test_transformer_forward_single_example(self):
        """Transformer should handle single example (batch_size=1)."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        src = torch.randint(0, 50, (1, 5))
        tgt = torch.randint(0, 50, (1, 7))
        output = model(src, tgt)
        self.assertEqual(output.shape, (1, 7, 50))

    def test_transformer_forward_with_padding(self):
        """Transformer should handle padded sequences."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        src = torch.tensor([[1, 2, config.PAD_IDX, config.PAD_IDX]])
        tgt = torch.tensor([[config.SOS_IDX, 3, 4, config.EOS_IDX]])
        output = model(src, tgt)
        self.assertEqual(output.shape, (1, 4, 50))

    def test_transformer_forward_different_lengths(self):
        """Transformer should handle different src and tgt lengths."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        src = torch.randint(0, 50, (2, 5))
        tgt = torch.randint(0, 50, (2, 15))
        output = model(src, tgt)
        self.assertEqual(output.shape, (2, 15, 50))


class TestTransformerEncodeDecode(unittest.TestCase):
    """Test SimpleTransformer encode and decode methods."""

    def test_transformer_encode_output_shape(self):
        """Encode should produce correct memory shape."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        src = torch.randint(0, 50, (3, 10))
        memory = model.encode(src)
        self.assertEqual(memory.shape, (3, 10, 32))  # (batch, src_len, d_model)

    def test_transformer_decode_with_memory(self):
        """Decode should work with encoded memory."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        src = torch.randint(0, 50, (2, 8))
        tgt = torch.randint(0, 50, (2, 6))
        memory = model.encode(src)
        output = model.decode(tgt, memory)
        self.assertEqual(output.shape, (2, 6, 50))

    def test_transformer_encode_decode_equivalent_to_forward(self):
        """encode + decode should be equivalent to forward."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        src = torch.randint(0, 50, (2, 5))
        tgt = torch.randint(0, 50, (2, 7))

        # Using forward
        output_forward = model(src, tgt)

        # Using encode + decode
        memory = model.encode(src)
        output_decode = model.decode(tgt, memory)

        self.assertEqual(output_forward.shape, output_decode.shape)


class TestTransformerMaskHelpers(unittest.TestCase):
    """Test mask creation helper functions."""

    def test_create_key_padding_mask_marks_padding(self):
        """create_key_padding_mask should mark padding positions as True."""
        src = torch.tensor([[1, 2, config.PAD_IDX, 3, config.PAD_IDX]])
        mask = create_key_padding_mask(src, pad_idx=config.PAD_IDX)
        self.assertFalse(mask[0, 0].item())  # non-padding
        self.assertTrue(mask[0, 2].item())  # padding
        self.assertTrue(mask[0, 4].item())  # padding

    def test_create_key_padding_mask_no_padding(self):
        """create_key_padding_mask should be all False when no padding."""
        src = torch.tensor([[1, 2, 3, 4]])
        mask = create_key_padding_mask(src, pad_idx=config.PAD_IDX)
        self.assertTrue(torch.all(~mask))

    def test_create_key_padding_mask_all_padding(self):
        """create_key_padding_mask should be all True for all-padding sequence."""
        src = torch.tensor([[config.PAD_IDX, config.PAD_IDX, config.PAD_IDX]])
        mask = create_key_padding_mask(src, pad_idx=config.PAD_IDX)
        self.assertTrue(torch.all(mask))

    def test_create_causal_mask_shape(self):
        """create_causal_mask should produce square mask."""
        mask = create_causal_mask(5, device=torch.device("cpu"))
        self.assertEqual(mask.shape, (5, 5))

    def test_create_causal_mask_blocks_future(self):
        """create_causal_mask should block future positions (upper triangle)."""
        mask = create_causal_mask(3, device=torch.device("cpu"))
        expected = torch.tensor(
            [[False, True, True], [False, False, True], [False, False, False]]
        )
        self.assertTrue(torch.equal(mask, expected))

    def test_create_causal_mask_length_one(self):
        """create_causal_mask with length 1 should be single False."""
        mask = create_causal_mask(1, device=torch.device("cpu"))
        self.assertFalse(mask[0, 0].item())

    def test_create_masks_returns_three_masks(self):
        """create_masks should return src_mask, tgt_mask, and causal_mask."""
        src = torch.tensor([[1, config.PAD_IDX, 2]])
        tgt = torch.tensor([[3, 4, config.PAD_IDX]])
        src_mask, tgt_mask, causal = create_masks(src, tgt, pad_idx=config.PAD_IDX)
        self.assertEqual(src_mask.shape[1], 3)  # src length
        self.assertEqual(tgt_mask.shape[1], 3)  # tgt length
        self.assertEqual(causal.shape, (3, 3))  # tgt_len x tgt_len

    def test_create_masks_combines_padding_and_causal(self):
        """create_masks should identify both padding and future positions."""
        src = torch.tensor([[1, config.PAD_IDX]])
        tgt = torch.tensor([[2, 3]])
        src_mask, tgt_mask, causal = create_masks(src, tgt, pad_idx=config.PAD_IDX)
        self.assertTrue(src_mask[0, 1].item())  # src padding
        self.assertFalse(tgt_mask[0, 0].item())  # tgt no padding
        self.assertTrue(causal[0, 1].item())  # causal blocks future


class TestTransformerConfigOverrideDModel(unittest.TestCase):
    """Test Transformer d_model config override behavior."""

    def test_transformer_uses_default_d_model(self):
        """Transformer should use default config d_model."""
        model = SimpleTransformer(100, 100)
        self.assertEqual(model.d_model, config.D_MODEL)

    def test_transformer_explicit_d_model_overrides_default(self):
        """Explicit d_model should override default."""
        model = SimpleTransformer(100, 100, d_model=256, n_heads=4)
        self.assertEqual(model.d_model, 256)

    def test_transformer_uses_passed_config_d_model(self):
        """Transformer should use passed config d_model."""
        custom_cfg = Config(d_model=128, n_heads=4)  # n_heads must divide d_model
        model = SimpleTransformer(100, 100, config=custom_cfg)
        self.assertEqual(model.d_model, 128)

    def test_transformer_explicit_overrides_passed_config_d_model(self):
        """Explicit d_model should override passed config."""
        custom_cfg = Config(d_model=128, n_heads=4)
        model = SimpleTransformer(100, 100, d_model=64, n_heads=4, config=custom_cfg)
        self.assertEqual(model.d_model, 64)


class TestTransformerConfigOverrideDropout(unittest.TestCase):
    """Test Transformer dropout config override behavior."""

    def test_transformer_uses_default_dropout(self):
        """Transformer should use default config dropout."""
        model = SimpleTransformer(100, 100)
        self.assertEqual(model.dropout, config.DROPOUT)

    def test_transformer_explicit_dropout_overrides_default(self):
        """Explicit dropout should override default."""
        model = SimpleTransformer(100, 100, dropout=0.3)
        self.assertEqual(model.dropout, 0.3)

    def test_transformer_uses_passed_config_dropout(self):
        """Transformer should use passed config dropout."""
        custom_cfg = Config(dropout=0.5)
        model = SimpleTransformer(100, 100, config=custom_cfg)
        self.assertEqual(model.dropout, 0.5)

    def test_transformer_explicit_overrides_passed_config_dropout(self):
        """Explicit dropout should override passed config."""
        custom_cfg = Config(dropout=0.5)
        model = SimpleTransformer(100, 100, dropout=0.2, config=custom_cfg)
        self.assertEqual(model.dropout, 0.2)


class TestTransformerConfigOverridePadIdx(unittest.TestCase):
    """Test Transformer pad_idx config override behavior."""

    def test_transformer_uses_default_pad_idx(self):
        """Transformer should use default config pad_idx."""
        model = SimpleTransformer(100, 100)
        self.assertEqual(model.pad_idx, config.PAD_IDX)

    def test_transformer_explicit_pad_idx_overrides_default(self):
        """Explicit pad_idx should override default."""
        model = SimpleTransformer(100, 100, pad_idx=5)
        self.assertEqual(model.pad_idx, 5)

    def test_transformer_uses_passed_config_pad_idx(self):
        """Transformer should use passed config pad_idx."""
        custom_cfg = Config(pad_idx=7)
        model = SimpleTransformer(100, 100, config=custom_cfg)
        self.assertEqual(model.pad_idx, 7)

    def test_transformer_explicit_overrides_passed_config_pad_idx(self):
        """Explicit pad_idx should override passed config."""
        custom_cfg = Config(pad_idx=7)
        model = SimpleTransformer(100, 100, pad_idx=3, config=custom_cfg)
        self.assertEqual(model.pad_idx, 3)


class TestCreateMasksConfigOverride(unittest.TestCase):
    """Test create_masks and create_key_padding_mask config override behavior."""

    def test_create_masks_uses_default_pad_idx(self):
        """create_masks should use default config pad_idx."""
        src = torch.tensor([[1, 2, config.PAD_IDX]])
        tgt = torch.tensor([[1, 2, 3]])
        src_mask, _, _ = create_masks(src, tgt)
        self.assertTrue(src_mask[0, 2].item())  # PAD position should be True

    def test_create_masks_explicit_pad_idx_overrides_default(self):
        """Explicit pad_idx should override default."""
        src = torch.tensor([[1, 2, 99]])
        tgt = torch.tensor([[1, 2, 3]])
        src_mask, _, _ = create_masks(src, tgt, pad_idx=99)
        self.assertTrue(src_mask[0, 2].item())  # Custom PAD position

    def test_create_masks_uses_passed_config_pad_idx(self):
        """create_masks should use passed config pad_idx."""
        custom_cfg = Config(pad_idx=42)
        src = torch.tensor([[1, 2, 42]])
        tgt = torch.tensor([[1, 2, 3]])
        src_mask, _, _ = create_masks(src, tgt, config=custom_cfg)
        self.assertTrue(src_mask[0, 2].item())  # Config PAD position

    def test_create_masks_explicit_overrides_passed_config_pad_idx(self):
        """Explicit pad_idx should override passed config."""
        custom_cfg = Config(pad_idx=42)
        src = torch.tensor([[1, 2, 99]])
        tgt = torch.tensor([[1, 2, 3]])
        src_mask, _, _ = create_masks(src, tgt, pad_idx=99, config=custom_cfg)
        self.assertTrue(src_mask[0, 2].item())  # Explicit pad_idx takes priority

    def test_create_key_padding_mask_uses_default_pad_idx(self):
        """create_key_padding_mask should use default config pad_idx."""
        seq = torch.tensor([[1, 2, config.PAD_IDX]])
        mask = create_key_padding_mask(seq)
        self.assertTrue(mask[0, 2].item())

    def test_create_key_padding_mask_explicit_pad_idx_overrides_default(self):
        """Explicit pad_idx should override default."""
        seq = torch.tensor([[1, 2, 77]])
        mask = create_key_padding_mask(seq, pad_idx=77)
        self.assertTrue(mask[0, 2].item())

    def test_create_key_padding_mask_uses_passed_config_pad_idx(self):
        """create_key_padding_mask should use passed config pad_idx."""
        custom_cfg = Config(pad_idx=55)
        seq = torch.tensor([[1, 2, 55]])
        mask = create_key_padding_mask(seq, config=custom_cfg)
        self.assertTrue(mask[0, 2].item())

    def test_create_key_padding_mask_explicit_overrides_passed_config_pad_idx(self):
        """Explicit pad_idx should override passed config."""
        custom_cfg = Config(pad_idx=55)
        seq = torch.tensor([[1, 2, 33]])
        mask = create_key_padding_mask(seq, pad_idx=33, config=custom_cfg)
        self.assertTrue(mask[0, 2].item())


class TestLSTMInitialization(unittest.TestCase):
    """Test SimpleSeq2SeqLSTM initialization."""

    def test_lstm_init_default_params(self):
        """LSTM should initialize with default parameters."""
        model = SimpleSeq2SeqLSTM(src_vocab_size=100, tgt_vocab_size=100)
        self.assertIsNotNone(model)

    def test_lstm_init_custom_params(self):
        """LSTM should accept custom parameters."""
        model = SimpleSeq2SeqLSTM(
            src_vocab_size=100,
            tgt_vocab_size=100,
            emb_dim=128,
            hidden_dim=256,
            num_layers=3,
            dropout=0.3,
        )
        self.assertEqual(model.hidden_dim, 256)

    def test_one_layer_drops_the_dropout_it_cannot_apply(self):
        """One layer has nowhere to put recurrent dropout: 0.0, and no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = SimpleSeq2SeqLSTM(50, 50, num_layers=1, dropout=0.3)
        self.assertEqual(model.encoder.dropout, 0.0)
        self.assertEqual(model.decoder.dropout, 0.0)

    def test_stacked_layers_keep_their_dropout(self):
        """With two or more layers the rate is applied as given."""
        model = SimpleSeq2SeqLSTM(50, 50, num_layers=2, dropout=0.3)
        self.assertEqual(model.encoder.dropout, 0.3)
        self.assertEqual(model.decoder.dropout, 0.3)

    def test_lstm_has_required_components(self):
        """LSTM should have all required components."""
        model = SimpleSeq2SeqLSTM(src_vocab_size=50, tgt_vocab_size=50)
        self.assertIsNotNone(model.src_embed)
        self.assertIsNotNone(model.tgt_embed)
        self.assertIsNotNone(model.encoder)
        self.assertIsNotNone(model.decoder)
        self.assertIsNotNone(model.output)


class TestLSTMForward(unittest.TestCase):
    """Test SimpleSeq2SeqLSTM forward pass."""

    def test_lstm_forward_output_shape(self):
        """LSTM forward should produce correct output shape."""
        src_vocab_size = 100
        tgt_vocab_size = 100
        model = SimpleSeq2SeqLSTM(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            emb_dim=32,
            hidden_dim=64,
            num_layers=1,
        )

        batch_size = 5
        src_len = 10
        tgt_len = 12

        src = torch.randint(0, src_vocab_size, (batch_size, src_len))
        tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_len))

        output = model(src, tgt)
        self.assertEqual(output.shape, (batch_size, tgt_len, tgt_vocab_size))

    def test_lstm_forward_single_example(self):
        """LSTM should handle single example (batch_size=1)."""
        model = SimpleSeq2SeqLSTM(
            src_vocab_size=50, tgt_vocab_size=50, emb_dim=16, hidden_dim=32
        )
        src = torch.randint(0, 50, (1, 5))
        tgt = torch.randint(0, 50, (1, 7))
        output = model(src, tgt)
        self.assertEqual(output.shape, (1, 7, 50))

    def test_lstm_forward_with_padding(self):
        """LSTM should handle padded sequences."""
        model = SimpleSeq2SeqLSTM(
            src_vocab_size=10, tgt_vocab_size=10, emb_dim=8, hidden_dim=16
        )
        src = torch.tensor([[config.PAD_IDX, 1, 2, 3]])
        tgt = torch.tensor([[config.SOS_IDX, 4, 5, config.EOS_IDX]])
        output = model(src, tgt)
        self.assertEqual(output.shape, (1, 4, 10))

    def test_lstm_forward_different_lengths(self):
        """LSTM should handle different src and tgt lengths."""
        model = SimpleSeq2SeqLSTM(
            src_vocab_size=50, tgt_vocab_size=50, emb_dim=16, hidden_dim=32
        )
        src = torch.randint(0, 50, (2, 5))
        tgt = torch.randint(0, 50, (2, 15))
        output = model(src, tgt)
        self.assertEqual(output.shape, (2, 15, 50))

    def test_lstm_forward_multilayer(self):
        """LSTM with multiple layers should work correctly."""
        model = SimpleSeq2SeqLSTM(
            src_vocab_size=50,
            tgt_vocab_size=50,
            emb_dim=16,
            hidden_dim=32,
            num_layers=3,
        )
        src = torch.randint(0, 50, (2, 8))
        tgt = torch.randint(0, 50, (2, 10))
        output = model(src, tgt)
        self.assertEqual(output.shape, (2, 10, 50))


class TestModelEdgeCases(unittest.TestCase):
    """Test edge cases for both models."""

    def test_transformer_very_short_sequences(self):
        """Transformer should handle very short sequences."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        src = torch.randint(0, 50, (1, 1))
        tgt = torch.randint(0, 50, (1, 1))
        output = model(src, tgt)
        self.assertEqual(output.shape, (1, 1, 50))

    def test_lstm_very_short_sequences(self):
        """LSTM should handle very short sequences."""
        model = SimpleSeq2SeqLSTM(
            src_vocab_size=50, tgt_vocab_size=50, emb_dim=16, hidden_dim=32
        )
        src = torch.randint(0, 50, (1, 1))
        tgt = torch.randint(0, 50, (1, 1))
        output = model(src, tgt)
        self.assertEqual(output.shape, (1, 1, 50))

    def test_transformer_large_batch(self):
        """Transformer should handle large batch sizes."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        src = torch.randint(0, 50, (32, 10))
        tgt = torch.randint(0, 50, (32, 12))
        output = model(src, tgt)
        self.assertEqual(output.shape, (32, 12, 50))

    def test_lstm_large_batch(self):
        """LSTM should handle large batch sizes."""
        model = SimpleSeq2SeqLSTM(
            src_vocab_size=50, tgt_vocab_size=50, emb_dim=16, hidden_dim=32
        )
        src = torch.randint(0, 50, (32, 10))
        tgt = torch.randint(0, 50, (32, 12))
        output = model(src, tgt)
        self.assertEqual(output.shape, (32, 12, 50))


class TestLSTMConfigOverrideEmbDim(unittest.TestCase):
    """Test LSTM emb_dim config override behavior."""

    def test_lstm_uses_default_emb_dim(self):
        """LSTM should use default config lstm_emb_dim."""
        model = SimpleSeq2SeqLSTM(100, 100)
        self.assertEqual(model.src_embed.embedding_dim, config.LSTM_EMB_DIM)

    def test_lstm_explicit_emb_dim_overrides_default(self):
        """Explicit emb_dim should override default."""
        model = SimpleSeq2SeqLSTM(100, 100, emb_dim=128)
        self.assertEqual(model.src_embed.embedding_dim, 128)

    def test_lstm_uses_passed_config_emb_dim(self):
        """LSTM should use passed config lstm_emb_dim."""
        custom_cfg = Config(lstm_emb_dim=64)
        model = SimpleSeq2SeqLSTM(100, 100, config=custom_cfg)
        self.assertEqual(model.src_embed.embedding_dim, 64)

    def test_lstm_explicit_overrides_passed_config_emb_dim(self):
        """Explicit emb_dim should override passed config."""
        custom_cfg = Config(lstm_emb_dim=64)
        model = SimpleSeq2SeqLSTM(100, 100, emb_dim=32, config=custom_cfg)
        self.assertEqual(model.src_embed.embedding_dim, 32)


class TestLSTMConfigOverrideHiddenDim(unittest.TestCase):
    """Test LSTM hidden_dim config override behavior."""

    def test_lstm_uses_default_hidden_dim(self):
        """LSTM should use default config lstm_hidden_dim."""
        model = SimpleSeq2SeqLSTM(100, 100)
        self.assertEqual(model.hidden_dim, config.LSTM_HIDDEN_DIM)

    def test_lstm_explicit_hidden_dim_overrides_default(self):
        """Explicit hidden_dim should override default."""
        model = SimpleSeq2SeqLSTM(100, 100, hidden_dim=256)
        self.assertEqual(model.hidden_dim, 256)

    def test_lstm_uses_passed_config_hidden_dim(self):
        """LSTM should use passed config lstm_hidden_dim."""
        custom_cfg = Config(lstm_hidden_dim=128)
        model = SimpleSeq2SeqLSTM(100, 100, config=custom_cfg)
        self.assertEqual(model.hidden_dim, 128)

    def test_lstm_explicit_overrides_passed_config_hidden_dim(self):
        """Explicit hidden_dim should override passed config."""
        custom_cfg = Config(lstm_hidden_dim=128)
        model = SimpleSeq2SeqLSTM(100, 100, hidden_dim=64, config=custom_cfg)
        self.assertEqual(model.hidden_dim, 64)


class TestLSTMConfigOverrideNumLayers(unittest.TestCase):
    """Test LSTM num_layers config override behavior."""

    def test_lstm_uses_default_num_layers(self):
        """LSTM should use default config lstm_num_layers."""
        model = SimpleSeq2SeqLSTM(100, 100)
        self.assertEqual(model.encoder.num_layers, config.LSTM_NUM_LAYERS)

    def test_lstm_explicit_num_layers_overrides_default(self):
        """Explicit num_layers should override default."""
        model = SimpleSeq2SeqLSTM(100, 100, num_layers=3)
        self.assertEqual(model.encoder.num_layers, 3)

    def test_lstm_uses_passed_config_num_layers(self):
        """LSTM should use passed config lstm_num_layers."""
        custom_cfg = Config(lstm_num_layers=4)
        model = SimpleSeq2SeqLSTM(100, 100, config=custom_cfg)
        self.assertEqual(model.encoder.num_layers, 4)

    def test_lstm_explicit_overrides_passed_config_num_layers(self):
        """Explicit num_layers should override passed config."""
        custom_cfg = Config(lstm_num_layers=4)
        model = SimpleSeq2SeqLSTM(100, 100, num_layers=1, config=custom_cfg)
        self.assertEqual(model.encoder.num_layers, 1)


class TestLSTMConfigOverrideDropout(unittest.TestCase):
    """Test LSTM dropout config override behavior."""

    def test_lstm_uses_default_dropout(self):
        """LSTM should use default config lstm_dropout."""
        model = SimpleSeq2SeqLSTM(100, 100)
        self.assertEqual(model.encoder.dropout, config.LSTM_DROPOUT)

    def test_lstm_explicit_dropout_overrides_default(self):
        """Explicit dropout should override default."""
        model = SimpleSeq2SeqLSTM(100, 100, dropout=0.3)
        self.assertEqual(model.encoder.dropout, 0.3)

    def test_lstm_uses_passed_config_dropout(self):
        """LSTM should use passed config lstm_dropout."""
        custom_cfg = Config(lstm_dropout=0.5)
        model = SimpleSeq2SeqLSTM(100, 100, config=custom_cfg)
        self.assertEqual(model.encoder.dropout, 0.5)

    def test_lstm_explicit_overrides_passed_config_dropout(self):
        """Explicit dropout should override passed config."""
        custom_cfg = Config(lstm_dropout=0.5)
        model = SimpleSeq2SeqLSTM(100, 100, dropout=0.1, config=custom_cfg)
        self.assertEqual(model.encoder.dropout, 0.1)


class TestLSTMConfigOverridePadIdx(unittest.TestCase):
    """Test LSTM pad_idx config override behavior."""

    def test_lstm_uses_default_pad_idx(self):
        """LSTM should use default config pad_idx."""
        model = SimpleSeq2SeqLSTM(100, 100)
        self.assertEqual(model.pad_idx, config.PAD_IDX)

    def test_lstm_explicit_pad_idx_overrides_default(self):
        """Explicit pad_idx should override default."""
        model = SimpleSeq2SeqLSTM(100, 100, pad_idx=5)
        self.assertEqual(model.pad_idx, 5)

    def test_lstm_uses_passed_config_pad_idx(self):
        """LSTM should use passed config pad_idx."""
        custom_cfg = Config(pad_idx=7)
        model = SimpleSeq2SeqLSTM(100, 100, config=custom_cfg)
        self.assertEqual(model.pad_idx, 7)

    def test_lstm_explicit_overrides_passed_config_pad_idx(self):
        """Explicit pad_idx should override passed config."""
        custom_cfg = Config(pad_idx=7)
        model = SimpleSeq2SeqLSTM(100, 100, pad_idx=3, config=custom_cfg)
        self.assertEqual(model.pad_idx, 3)


class TransformerDeviceCompatibilityTests(unittest.TestCase):
    """The encoder must not take PyTorch's MPS-incompatible fast path.

    These assert the flag and the call shape rather than device behavior,
    because CI has no MPS device. They would not have caught the original bug;
    they exist to stop it coming back.
    """

    def test_encoder_nested_tensor_fast_path_is_disabled(self):
        """The nested-tensor conversion calls an op unimplemented on MPS.

        It only optimizes padded batches, so disabling it costs speed, not
        correctness.
        """
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        )
        self.assertFalse(model.transformer.encoder.use_nested_tensor)

    def test_encode_accepts_a_padding_mask_in_eval_mode(self):
        """This is the exact call shape that raised NotImplementedError on MPS."""
        model = SimpleTransformer(
            src_vocab_size=50, tgt_vocab_size=50, d_model=32, n_heads=4
        ).eval()
        src = torch.tensor([[2, 7, 8, 3, 0, 0]])
        with torch.no_grad():
            memory = model.encode(src, src_key_padding_mask=src.eq(0))
        self.assertEqual(memory.shape, (1, 6, 32))


class NormOrderingIsSelectableAndDefaultsToPostNorm(unittest.TestCase):
    """Both orderings are available, and the default is the 2017 paper's.

    The **default** is pinned because course material depends on it. Two Lecture 8b
    slides diagram an encoder block and trace its residual stream, and each is drawn one
    way for post-norm and the other way for pre-norm. A default that drifted would
    invalidate them with no diff anywhere near a slide.

    The **option** exists because nearly every Transformer published since 2017 is
    pre-norm, so a student comparing TorchLingo with a modern reference implementation
    should be able to run the other arrangement rather than read about it.

    Everything here is asserted on the **built module**, not on the argument that was
    passed, since the layers are what determine the arithmetic.
    """

    def _model(self, **kwargs):
        """Build a small transformer whose layer ordering can be inspected.

        Args:
            **kwargs: Passed through to ``SimpleTransformer``.

        Returns:
            SimpleTransformer: A two-layer model, small enough to be free.
        """
        return SimpleTransformer(
            src_vocab_size=50,
            tgt_vocab_size=50,
            d_model=32,
            n_heads=4,
            num_encoder_layers=2,
            num_decoder_layers=2,
            d_ff=64,
            **kwargs,
        )

    def test_default_is_post_norm_on_every_layer(self):
        """Post-norm everywhere by default, not merely on the first layer."""
        model = self._model()
        self.assertFalse(model.norm_first)
        for depth, layer in enumerate(model.transformer.encoder.layers):
            self.assertFalse(
                layer.norm_first,
                f"encoder layer {depth} defaults to pre-norm; the Lecture 8b "
                "encoder-block slide and docs/docs/concepts/models.md say post-norm",
            )
        for depth, layer in enumerate(model.transformer.decoder.layers):
            self.assertFalse(
                layer.norm_first,
                f"decoder layer {depth} defaults to pre-norm; the Lecture 8b "
                "residual-stream slide and docs/docs/concepts/models.md say post-norm",
            )

    def test_pre_norm_reaches_every_layer_when_asked_for(self):
        """``norm_first=True`` must reach the layers, not just the attribute.

        Storing the flag and not passing it down would leave the model post-norm while
        reporting itself pre-norm, which is the failure this checks for.
        """
        model = self._model(norm_first=True)
        self.assertTrue(model.norm_first)
        for depth, layer in enumerate(model.transformer.encoder.layers):
            self.assertTrue(layer.norm_first, f"encoder layer {depth} stayed post-norm")
        for depth, layer in enumerate(model.transformer.decoder.layers):
            self.assertTrue(layer.norm_first, f"decoder layer {depth} stayed post-norm")

    def test_config_selects_pre_norm(self):
        """The config route works, so an experiment need not touch the call site."""
        model = self._model(config=Config(norm_first=True))
        self.assertTrue(model.transformer.encoder.layers[0].norm_first)

    def test_explicit_argument_beats_the_config(self):
        """The house rule: an explicit parameter always wins over config."""
        model = self._model(norm_first=False, config=Config(norm_first=True))
        self.assertFalse(model.transformer.encoder.layers[0].norm_first)

    def test_pre_norm_trains_a_step_without_warning(self):
        """Pre-norm must be usable, not merely constructible.

        PyTorch warns that it is disabling the nested-tensor fast path when
        ``norm_first=True``. We disable that path ourselves regardless, so the warning
        describes a decision already made -- and left unfiltered it would surface in
        every student notebook that tried pre-norm.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any warning becomes a failure here
            model = self._model(norm_first=True)
            src = torch.tensor([[2, 7, 8, 3]])
            tgt = torch.tensor([[2, 5, 6, 3]])
            out = model(src, tgt)
        self.assertEqual(out.shape, (1, 4, 50))
        self.assertFalse(model.transformer.encoder.use_nested_tensor)


class EmbeddingInitIsSelectable(unittest.TestCase):
    """``embedding_init`` chooses how the token embeddings start.

    The model multiplies embeddings by sqrt(d_model) before adding a positional
    encoding bounded by 1. Left at ``nn.Embedding``'s N(0, 1), they start sqrt(d_model)
    times the size of the position signal, and a model learns word order slowly: on
    100,000 English-German pairs at d_model 256 that cost about half the BLEU
    (notes/reports/embedding-init.md). ``"scaled"`` starts them at N(0, 1/d_model).
    """

    D_MODEL = 64

    def _model(self, **kwargs):
        """A small transformer; ``kwargs`` go to ``SimpleTransformer``."""
        return SimpleTransformer(
            src_vocab_size=50,
            tgt_vocab_size=50,
            d_model=self.D_MODEL,
            n_heads=4,
            num_encoder_layers=1,
            num_decoder_layers=1,
            d_ff=64,
            pad_idx=0,
            **kwargs,
        )

    def test_default_leaves_embeddings_and_random_stream_as_before(self):
        """The default builds, seed for seed, exactly what earlier versions built.

        Students mid-project compare runs trained before and after the change, so the
        default must not move a single weight until it is changed on purpose.
        """
        torch.manual_seed(0)
        default = self._model()
        torch.manual_seed(0)
        explicit = self._model(embedding_init="pytorch")
        self.assertEqual(default.embedding_init, "pytorch")
        for (name, a), (_, b) in zip(
            default.state_dict().items(), explicit.state_dict().items()
        ):
            self.assertTrue(torch.equal(a, b), f"{name} differs")
        spread = default.src_tok_emb.weight[1:].std().item()
        self.assertAlmostEqual(spread, 1.0, delta=0.1)

    def test_scaled_starts_embeddings_at_one_over_root_d_model(self):
        """After embed()'s sqrt(d_model), a scaled embedding has spread about 1."""
        model = self._model(embedding_init="scaled")
        for emb in (model.src_tok_emb, model.tgt_tok_emb):
            spread = emb.weight[1:].std().item()
            self.assertAlmostEqual(
                spread * self.D_MODEL**0.5,
                1.0,
                delta=0.1,
                msg=f"scaled embeddings have spread {spread:.4f}, "
                f"expected about {self.D_MODEL**-0.5:.4f}",
            )

    def test_scaled_keeps_the_padding_row_zero(self):
        """Re-initializing must not undo nn.Embedding's zeroed padding row."""
        model = self._model(embedding_init="scaled")
        for emb in (model.src_tok_emb, model.tgt_tok_emb):
            self.assertTrue(torch.equal(emb.weight[0], torch.zeros(self.D_MODEL)))

    def test_config_selects_scaled_and_explicit_argument_wins(self):
        """The config route works, and an explicit argument beats it."""
        cfg = Config(embedding_init="scaled")
        self.assertEqual(self._model(config=cfg).embedding_init, "scaled")
        self.assertEqual(
            self._model(embedding_init="pytorch", config=cfg).embedding_init,
            "pytorch",
        )

    def test_an_unknown_value_is_refused(self):
        """A typo fails at construction, naming the values allowed."""
        with self.assertRaisesRegex(ValueError, "pytorch"):
            self._model(embedding_init="scaledd")
        with self.assertRaisesRegex(ValueError, "pytorch"):
            Config(embedding_init="xavier")

    def test_not_recorded_in_model_config(self):
        """A checkpoint stays loadable by versions without the argument."""
        self.assertNotIn(
            "embedding_init", self._model(embedding_init="scaled").model_config
        )


class EmbeddingInitLearnsWordOrder(unittest.TestCase):
    """The behaviour the setting exists for: learning a task that is all position.

    Reversing a sequence is solved only by knowing where each token is. In 150 steps
    the scaled model gets nearly every token right and the pytorch one under half,
    across seeds 0 to 2 (0.995 to 1.0 against 0.41 to 0.42 when this was written), so
    the two thresholds sit far from both.
    """

    PAD, SOS, EOS, VOCAB, LENGTH = 0, 1, 2, 16, 8

    def _batch(self, generator, n):
        x = torch.randint(3, self.VOCAB, (n, self.LENGTH), generator=generator)
        src = torch.cat([x, torch.full((n, 1), self.EOS)], 1)
        tgt = torch.cat(
            [torch.full((n, 1), self.SOS), x.flip(1), torch.full((n, 1), self.EOS)], 1
        )
        return src, tgt

    def _token_accuracy(self, embedding_init, steps=150):
        torch.manual_seed(0)
        model = SimpleTransformer(
            self.VOCAB,
            self.VOCAB,
            d_model=64,
            n_heads=4,
            num_encoder_layers=2,
            num_decoder_layers=2,
            d_ff=256,
            dropout=0.0,
            pad_idx=self.PAD,
            embedding_init=embedding_init,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=self.PAD)
        generator = torch.Generator().manual_seed(0)
        for _ in range(steps):
            src, tgt = self._batch(generator, 32)
            logits = model(src, tgt[:, :-1])
            loss = loss_fn(logits.reshape(-1, self.VOCAB), tgt[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            src, tgt = self._batch(torch.Generator().manual_seed(999), 256)
            predicted = model(src, tgt[:, :-1]).argmax(-1)
        return (predicted == tgt[:, 1:]).float().mean().item()

    def test_scaled_learns_to_reverse(self):
        accuracy = self._token_accuracy("scaled")
        self.assertGreater(
            accuracy, 0.9, f"scaled reached token accuracy {accuracy:.3f}"
        )

    def test_pytorch_init_learns_it_slowly(self):
        """The defect itself, kept visible: if this fails, the default's story changed."""
        accuracy = self._token_accuracy("pytorch")
        self.assertLess(
            accuracy, 0.7, f"pytorch init reached token accuracy {accuracy:.3f}"
        )


if __name__ == "__main__":
    unittest.main()
