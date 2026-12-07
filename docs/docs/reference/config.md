# Config

Configuration management for TorchLingo.

The `Config` class provides a centralized way to manage hyperparameters, file paths, and feature toggles. All TorchLingo functions accept an optional `config` parameter for customization.

## Quick Start

```python
from torchlingo.config import Config, get_default_config

# Use defaults
config = get_default_config()

# Customize
config = Config(
    batch_size=64,
    learning_rate=1e-4,
    d_model=512,
)

# Pass to functions
dataset = NMTDataset("data.tsv", config=config)
model = SimpleTransformer(..., config=config)
```

## API Reference

::: torchlingo.config.Config
    options:
      show_source: true
      members:
        - __init__
        - copy
        - to_dict
        - print

::: torchlingo.config.get_default_config
    options:
      show_source: true

## Configuration Categories

### Directory Paths

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `data_dir` | `data` | Data files directory |
| `checkpoint_dir` | `checkpoints` | Model checkpoints |
| `output_dir` | `outputs` | Generated outputs |

All three are under `base_dir`, the folder you are working in.

### Data Settings

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `data_format` | `"tsv"` | File format: `tsv`, `csv`, `parquet`, `json`, `txt` |
| `src_col` | `"src"` | Source column name |
| `tgt_col` | `"tgt"` | Target column name |

### Vocabulary Settings

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `min_freq` | `2` | Minimum token frequency |
| `vocab_size` | `32000` | Target vocab size (SentencePiece) |

### Special Tokens

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `pad_token` | `"<pad>"` | Padding token |
| `unk_token` | `"<unk>"` | Unknown token |
| `sos_token` | `"<sos>"` | Start of sequence |
| `eos_token` | `"<eos>"` | End of sequence |
| `pad_idx` | `0` | Padding index |
| `unk_idx` | `1` | Unknown index |
| `sos_idx` | `2` | SOS index |
| `eos_idx` | `3` | EOS index |

### Model Architecture

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `d_model` | `512` | Transformer hidden dimension |
| `n_heads` | `8` | Attention heads |
| `num_encoder_layers` | `6` | Encoder depth |
| `num_decoder_layers` | `6` | Decoder depth |
| `d_ff` | `2048` | Feed-forward dimension |
| `dropout` | `0.1` | Dropout rate |
| `max_seq_length` | `512` | Longest sequence, in tokens; `NMTDataset` cuts longer ones |
| `norm_first` | `False` | Normalize before each sublayer instead of after |
| `embedding_init` | `"pytorch"` | How embeddings start: `"pytorch"`, or `"scaled"`, which the course notebooks use |

### LSTM Settings

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `lstm_emb_dim` | `256` | Embedding dimension |
| `lstm_hidden_dim` | `512` | Hidden dimension |
| `lstm_num_layers` | `2` | Number of layers |
| `lstm_dropout` | `0.2` | Dropout rate |
| `lstm_attention` | `False` | Let the decoder attend over the encoder's outputs |
| `lstm_attn_type` | `"dot"` | Scorer: `"dot"` or `"additive"` |

### Training Settings

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `batch_size` | `64` | Batch size |
| `learning_rate` | `1e-4` | Learning rate |
| `num_steps` | `100000` | Training stops after this many optimizer steps, whatever `num_epochs` says; raise it for a long run on a large corpus |
| `patience` | `10` | Training stops after this many validations in a row without a better loss |
| `label_smoothing` | `0.1` | Label smoothing in the training loss |
| `scheduler_type` | `"cosine"` | LR scheduler: `"cosine"`, `"plateau"`, `"transformer"`, `"noam"`, or `"none"` |
| `scheduler_patience` | `3` | Validations without improvement before `plateau` scheduler halves the LR |
| `warmup_steps` | `4000` | Warmup steps for `cosine`, `transformer`, and `noam` schedulers |

The number of epochs is not a config setting: pass `num_epochs` to
[`train_model`](training.md).

### Experiment Tracking (TensorBoard)

| Parameter | Default | Description |
| --------- | ------- | ----------- |
| `use_tensorboard` | `False` | Enable TensorBoard logging |
| `tensorboard_dir` | `./runs` | Directory for TensorBoard event files |
| `experiment_name` | `"baseline"` | Experiment name (becomes subdirectory in tensorboard_dir) |
| `log_interval` | `100` | Steps between logging metrics |
| `val_interval` | `1000` | Steps between validation checks |
| `save_interval` | `5000` | Steps between checkpoint saves |

### Settings Nothing Reads

`Config` accepts these and the library ignores them. Pass the argument instead, where there is one:

| Field | Use instead |
| ----- | ----------- |
| `grad_clip` | `train_model(..., gradient_clip=1.0)` |
| `use_sentencepiece`, `use_bucketing`, `bucket_boundaries` | the arguments of the same names to [`create_dataloaders`](data_processing/batching.md) |
| `beam_size`, `length_penalty` | the arguments to [`translate_batch`](inference.md) |
| `use_greedy` | `translate_batch(..., decode_strategy=...)` |
| `tie_embeddings`, `use_compile`, `use_packed_projection`, `use_scaled_dot_product_attention` | not implemented |

## Examples

### Creating Custom Configs

```python
# Small model for testing
test_config = Config(
    d_model=64,
    n_heads=2,
    num_encoder_layers=1,
    num_decoder_layers=1,
    batch_size=8,
)

# Production model
prod_config = Config(
    d_model=512,
    n_heads=8,
    num_encoder_layers=6,
    num_decoder_layers=6,
    batch_size=64,
    learning_rate=5e-5,
)
```

### Copying and Modifying

```python
base = get_default_config()
experiment = base.copy()
experiment.learning_rate = 1e-5
experiment.batch_size = 128
```

### Recording What a Run Used

`config.print()` prints every setting, to keep with a run's output. You do not need to save the
config to reload a model: [`load_model`](checkpoint.md) reads the model's settings from its file.

## Module Constants

For maximum compatibility, module-level constants are also available:

```python
from torchlingo import config

print(config.BATCH_SIZE)      # Default batch size
print(config.DATA_DIR)        # Data directory path
print(config.PAD_IDX)         # Padding token index
```

!!! warning "Prefer Config Objects"
    Module constants are read-only. For customization, always use `Config` objects.
