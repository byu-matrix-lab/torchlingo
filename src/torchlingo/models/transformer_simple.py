"""Simple transformer-based sequence-to-sequence model.

This module implements a basic transformer encoder-decoder architecture for
sequence-to-sequence tasks such as neural machine translation. It uses the
classic sinusoidal positional encoding from "Attention is All You Need" and
PyTorch's built-in Transformer layers with batch-first computation.

The model automatically generates causal masks for the decoder and padding masks
for both encoder and decoder based on vocabulary padding indices.

Typical usage:
    >>> model = SimpleTransformer(src_vocab_size=1000, tgt_vocab_size=1000)
    >>> src = torch.randint(0, 1000, (2, 10))
    >>> tgt = torch.randint(0, 1000, (2, 15))
    >>> output = model(src, tgt)
    >>> output.shape
    torch.Size([2, 15, 1000])

References:
    - Vaswani et al. (2017): "Attention is All You Need"
"""

import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn

from ..config import EMBEDDING_INITS, Config, get_default_config
from .positional import SinusoidalPositionalEncoding


@contextmanager
def capture_cross_attention(
    decoder: nn.TransformerDecoder,
) -> Iterator[list[torch.Tensor]]:
    """Temporarily make a PyTorch decoder hand back its cross-attention weights.

    Getting these out of `nn.Transformer` is harder than it should be, and the
    reason is worth understanding.

    Attention weights are computed as an intermediate value inside
    `nn.MultiheadAttention`, which will return them if asked. But
    `TransformerDecoderLayer._mha_block` calls it with `need_weights=False`
    hardcoded::

        x = self.multihead_attn(x, mem, mem, ..., need_weights=False)[0]

    That is a deliberate performance choice: `need_weights=False` lets PyTorch
    take a fused attention kernel that never materializes the full attention
    matrix, which is faster and uses less memory. The weights are not hidden,
    they are genuinely never built.

    So a forward hook on `multihead_attn` captures ``(output, None)``. To get
    the weights you have to change the call itself. This wraps each layer's
    `multihead_attn.forward` for the duration of the block, forcing
    `need_weights=True`, recording what comes back, and restoring the original
    afterwards. The cost is real, which is why it is opt-in rather than always
    on.

    Args:
        decoder (nn.TransformerDecoder): The decoder whose layers to instrument.

    Yields:
        list[torch.Tensor]: Filled on exit with one tensor per decoder layer, in
            layer order, each of shape ``(batch, tgt_len, src_len)`` with the
            heads averaged.

    Example:
        >>> import torch
        >>> model = SimpleTransformer(src_vocab_size=20, tgt_vocab_size=20,
        ...                           d_model=16, n_heads=2,
        ...                           num_encoder_layers=1, num_decoder_layers=1)
        >>> src, tgt = torch.tensor([[2, 5, 3]]), torch.tensor([[2, 7]])
        >>> with capture_cross_attention(model.transformer.decoder) as weights:
        ...     _ = model(src, tgt)
        >>> weights[0].shape
        torch.Size([1, 2, 3])
    """
    captured: list[torch.Tensor] = []
    originals = []

    for layer in decoder.layers:
        attn = layer.multihead_attn
        original = attn.forward
        # Whether `forward` was already an instance attribute decides how to
        # undo this. Normally it is not -- it resolves to the class method --
        # so restoring means deleting what we set, not assigning a bound method
        # back, which would leave the object subtly different from how we found
        # it.
        originals.append((attn, original, "forward" in attn.__dict__))

        def wrapped(*args, _original=original, **kwargs):
            kwargs["need_weights"] = True
            # Average across heads: one map per (target position, source
            # position) is what a reader can actually look at. Per-head maps
            # are available by passing average_attn_weights=False here.
            kwargs.setdefault("average_attn_weights", True)
            output, weights = _original(*args, **kwargs)
            captured.append(weights)
            return output, weights

        attn.forward = wrapped

    try:
        yield captured
    finally:
        # Restore even if the forward pass raised, or the model stays slow and
        # keeps appending to a list nobody is reading.
        for attn, original, had_own_attribute in originals:
            if had_own_attribute:
                attn.forward = original
            else:
                del attn.forward


@contextmanager
def capture_self_attention(
    encoder: nn.TransformerEncoder, average_heads: bool = True
) -> Iterator[list[torch.Tensor]]:
    """Temporarily record a PyTorch encoder's self-attention weights.

    The encoder's counterpart to `capture_cross_attention`, and it has to work
    differently. In eval mode under `torch.no_grad()`, which is exactly when you
    would inspect a trained model, `TransformerEncoderLayer` takes a fused fast
    path that never calls `self_attn.forward` at all, so wrapping that method,
    as `capture_cross_attention` does on the decoder, would record nothing.

    Instead, a forward pre-hook on each layer sees the layer's input and masks
    before either path runs, and repeats the layer's self-attention call with
    `need_weights=True`. The repeat is an extra computation, but an exact one:
    same input, same weights, same masks, and for a pre-norm layer the same
    `norm1` applied first. The layer's own output is untouched.

    Args:
        encoder (nn.TransformerEncoder): The encoder whose layers to instrument.
        average_heads (bool): True for one map per layer, the heads averaged;
            False to keep each head separately. Defaults to True.

    Yields:
        list[torch.Tensor]: Filled on exit with one tensor per encoder layer, in
            layer order, each of shape ``(batch, src_len, src_len)`` with the
            heads averaged, or ``(batch, n_heads, src_len, src_len)`` without.

    Example:
        >>> import torch
        >>> model = SimpleTransformer(src_vocab_size=20, tgt_vocab_size=20,
        ...                           d_model=16, n_heads=2,
        ...                           num_encoder_layers=1, num_decoder_layers=1)
        >>> src = torch.tensor([[2, 5, 3]])
        >>> with capture_self_attention(model.transformer.encoder,
        ...                             average_heads=False) as weights:
        ...     _ = model.encode(src)
        >>> weights[0].shape
        torch.Size([1, 2, 3, 3])
    """
    captured: list[torch.Tensor] = []
    handles = []

    def hook(layer, args, kwargs):
        x = args[0] if args else kwargs["src"]
        if layer.norm_first:
            x = layer.norm1(x)
        _, weights = layer.self_attn(
            x,
            x,
            x,
            attn_mask=kwargs.get("src_mask"),
            key_padding_mask=kwargs.get("src_key_padding_mask"),
            need_weights=True,
            average_attn_weights=average_heads,
        )
        captured.append(weights.detach())

    for layer in encoder.layers:
        handles.append(layer.register_forward_pre_hook(hook, with_kwargs=True))

    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


class SimpleTransformer(nn.Module):
    """Transformer encoder-decoder model with sinusoidal positional encoding.

    A standard transformer architecture combining an encoder and decoder, each
    composed of stacked multi-head self-attention and feed-forward layers. Uses
    the fixed sinusoidal positional encoding from Vaswani et al. (2017).
    Embeddings are multiplied by sqrt(d_model) before the positions are added, as in
    that paper; ``embedding_init`` below decides how large that makes them.

    Args:
        src_vocab_size (int): Size of the source vocabulary.
        tgt_vocab_size (int): Size of the target vocabulary.
        d_model (int, optional): Model hidden dimension. Defaults to 512.
        n_heads (int, optional): Number of attention heads. Defaults to 8.
        num_encoder_layers (int, optional): Number of encoder transformer blocks. Defaults to 6.
        num_decoder_layers (int, optional): Number of decoder transformer blocks. Defaults to 6.
        d_ff (int, optional): Feed-forward inner dimension. Defaults to 2048.
        max_seq_length (int, optional): Maximum sequence length for the positional
            encoding table. Defaults to 512.
        dropout (float, optional): Dropout rate throughout the model. Defaults to 0.1.
        pad_idx (int, optional): Padding token index. Falls back to config.pad_idx.
        norm_first (bool, optional): ``False`` for post-norm,
            ``LayerNorm(x + Sublayer(x))``, which is the ordering of Vaswani et al.
            (2017) and the default here. ``True`` for pre-norm,
            ``x + Sublayer(LayerNorm(x))``, which is what most Transformers published
            since 2017 use: it trains more stably at depth and usually needs no
            learning-rate warmup. Falls back to config.norm_first.
        embedding_init (str, optional): How the token embeddings start.
            ``"pytorch"`` keeps ``nn.Embedding``'s N(0, 1), which the
            ``sqrt(d_model)`` scaling in ``embed()`` makes ``sqrt(d_model)`` times
            the size of the positional encoding. ``"scaled"`` starts them at
            N(0, 1/d_model), the size of the positional encoding after scaling, as
            Vaswani et al. (2017) do; it trains to a much better model
            (``notes/reports/embedding-init.md``). Falls back to
            config.embedding_init.
        config (Config, optional): Configuration object. Defaults to default config.

    Attributes:
        d_model (int): Model dimension.
        max_seq_length (int): Maximum sequence length.
        norm_first (bool): True if this model is pre-norm, False if post-norm.
        embedding_init (str): How the token embeddings were initialized.
        pad_idx (int): Resolved padding index.
        model_config (dict): Every constructor setting, resolved; passing it back
            as ``SimpleTransformer(**model_config)`` builds the same architecture.
        src_tok_emb (nn.Embedding): Source token embedding layer.
        tgt_tok_emb (nn.Embedding): Target token embedding layer.
        pos_encoding (SinusoidalPositionalEncoding): Positional encoding module.
        transformer (nn.Transformer): PyTorch transformer with encoder and decoder.
        generator (nn.Linear): Output projection to target vocabulary logits.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int | None = None,
        n_heads: int | None = None,
        num_encoder_layers: int | None = None,
        num_decoder_layers: int | None = None,
        d_ff: int | None = None,
        max_seq_length: int | None = None,
        dropout: float | None = None,
        pad_idx: int | None = None,
        norm_first: bool | None = None,
        embedding_init: str | None = None,
        config: Config | None = None,
    ) -> None:
        super().__init__()
        cfg = config if config is not None else get_default_config()
        self.pad_idx = pad_idx if pad_idx is not None else cfg.pad_idx
        d_model = d_model if d_model is not None else cfg.d_model
        n_heads = n_heads if n_heads is not None else cfg.n_heads
        num_encoder_layers = (
            num_encoder_layers
            if num_encoder_layers is not None
            else cfg.num_encoder_layers
        )
        num_decoder_layers = (
            num_decoder_layers
            if num_decoder_layers is not None
            else cfg.num_decoder_layers
        )
        d_ff = d_ff if d_ff is not None else cfg.d_ff
        max_seq_length = (
            max_seq_length if max_seq_length is not None else cfg.max_seq_length
        )
        dropout = dropout if dropout is not None else cfg.dropout
        norm_first = norm_first if norm_first is not None else cfg.norm_first
        embedding_init = (
            embedding_init if embedding_init is not None else cfg.embedding_init
        )
        if embedding_init not in EMBEDDING_INITS:
            raise ValueError(
                f"embedding_init must be one of {list(EMBEDDING_INITS)}, "
                f"got {embedding_init!r}"
            )

        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.dropout = dropout
        self.norm_first = norm_first
        # Not in model_config: it decides only the starting weights, which a loaded
        # checkpoint replaces, so a rebuild does not need it, and leaving it out keeps
        # new checkpoints loadable by library versions without this argument.
        self.embedding_init = embedding_init
        # Every setting, resolved, so a checkpoint can rebuild this exact model
        # without the code that built it (see torchlingo.checkpoint.load_model).
        self.model_config = {
            "src_vocab_size": src_vocab_size,
            "tgt_vocab_size": tgt_vocab_size,
            "d_model": d_model,
            "n_heads": n_heads,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "d_ff": d_ff,
            "max_seq_length": max_seq_length,
            "dropout": dropout,
            "pad_idx": self.pad_idx,
            "norm_first": norm_first,
        }

        self.src_tok_emb = nn.Embedding(
            src_vocab_size, d_model, padding_idx=self.pad_idx
        )
        self.tgt_tok_emb = nn.Embedding(
            tgt_vocab_size, d_model, padding_idx=self.pad_idx
        )
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model, max_seq_length, dropout=dropout
        )
        # `norm_first=True` makes nn.Transformer warn that it is disabling the
        # nested-tensor fast path. We disable that path ourselves on the next line and
        # always have, so the warning reports a decision already made -- and it would
        # otherwise appear in every student's notebook the moment they tried pre-norm.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*enable_nested_tensor is True.*",
                category=UserWarning,
            )
            self.transformer = nn.Transformer(
                d_model=d_model,
                nhead=n_heads,
                num_encoder_layers=num_encoder_layers,
                num_decoder_layers=num_decoder_layers,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True,
                norm_first=norm_first,
            )
        # Disable the encoder's nested-tensor fast path. In eval mode with a
        # padding mask, PyTorch converts the batch to a nested tensor, and the
        # op that does it is not implemented for Apple's MPS backend -- so
        # encode() raises NotImplementedError on any Apple Silicon GPU. The fast
        # path is a padding optimization only: disabling it changes speed, not
        # results, which the decoding tests assert. nn.Transformer does not
        # expose the constructor argument, so it is set on the encoder here.
        self.transformer.encoder.use_nested_tensor = False

        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize linear layers with Xavier uniform, and the embeddings as asked.

        Applies Xavier uniform initialization to all linear layer weights and
        zero initialization to biases. This helps stabilize training by preventing
        saturated activations early in training.

        With ``embedding_init="scaled"`` the token embeddings are then drawn from
        N(0, 1/d_model), so that after ``embed()`` multiplies them by sqrt(d_model)
        each dimension has spread about 1, the size of the positional encoding it
        is added to. The padding row stays zero. With ``"pytorch"`` they are left
        at ``nn.Embedding``'s N(0, 1), and nothing here draws a random number, so a
        seeded model is exactly what earlier versions built.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if self.embedding_init == "scaled":
            for emb in (self.src_tok_emb, self.tgt_tok_emb):
                nn.init.normal_(emb.weight, mean=0.0, std=self.d_model**-0.5)
                if emb.padding_idx is not None:
                    with torch.no_grad():
                        emb.weight[emb.padding_idx].zero_()

    def encode(
        self, src: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode source sequence using the transformer encoder.

        Embeds source tokens, adds sinusoidal positional encodings, then passes
        the result through the transformer encoder stack.

        Args:
            src (torch.Tensor): Source token indices of shape (batch_size, src_len).
            src_key_padding_mask (torch.Tensor, optional): Boolean mask where True indicates
                padding positions to ignore. Shape (batch_size, src_len). Defaults to None.

        Returns:
            torch.Tensor: Encoded source representation of shape (batch_size, src_len, d_model).
        """
        src_emb = self._embed(src, is_src=True)
        return self.transformer.encoder(
            src_emb, src_key_padding_mask=src_key_padding_mask
        )

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode target sequence using the transformer decoder and encoder output.

        Embeds target tokens, adds sinusoidal positional encodings, then passes
        them through the transformer decoder with cross-attention to the encoder output.
        The decoder is typically run with a causal mask to prevent attending to future tokens.

        Args:
            tgt (torch.Tensor): Target token indices of shape (batch_size, tgt_len).
            memory (torch.Tensor): Encoded source from encoder output, shape (batch_size, src_len, d_model).
            src_key_padding_mask (torch.Tensor, optional): Mask for encoder output padding.
                Shape (batch_size, src_len). Defaults to None.
            tgt_key_padding_mask (torch.Tensor, optional): Mask for target padding.
                Shape (batch_size, tgt_len). Defaults to None.
            tgt_mask (torch.Tensor, optional): Causal mask for target self-attention.
                Shape (tgt_len, tgt_len). Defaults to None.

        Returns:
            torch.Tensor: Decoder output logits of shape (batch_size, tgt_len, tgt_vocab_size).
        """
        tgt_emb = self._embed(tgt, is_src=False)
        dec = self.transformer.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return self.generator(dec)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode source and decode target in a single forward pass.

        Automatically generates padding and causal masks if not provided.
        Calls encode() to process source sequences, then decode() to generate
        target sequence predictions.

        Args:
            src (torch.Tensor): Source token indices of shape (batch_size, src_len).
            tgt (torch.Tensor): Target token indices of shape (batch_size, tgt_len).
            src_key_padding_mask (torch.Tensor, optional): Boolean mask for source padding.
                If None, generated automatically from padding index. Defaults to None.
            tgt_key_padding_mask (torch.Tensor, optional): Boolean mask for target padding.
                If None, generated automatically from padding index. Defaults to None.
            tgt_mask (torch.Tensor, optional): Causal mask for target self-attention.
                If None, generated automatically. Defaults to None.
            return_attention (bool, optional): Also return the decoder's
                cross-attention weights, showing which source positions each
                target position attended to. Off by default because capturing
                them costs a faster attention kernel. Matches the same argument
                on :class:`~torchlingo.models.SimpleSeq2SeqLSTM`, so the call is
                identical on either architecture. Defaults to False.

        Returns:
            torch.Tensor: Logits of shape (batch_size, tgt_len, tgt_vocab_size).
            If ``return_attention`` is True, returns ``(logits, weights)``
            instead, where weights has shape (batch_size, tgt_len, src_len) and
            comes from the **last** decoder layer, heads averaged. Use
            :func:`capture_cross_attention` directly for every layer.

        Example:
            The same call shape as the LSTM, so tooling works on both.
            **Call ``eval()`` first**: in training mode, attention dropout
            randomly zeroes weights and rescales the rest, so the rows will not
            sum to 1 and the map you plot is not the one inference uses.

            >>> import torch
            >>> model = SimpleTransformer(src_vocab_size=20, tgt_vocab_size=20,
            ...                           d_model=16, n_heads=2,
            ...                           num_encoder_layers=1,
            ...                           num_decoder_layers=1)
            >>> _ = model.eval()
            >>> src, tgt = torch.tensor([[2, 5, 9, 3]]), torch.tensor([[2, 7, 8]])
            >>> with torch.no_grad():
            ...     logits, weights = model(src, tgt, return_attention=True)
            >>> weights.shape
            torch.Size([1, 3, 4])

            Each row is a distribution over source positions, so it sums to 1:

            >>> bool(torch.allclose(weights.sum(-1), torch.ones(1, 3), atol=1e-5))
            True
        """
        if src_key_padding_mask is None:
            src_key_padding_mask = create_key_padding_mask(src, pad_idx=self.pad_idx)
        if tgt_key_padding_mask is None:
            tgt_key_padding_mask = create_key_padding_mask(tgt, pad_idx=self.pad_idx)
        if tgt_mask is None:
            tgt_mask = create_causal_mask(tgt.size(1), tgt.device)
        memory = self.encode(src, src_key_padding_mask)

        if not return_attention:
            return self.decode(
                tgt,
                memory,
                src_key_padding_mask=src_key_padding_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                tgt_mask=tgt_mask,
            )

        with capture_cross_attention(self.transformer.decoder) as weights:
            logits = self.decode(
                tgt,
                memory,
                src_key_padding_mask=src_key_padding_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                tgt_mask=tgt_mask,
            )
        # The last layer by convention: it sits closest to the output and is
        # what alignment visualizations normally show. Earlier layers are
        # available through `capture_cross_attention` if you want to compare.
        return logits, weights[-1]

    def _embed(self, tokens: torch.Tensor, is_src: bool) -> torch.Tensor:
        """Embed and scale tokens, then add sinusoidal positional encodings.

        Looks up token embeddings, multiplies them by sqrt(d_model), then adds the
        positional encodings. The two are the same size when the embeddings started
        at N(0, 1/d_model), which is ``embedding_init="scaled"``; with the default
        start, the embeddings are sqrt(d_model) times larger.

        Args:
            tokens (torch.Tensor): Token indices of shape (batch_size, seq_len).
            is_src (bool): If True, use source embeddings; otherwise use target embeddings.

        Returns:
            torch.Tensor: Position-aware embeddings of shape (batch_size, seq_len, d_model).
        """
        tok_emb = self.src_tok_emb(tokens) if is_src else self.tgt_tok_emb(tokens)
        tok_emb = tok_emb * math.sqrt(self.d_model)
        return self.pos_encoding(tok_emb)


def create_key_padding_mask(
    seq: torch.Tensor,
    pad_idx: int | None = None,
    config: Config | None = None,
) -> torch.Tensor:
    """Create a key padding mask from a sequence.

    Identifies padding token positions in a sequence for use in attention masks.
    Padding masks are boolean tensors where True indicates positions to mask (ignore).

    Args:
        seq (torch.Tensor): Token indices of shape (batch_size, seq_len).
        pad_idx (int, optional): Padding token index. Falls back to config.pad_idx.
        config (Config, optional): Configuration object. Defaults to default config.

    Returns:
        torch.Tensor: Boolean mask of shape (batch_size, seq_len) where True indicates padding positions.
    """
    cfg = config if config is not None else get_default_config()
    pad_idx = pad_idx if pad_idx is not None else cfg.pad_idx
    return seq == pad_idx


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Create a causal (autoregressive) mask for transformer decoder.

    Generates an upper triangular boolean mask where True indicates attention
    positions that should be masked. Prevents decoder from attending to future
    tokens, enforcing causal/autoregressive generation.

    Args:
        seq_len (int): Sequence length.
        device (torch.device): Device to create the mask on (cpu, cuda, etc.).

    Returns:
        torch.Tensor: Boolean mask of shape (seq_len, seq_len) with True in upper triangle
            (excluding diagonal), indicating masked positions.
    """
    return torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1
    )


def create_masks(
    src: torch.Tensor,
    tgt: torch.Tensor,
    pad_idx: int | None = None,
    config: Config | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create all necessary masks for transformer encoder-decoder.

    Convenience function to generate source padding mask, target padding mask,
    and target causal mask in a single call.

    Args:
        src (torch.Tensor): Source token sequence of shape (batch_size, src_len).
        tgt (torch.Tensor): Target token sequence of shape (batch_size, tgt_len).
        pad_idx (int, optional): Padding token index. Falls back to config.pad_idx.
        config (Config, optional): Configuration object. Defaults to default config.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
            - src_key_padding_mask: Boolean mask for source padding of shape (batch_size, src_len).
            - tgt_key_padding_mask: Boolean mask for target padding of shape (batch_size, tgt_len).
            - tgt_mask: Causal mask for target of shape (tgt_len, tgt_len).
    """
    cfg = config if config is not None else get_default_config()
    pad_idx = pad_idx if pad_idx is not None else cfg.pad_idx
    return (
        create_key_padding_mask(src, pad_idx=pad_idx),
        create_key_padding_mask(tgt, pad_idx=pad_idx),
        create_causal_mask(tgt.size(1), tgt.device),
    )
