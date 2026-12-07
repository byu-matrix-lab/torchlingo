# Do the course's models train on a Colab GPU, and what does use_amp=True buy there? PR #446.
# Written for a T4; it runs on any Colab GPU (Task #170).
#
# Run in one Colab cell on a GPU runtime:
#   !curl -sLO https://raw.githubusercontent.com/byu-matrix-lab/torchlingo/main/scripts/colab_t4_probe.py
#   %run colab_t4_probe.py
# Kept here, as colab_memory_probe.py is, because its output means nothing without the code.
#
# Through train_model itself, so the library's own mixed-precision path is what is timed:
# A8's model (56.4M at 8,000 pieces) at batch 64, worst case (every sentence at the length),
# 32-bit against use_amp=True, for A8 (50,000 words, length 102) and A9 (8,000 pieces, 180).
# Then the resume that crashed before PR #446: a 32-bit checkpoint resumed with use_amp=True.
# Then NLLB-600M at A14's batch of 16, in the precision fine_tune uses on this GPU (32-bit on a
# T4, bfloat16 from an A100 or L4 on), for peak memory. Last, the largest vocabulary and length
# together (50,000 words, 180), where colab_memory_probe.py found 32-bit too big for a T4: the
# 11.7M and 56.4M models. Last because running out of memory is an expected result there.
import gc
import subprocess
import sys

REF = "course"
SOURCE = f"torchlingo @ git+https://github.com/byu-matrix-lab/torchlingo@{REF}"
# The notebooks' two lines: dependencies, then this ref's code over any same-version install.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", SOURCE], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps",
                SOURCE], check=True)
import tempfile  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

from torchlingo.config import Config  # noqa: E402
from torchlingo.models import SimpleTransformer  # noqa: E402
from torchlingo.training import _amp_dtype, train_model  # noqa: E402
from torchlingo.training_checkpoint import TrainingCheckpointer  # noqa: E402

assert torch.cuda.is_available(), "Runtime > Change runtime type > T4 GPU"
dev = torch.device("cuda")
free, total = torch.cuda.mem_get_info()
print(f"{torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}, "
      f"{total / 2**30:.1f} GiB ({free / 2**30:.1f} free); torch {torch.__version__}")
print(f"is_bf16_supported(): {torch.cuda.is_bf16_supported()};  use_amp picks {_amp_dtype(dev)}")
G = 2**30
DIMS = dict(d_model=512, n_heads=8, num_encoder_layers=6, num_decoder_layers=6, d_ff=2048,
            batch_size=64, num_workers=0, embedding_init="scaled")
SMALL = {**DIMS, "d_model": 256, "num_encoder_layers": 3, "num_decoder_layers": 3, "d_ff": 1024}


def batches(vocab, length, n, cfg):
    torch.manual_seed(0)
    out = []
    for _ in range(n):
        src = torch.randint(4, vocab, (64, length))
        tgt = torch.randint(4, vocab, (64, length))
        tgt[:, 0] = cfg.sos_idx
        out.append((src, tgt))
    return out


def run(vocab, length, amp, n=20, dims=DIMS):
    cfg = Config(**dims)
    model = SimpleTransformer(src_vocab_size=vocab, tgt_vocab_size=vocab, config=cfg).to(dev)
    data = batches(vocab, length, n, cfg)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        train_model(model, data[:3], None, num_epochs=1, device=dev, config=cfg, use_amp=amp,
                    gradient_clip=1.0)  # warm-up: kernels, allocator
        torch.cuda.synchronize()
        t = time.time()
        r = train_model(model, data, None, num_epochs=1, device=dev, config=cfg, use_amp=amp,
                        gradient_clip=1.0)
        torch.cuda.synchronize()
        ms = (time.time() - t) / n * 1000
        loss = r.train_losses[-1]
        return f"peak {torch.cuda.max_memory_allocated() / G:5.2f} GiB  {ms:6.0f} ms/batch  loss {loss:.3f}"
    except torch.cuda.OutOfMemoryError:
        return "OUT OF MEMORY"
    finally:
        del model
        torch.cuda.empty_cache()


results = {}
for label, vocab, length in [("A8: 50,000 words, len 102", 50_000, 102),
                             ("A9: 8,000 pieces, len 180", 8_000, 180)]:
    for amp in (False, True):
        results[(label, amp)] = run(vocab, length, amp)
        print(f"{label}  {'use_amp ' if amp else '32-bit  '}  {results[(label, amp)]}", flush=True)

# The resume PR #446 fixes: 32-bit checkpoint, resumed with use_amp=True (float16 on a T4).
cfg = Config(**DIMS)
data = batches(8_000, 40, 6, cfg)
with tempfile.TemporaryDirectory() as d:
    ck = TrainingCheckpointer("t4-probe", checkpoint_dir=d, save_every_steps=3, verbose=False)
    m = SimpleTransformer(src_vocab_size=8_000, tgt_vocab_size=8_000, config=cfg).to(dev)
    train_model(m, data, None, num_epochs=1, device=dev, config=cfg, checkpointer=ck)
    m = SimpleTransformer(src_vocab_size=8_000, tgt_vocab_size=8_000, config=cfg).to(dev)
    try:
        r = train_model(m, data, None, num_epochs=2, device=dev, config=cfg, use_amp=True,
                        checkpointer=ck)
        print(f"resume 32-bit -> use_amp: OK, epoch 2 loss {r.train_losses[-1]:.3f}")
    except RuntimeError as e:
        print(f"resume 32-bit -> use_amp: FAILED: {e}")
    del m
torch.cuda.empty_cache()

# A14: NLLB-600M, batch 16, Adafactor, in the precision fine_tune uses on this GPU.
bf16 = torch.cuda.get_device_capability(0)[0] >= 8
nllb = opt = None
try:
    from transformers import AutoModelForSeq2SeqLM
    from transformers.optimization import Adafactor

    nllb = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").to(dev)
    opt = Adafactor(nllb.parameters(), lr=1e-4, scale_parameter=False, relative_step=False,
                    warmup_init=False)
    nllb.train()
    for length in (60, 100, 140):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ids = torch.randint(4, 250_000, (16, length), device=dev)
        try:
            for _ in range(2):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    loss = nllb(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids).loss
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            print(f"A14 NLLB batch 16, len {length}: peak {torch.cuda.max_memory_allocated() / G:.2f} GiB")
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            print(f"A14 NLLB batch 16, len {length}: OUT OF MEMORY")
except Exception as e:  # noqa: BLE001
    print(f"A14 NLLB probe skipped: {type(e).__name__}: {e}")
nllb = opt = loss = ids = None
gc.collect()
torch.cuda.empty_cache()

# The largest vocabulary and length together. use_amp first: 32-bit may run out of memory.
for label, dims in [("11.7M", SMALL), ("56.4M", DIMS)]:
    for amp in (True, False):
        result = run(50_000, 180, amp, dims=dims)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{label}: 50,000 words, len 180  {'use_amp ' if amp else '32-bit  '}  {result}", flush=True)
print("done")
