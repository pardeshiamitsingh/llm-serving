"""
LAB 06 — Quantization: fewer bytes per weight = faster decode
=============================================================
Decode is memory-bandwidth-bound, so a rough upper bound is:

    max tokens/s (batch 1) ~= memory_bandwidth / bytes_of_weights

Halve the bytes per weight and you can roughly double single-user decode
speed, and free memory for KV cache. Common formats:
    fp16/bf16 (2 B)  ->  int8 / fp8 (1 B)  ->  int4 (0.5 B, GPTQ, AWQ, GGUF Q4)

This lab quantizes the real model weights by hand and measures the error,
so you can see what "per-tensor" vs "per-channel" vs "group-wise" scaling means.

Run:  uv run python labs/lab06_quantization.py
"""
import torch
from common import load, header, DEV

tok, model = load(dtype=torch.float32)


def quant_dequant(w, bits, group=None, per_channel=False):
    """Symmetric round-to-nearest quantization, then back to float to measure error."""
    qmax = 2 ** (bits - 1) - 1
    if group:
        shape = w.shape
        wg = w.reshape(-1, group)
        scale = wg.abs().amax(dim=1, keepdim=True) / qmax
        q = torch.clamp(torch.round(wg / scale), -qmax - 1, qmax)
        return (q * scale).reshape(shape)
    if per_channel:
        scale = w.abs().amax(dim=1, keepdim=True) / qmax
    else:
        scale = w.abs().max() / qmax
    q = torch.clamp(torch.round(w / scale), -qmax - 1, qmax)
    return q * scale


header("1) Weight memory and the decode speed limit")
n = sum(p.numel() for p in model.parameters())
bw = 400  # GB/s, ballpark for an M-series Max; an H100 is ~3350 GB/s
print(f"{'format':10} {'weights':>10} {'max tok/s @' + str(bw) + 'GB/s':>22} {'Llama-3-70B size':>18}")
for name, b in [("fp32", 4), ("fp16", 2), ("int8", 1), ("int4", 0.5)]:
    print(f"{name:10} {n * b / 2**20:8.0f}MiB {bw * 1e9 / (n * b):22.0f} {70e9 * b / 1e9:16.0f}GB")

header("2) Quantization error on one real weight matrix")
w = model.model.layers[10].mlp.down_proj.weight.data.float()
print(f"matrix shape {tuple(w.shape)}, max |w| = {w.abs().max():.3f}, mean |w| = {w.abs().mean():.4f}")
print("A few outliers make max |w| >> mean |w|, so a single scale wastes most of the int range.\n")
for label, kw in [("int8 per-tensor", dict(bits=8)),
                  ("int8 per-channel", dict(bits=8, per_channel=True)),
                  ("int4 per-tensor", dict(bits=4)),
                  ("int4 per-channel", dict(bits=4, per_channel=True)),
                  ("int4 group=128", dict(bits=4, group=128)),
                  ("int4 group=32", dict(bits=4, group=32))]:
    err = (quant_dequant(w, **kw) - w).norm() / w.norm()
    print(f"{label:18} relative error {err * 100:6.2f}%")

header("3) End-to-end: does the model still talk sense?")
prompt = tok("The capital of France is", return_tensors="pt").to(DEV)
original = {k: v.clone() for k, v in model.state_dict().items()}


def gen():
    out = model.generate(**prompt, max_new_tokens=20, do_sample=False)
    return tok.decode(out[0][prompt.input_ids.shape[1]:])


def perplexity(text):
    ids = tok(text, return_tensors="pt").input_ids.to(DEV)
    with torch.no_grad():
        return torch.exp(model(ids, labels=ids).loss).item()


sample = ("Large language models are neural networks trained on vast amounts of text. "
          "They predict the next token given the previous tokens, and can be used for "
          "translation, summarization, question answering and writing code.")
print(f"{'setting':18} {'ppl':>7}  output")
for label, kw in [("fp32 original", None),
                  ("int8 per-channel", dict(bits=8, per_channel=True)),
                  ("int4 group=32", dict(bits=4, group=32)),
                  ("int4 per-tensor", dict(bits=4))]:
    model.load_state_dict(original)
    if kw:
        with torch.no_grad():
            for name, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
                    mod.weight.copy_(quant_dequant(mod.weight.float(), **kw))
    print(f"{label:18} {perplexity(sample):7.2f}  {gen()!r}")
model.load_state_dict(original)

print("""
TAKEAWAYS
- Fewer bytes per weight = faster memory-bound decode and more room for KV cache.
- Outliers are the enemy: finer-grained scales (per-channel, groups of 32-128) keep error low.
- Real methods (GPTQ, AWQ, SmoothQuant) go further: calibration data, outlier handling.
- Small models suffer more from quantization than large ones. 4-bit 70B models work well;
  4-bit 135M, as you just saw, gets rough.
- This lab only SIMULATES quantization (dequantizes back to float). Real speedups need kernels
  that read int4/int8 directly, as in llama.cpp, vLLM, TensorRT-LLM and MLX.

TRY
1. Try bits=3 and bits=2 with group=32. Where does the model break?
2. `ollama pull llama3.2:1b` and compare its speed with a q8_0 variant (see lab 08).
""")
