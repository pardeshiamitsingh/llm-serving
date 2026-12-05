"""
LAB 02 — The KV Cache
=====================
In attention, every new token must look at the Keys and Values of all previous
tokens. Without a cache, step t recomputes K and V for all t tokens again,
so generating N tokens costs O(N^2) work. With a KV cache, each step computes
K,V for ONE new token and appends it: O(N) total.

The price is MEMORY. The cache for each token is:

    bytes_per_token = 2 (K and V) * n_layers * n_kv_heads * head_dim * bytes_per_elem

This memory, not the model weights, is usually what limits how many
concurrent requests a server can hold.

Run:  uv run python labs/lab02_kv_cache.py
"""
import os
import torch
from common import load, Timer, header, DEV

tok, model = load()
prompt = tok("Once upon a time", return_tensors="pt").input_ids.to(DEV)
N = int(os.environ.get("N", 128))   # try: N=256 uv run python labs/lab02_kv_cache.py

@torch.no_grad()
def generate_no_cache():
    ids = prompt
    for _ in range(N):
        logits = model(ids, use_cache=False).logits
        ids = torch.cat([ids, logits[:, -1:].argmax(-1)], dim=1)


@torch.no_grad()
def generate_with_cache():
    out = model(prompt, use_cache=True)
    past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    for _ in range(N - 1):
        out = model(nxt, past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)


# WARM-UP: the first time the GPU sees each new tensor shape it does one-time setup work.
# Both loops create a new shape every step, so an un-warmed first run can be ~2x slower
# and would make the comparison unfair. Run each once untimed, then measure.
print(f"Warming up both methods at N={N} (untimed)...")
generate_no_cache()
generate_with_cache()

header(f"Generate {N} tokens WITHOUT a KV cache (recompute everything each step)")
with Timer() as t_nocache:
    generate_no_cache()
print(f"{t_nocache.ms:.0f} ms")

header(f"Generate {N} tokens WITH a KV cache")
with Timer() as t_cache:
    generate_with_cache()
print(f"{t_cache.ms:.0f} ms   speedup: {t_nocache.ms / t_cache.ms:.1f}x")

header("How big is the KV cache?")
cfg = model.config
head_dim = cfg.hidden_size // cfg.num_attention_heads
n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
bpe = 2  # fp16
per_tok = 2 * cfg.num_hidden_layers * n_kv * head_dim * bpe
print(f"layers={cfg.num_hidden_layers} q_heads={cfg.num_attention_heads} "
      f"kv_heads={n_kv} head_dim={head_dim}")
print(f"KV cache per token: {per_tok / 1024:.1f} KiB")
print(f"Model weights     : {sum(p.numel() for p in model.parameters()) * bpe / 2**20:.0f} MiB")
for ctx, users in [(2048, 1), (2048, 64), (8192, 64)]:
    print(f"  {users:3d} users x {ctx:5d} ctx -> {per_tok * ctx * users / 2**30:6.2f} GiB of KV cache")

header("Same math for a real production model: Llama-3-8B (fp16)")
L, kvh, hd = 32, 8, 128
llama = 2 * L * kvh * hd * 2
llama_mha = 2 * L * 32 * hd * 2
print(f"With GQA (8 KV heads) : {llama / 1024:.0f} KiB/token")
print(f"If it were full MHA   : {llama_mha / 1024:.0f} KiB/token  (4x more!)")
print(f"64 users x 8k ctx with GQA = {llama * 8192 * 64 / 2**30:.0f} GiB, more than the 16 GB of weights")

print("""
TAKEAWAYS
- The KV cache turns O(N^2) generation into O(N), so every serving engine uses it.
- KV memory grows with (concurrent users x context length). It is the main limit on batch size.
- GQA/MQA (fewer KV heads than query heads) exist mainly to shrink this cache.
- Tricks that attack this cost: PagedAttention (lab 05), KV quantization (fp8/int8),
  prefix caching (share the KV of a common system prompt across requests).

TRY
1. Raise N to 256 and 512. How does the no-cache time grow compared with the cached one?
2. Work out how many 4k-context users fit in 24 GB of free memory for Llama-3-8B.
""")
