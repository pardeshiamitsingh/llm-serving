"""
LAB 03 — Batching: why serving many users is nearly free (up to a point)
=======================================================================
Decode is memory-bandwidth-bound: each step loads ALL the weights to produce
ONE token per sequence. If you decode B sequences together, you load the
weights ONCE and do B times the math. Until compute becomes the bottleneck,
the step time barely grows, so throughput (tokens/s) scales almost linearly
with batch size.

Trade-off: throughput (total tokens/s, what the operator cares about) vs
latency (TPOT per user, what each user feels).

Run:  uv run python labs/lab03_batching.py
"""
import os
import torch
from common import load, Timer, header, DEV

tok, model = load()
STEPS = 32
# TRY 2: make the prompt longer, e.g.  REPEAT=10 uv run python labs/lab03_batching.py
REPEAT = int(os.environ.get("REPEAT", 1))
PROMPT = "Write a short story about a robot. " * REPEAT


@torch.no_grad()
def measure(B):
    """Prefill B copies of the prompt, then time STEPS decode steps. Returns ms per step."""
    enc = tok([PROMPT] * B, return_tensors="pt", padding=True).to(DEV)
    # logits_to_keep=1: only score the LAST position. Scoring every prompt position for
    # every user would need batch x prompt_len x vocab numbers (gigabytes for long prompts).
    out = model(**enc, use_cache=True, logits_to_keep=1)
    past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    mask = enc.attention_mask
    with Timer() as t:
        for _ in range(STEPS):
            mask = torch.cat([mask, mask.new_ones(B, 1)], 1)
            out = model(nxt, past_key_values=past, attention_mask=mask, use_cache=True)
            past, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    return t.ms / STEPS


prompt_len = len(tok(PROMPT).input_ids)
header(f"Decode step time vs batch size  (prompt = {prompt_len} tokens)")
print(f"{'batch':>6} {'step ms':>9} {'TPOT/user':>10} {'throughput tok/s':>18}")
results = []
for B in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    # WARM-UP (see lab 02): the GPU does one-time setup for each new shape,
    # so run once untimed and measure the second run.
    measure(B)
    step = measure(B)
    tput = B * 1000 / step
    results.append((B, step, tput))
    print(f"{B:6d} {step:9.1f} {step:10.1f} {tput:18.0f}")

b1 = results[0]
best = max(results, key=lambda r: r[2])
print(f"\nBatch {best[0]} gives {best[2] / b1[2]:.0f}x the throughput of batch 1, "
      f"with each user's TPOT {best[1] / b1[1]:.1f}x slower.")

header("The problem with STATIC batching: padding waste")
lengths = [5, 40, 12, 200, 8, 60, 3, 150]
mx = max(lengths)
useful = sum(lengths)
print(f"Requests want {lengths} output tokens.")
print(f"A static batch runs until the LONGEST finishes: {mx} steps x {len(lengths)} slots = {mx * len(lengths)} slot-steps")
print(f"Useful work: {useful} slot-steps -> {100 * useful / (mx * len(lengths)):.0f}% utilization")
print("Short requests also wait for the long one before they can return. Lab 04 fixes this.")

print("""
TAKEAWAYS
- Batching is THE lever for serving throughput: weights are loaded once per step for many users.
- Past some batch size the GPU becomes compute-bound (or runs out of KV memory) and gains flatten.
- Static batching wastes slots on finished sequences -> continuous batching.

TRY
1. Find the "knee" in your table where step time starts to grow quickly.
2. Change the prompt to be 10x longer. Does the knee move? (Hint: KV cache reads grow too.)
""")
