# Lab 03 observations — batching

Measured on an Apple Silicon Mac (MPS), model SmolLM2-135M-Instruct, fp16.
Each point is the average of 32 decode steps, timed after an untimed warm-up run.
Run: `REPEAT=<n> uv run python labs/lab03_batching.py` (the prompt is repeated n times)

## Baseline — short prompt (9 tokens)

| Batch (users) | Step time | Total tokens/s |
|---|---|---|
| 1 | 7.4 ms | 135 |
| 2 | 8.1 ms | 248 |
| 4 | 7.9 ms | 506 |
| 8 | 8.3 ms | 963 |
| 16 | 8.6 ms | 1,857 |
| 32 | 9.9 ms | 3,236 |
| 64 | 10.9 ms | 5,859 |
| 128 | 13.8 ms | 9,268 |
| 256 | 19.0 ms | 13,469 |

Batch 256 gave **100x the throughput** of batch 1, while each user got only **2.6x slower**
(7.4 → 19.0 ms per token). A second run gave 92x and 2.8x: the numbers are stable to ±0.5 ms.

**Why:** each decode step loads all the weights (~257 MB) once, whatever the batch size.
Serving more users in that same step adds only a little extra calculation.

## Exercise 1 — Find the knee

The **knee** is where step time stops being flat and starts growing quickly.

- **Batch 1–16: flat** (7.4 → 8.6 ms). Extra users are almost free.
- **Batch 32–128: gently rising** (9.9 → 13.8 ms). Throughput still nearly doubles per doubling.
- **Batch 128 → 256: the bend.** Step time jumps 38% (13.8 → 19.0 ms), and doubling the batch
  gives only 1.45x more throughput instead of 2x.

So for short prompts on this Mac, the knee is around **batch 128**. Past it, adding users
mostly makes everyone slower.

## Exercise 2 — Make the prompt longer. Does the knee move?

| Batch | 9-token prompt | 81-token prompt | 801-token prompt |
|---|---|---|---|
| 1 | 7.4 ms · 135 tok/s | 6.9 ms · 146 tok/s | 7.9 ms · 127 tok/s |
| 16 | 8.6 ms · 1,857 tok/s | 8.8 ms · 1,825 tok/s | 12.1 ms · 1,323 tok/s |
| 64 | 10.9 ms · 5,859 tok/s | 12.0 ms · 5,329 tok/s | 26.2 ms · 2,444 tok/s |
| 128 | 13.8 ms · 9,268 tok/s | 15.7 ms · 8,147 tok/s | 43.4 ms · 2,951 tok/s |
| 256 | 19.0 ms · 13,469 tok/s | 23.8 ms · 10,748 tok/s | 79.2 ms · 3,232 tok/s |
| **Best vs batch 1** | **100x** | **74x** | **26x** |

**Yes, the knee moves much earlier with long prompts.** With an 801-token prompt, step time
already grows at batch 8–16, and above batch 32 it roughly *doubles* every time the batch
doubles, so throughput flattens out (1,930 → 2,444 → 2,951 → 3,232 tok/s). Peak throughput
is **4x lower** than with short prompts, and each user is **10x slower** at batch 256.

**Why:** every decode step must read not just the weights, but **every user's whole KV cache**
(lab 02). This model's cache is 22.5 KB per token:

| Prompt | KV cache read per step at batch 256 | vs weights (257 MB) |
|---|---|---|
| 9 tokens (+32 generated) | 256 × 41 tokens × 22.5 KB ≈ **230 MB** | about the same |
| 801 tokens (+32 generated) | 256 × 833 tokens × 22.5 KB ≈ **4.7 GB** | **18x more** |

With short prompts the weights dominate memory traffic, and they're shared by the whole
batch, so batching is nearly free. With long prompts the KV cache dominates, and it's
**not** shared: each user brings their own. Doubling the users doubles the data to read,
so batching stops helping.

## Takeaways

1. Batching is the main lever for throughput: up to 100x here, for 2.6x slower per-user speed.
2. Throughput vs latency is a trade-off: operators pick the largest batch that still meets
   their per-user speed promise (TPOT target).
3. **The best batch size depends on context length.** Long conversations make decode
   bound by KV-cache reads, which moves the knee earlier and cuts peak throughput.
4. That's why long-context serving is expensive, and why techniques that shrink the KV
   cache (GQA, 8-bit KV cache) or avoid storing it twice (prefix caching, lab 05) matter so much.
