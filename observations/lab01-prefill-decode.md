# Lab 01 observations — prefill vs decode

Measured on an Apple Silicon Mac (MPS), fp16.
Run: `uv run python labs/lab01_prefill_vs_decode.py`

## Baseline — SmolLM2-135M (the default SMALL model)

| Prompt length | Prefill time | Per prompt token |
|---|---|---|
| 81 tokens | 11.0 ms | 0.136 ms |
| 321 tokens | 15.6 ms | 0.048 ms |
| 1,281 tokens | 41.8 ms | 0.033 ms |

- TTFT: 10.8 ms
- TPOT: 7.4 ms → 136 tokens/s for one user

**Reading the prompt is ~200x cheaper per token than writing the answer**
(0.033 ms vs 7.4 ms). A 16x longer prompt took only 4x longer to prefill, because prefill
processes all prompt tokens in parallel. Decode makes one token per pass, so long *answers*,
not long prompts, dominate the wait.

## Exercise — Switch to the LARGE model (SmolLM2-360M)

Changed `load()` to `load(LARGE)` and reran.

| | SMALL (135M) | LARGE (360M) | Change |
|---|---|---|---|
| Model size | 1x | 2.7x | |
| Prefill, 1,281-token prompt | 41.8 ms | 83.1 ms | **2.0x slower** |
| TTFT | 10.8 ms | 13.1 ms | 1.2x |
| TPOT | 7.4 ms | 9.0 ms | **1.2x slower** |
| Speed for one user | 136 tok/s | 111 tok/s | |
| E2E for 64 tokens | — | 589 ms | |

### Which phase slowed down more, and why?

**Prefill slowed down roughly in line with model size (2x).** Prefill is compute-bound: more
weights means proportionally more math per token.

**Decode barely slowed down (1.2x), which is surprising.** The theory says decode is
memory-bound (each step loads all the weights), so 2.7x more weights should mean ~2.7x
slower. It didn't, because these models are tiny:

- The 360M model's weights are ~720 MB. The Mac's memory can load that in about **2 ms**.
- But each decode step took **9 ms**.
- So most of each step is **fixed overhead**: Python, plus launching ~30 layers of small GPU
  jobs one after another. That overhead is about the same for any model size.

The theory shows up once the model is big enough for weight loading to dominate:

| Model | Time per output token |
|---|---|
| 135M | 7.4 ms |
| 360M | 9.0 ms |
| 1.7B | ~17 ms (from lab 07's baseline; approximate, includes prefill) |

For a real 70B model (~140 GB of weights in fp16), loading the weights is nearly all of the
step time. That's why production serving cares so much about memory bandwidth,
quantization (lab 06) and batching (lab 03). Real engines (vLLM, llama.cpp) also cut the
fixed overhead with CUDA graphs and fused kernels.

## Takeaways

1. Prefill is parallel and cheap per token; decode is sequential and expensive per token.
2. End-to-end latency ≈ TTFT + TPOT × output tokens, so output length dominates.
3. Bigger models slow prefill roughly in proportion to size (compute-bound).
4. "Decode is memory-bound" holds only once weight loading outweighs the fixed per-step
   overhead. On tiny models, overhead dominates.
