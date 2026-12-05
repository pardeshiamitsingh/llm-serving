# Lab 02 observations — the KV cache

Measured on an Apple Silicon Mac (MPS), model SmolLM2-135M-Instruct, fp16.
Run: `N=<tokens> uv run python labs/lab02_kv_cache.py`

## Exercise 1 — How does the no-cache time grow compared with the cached one?

| N (tokens) | Without cache | With cache | Speed-up |
|---|---|---|---|
| 128 | 1,230 ms | 770 ms | 1.6x |
| 256 | 2,780 ms | 1,561 ms | 1.8x |
| 512 | 7,030 ms | 3,241 ms | 2.2x |
| 1024 | 20,802 ms | 6,856 ms | 3.0x |

- **With the cache, time grows linearly**: it doubles every time N doubles. Each step does the
  same small job (process one new token, look up the saved past).
- **Without the cache, time grows faster than linearly**: ×2.3, ×2.5, ×3.0 per doubling, heading
  towards ×4. Every step re-reads the whole text so far, so total work is quadratic.
- It's not ×4 yet because the GPU re-reads a few hundred tokens in parallel almost for free.
  Measured cost of ONE step at different lengths:

  | Sequence length | No-cache step | Cached step |
  |---|---|---|
  | 128 | 10.4 ms | ~7 ms |
  | 512 | 18.8 ms | ~7 ms |
  | 1,024 | 31.9 ms | ~7.7 ms |
  | 2,048 | 63.8 ms | — |
  | 4,096 | 131.5 ms | — |

  The cached step stays flat; the no-cache step grows linearly with length once past ~512
  tokens, which makes the total quadratic.

### Pitfall found: warm-up matters

The first version of this lab measured 1.0x speed-up at N=512, as if the cache did nothing.
Cause: on the Mac GPU (MPS), the first time each new tensor shape appears there is one-time
setup work. The cached loop creates a new shape every step, so the cold first run was ~2x
slower than a warm run (6,140 ms vs 3,210 ms for the same work). The same mistake had
produced an inflated "4.4x" in the first version.

Fix: run both methods once untimed (warm-up), then measure. **Always warm up before
benchmarking.**

## Exercise 2 — How many 4k-context users fit in 24 GB for Llama-3-8B?

Llama-3-8B: 32 layers, 8 KV heads (GQA), head size 128, fp16 (2 bytes).

```
KV per token = 2 (K,V) × 32 layers × 8 KV heads × 128 × 2 bytes = 131,072 B = 128 KB
KV per user  = 128 KB × 4,096 tokens = 512 MB = 0.5 GB
Users        = 24 GB ÷ 0.5 GB = 48 users
```

**Answer: about 48 users**, if every user fills the full 4k context.

| Situation | Users in 24 GB | Why |
|---|---|---|
| Baseline | 48 | |
| No GQA (32 KV heads) | 12 | 4x bigger cache per token; this is why GQA exists |
| 8-bit KV cache | 96 | half the bytes per number |
| Paged memory, ~1k tokens average use | ~190 | users only take the memory they use (lab 05) |

"24 GB free" means free **after** the weights. The weights alone take 16 GB in fp16, so a 24 GB
GPU (e.g. RTX 4090) would have only ~6 GB left for KV cache: about 12 users at 4k context.

## Takeaways

1. The KV cache turns quadratic generation into linear; the benefit grows with length.
2. The cost is memory: KV cache, not the weights, limits how many users fit on a GPU.
3. GQA, KV quantization and paging are all ways of fitting more users into the same memory.
4. Benchmark carefully: warm up first, or one-time setup costs distort the result.
