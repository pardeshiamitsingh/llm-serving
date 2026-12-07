# Lab 05 observations — PagedAttention

A pure-Python simulator of KV cache memory: 16,384 tokens of KV memory, conversations up to
2,048 tokens, real lengths long-tailed (average 206). Results are deterministic.
Run: `uv run python labs/lab05_paged_attention.py`
Option: `BLOCK=<tokens per block>` (default 16)

## Baseline — 16-token blocks

| Approach | Users that fit | Memory actually used |
|---|---|---|
| Naive: reserve 2,048 tokens per user | 8 | 10% |
| Paged: 16-token blocks on demand | ~76 | 96% |

- The naive approach wastes 90% of memory on space reserved "just in case".
  Paging fits **~10x more users** in the same memory, and more users at once means more
  throughput (lab 03).
- **Allocation on demand:** a 40-token sequence got blocks `[1023, 1022, 1021]`; growing to
  50 tokens added block `1019`. The blocks need not sit next to each other in memory; the
  **block table** records where each one is.
- **Prefix sharing:** 50 users with the same 1,000-token system prompt fit in **413 blocks**.
  Separate copies would need 55,000 tokens of space, 3.4x what the GPU has. Shared blocks also
  skip re-reading the prompt (prefill), so every user after the first gets a faster first token.

## Exercise 1 — Block sizes 1, 16, 64 and 256

| Block size | Users that fit | Memory used | 50 users sharing a 1,000-token prompt |
|---|---|---|---|
| 1 | 79 | 100% | fit, but 6,000 blocks to track |
| **16** (vLLM's default) | 76 | 96% | fit, 413 blocks |
| 64 | 69 | 87% | fit, 166 blocks |
| 256 | 48 | 61% | **ran out after 31 users** |

**The trade-off:**

- **Tiny blocks:** almost no waste, but every token is a separate entry. The GPU looks up
  thousands of scattered pieces (slow), and the tables themselves cost memory.
- **Huge blocks:** few entries and efficient lookups, but heavy waste. Each user's last block
  is partly empty, and a 100-token answer still takes a whole 256-token block.
- **Prefix sharing breaks with big blocks** because only *full* blocks can be shared.
  1,000 tokens fill only 3 blocks of 256 (768 tokens). The other 232 tokens must be copied
  for every user, which with each user's own text comes to 2 whole blocks per user.
  Memory ran out after 31 users.
- **16 is the sweet spot:** nearly as efficient as 1 token per block, with 16x fewer blocks
  to manage.

## How this connects to lab 04

Lab 04 showed that more slots (32 instead of 8) removes queueing, but each slot needs KV memory.
Paging fits ~10x more users into the same memory, which is what makes large batches affordable
in practice. This is the main reason vLLM delivered such a big throughput jump when it appeared.

## Takeaways

1. Reserving memory for the maximum length wastes most of it; allocating small blocks on
   demand cuts waste to under one block per user.
2. A block table (like an operating system's page table) lets blocks live anywhere in memory.
3. Reference-counted blocks enable prefix caching: one copy of a shared system prompt for
   every user.
4. Block size is a trade-off between waste (big blocks) and bookkeeping/lookup cost
   (small blocks); ~16 tokens is the common choice.
