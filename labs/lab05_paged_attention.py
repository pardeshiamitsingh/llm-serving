"""
LAB 05 — PagedAttention: managing KV memory like an OS manages RAM
=================================================================
Naive servers reserve a CONTIGUOUS KV buffer of max_seq_len for each request,
because they don't know how long the output will be. Most of that memory is
never used (internal fragmentation), so fewer requests fit in a batch.

vLLM's PagedAttention splits the KV cache into fixed-size BLOCKS (e.g. 16
tokens). Each request has a "block table" mapping logical blocks to physical
blocks, like a page table. Blocks are allocated only when needed, so waste is
at most one partially-filled block per request.

Bonus: blocks can be SHARED (reference counted) between requests that have the
same prefix, e.g. a long system prompt, or parallel samples from one prompt.
This is "prefix caching", with copy-on-write when a shared block diverges.

Run:  uv run python labs/lab05_paged_attention.py
"""
import os
import random

TOTAL_KV_TOKENS = 16_384   # how many tokens' worth of KV memory the GPU has
MAX_SEQ_LEN = 2048
BLOCK = int(os.environ.get("BLOCK", 16))   # TRY 1: BLOCK=1, 64, 256


class BlockAllocator:
    def __init__(self, n_blocks):
        self.free = list(range(n_blocks))
        self.refcount = {}

    def alloc(self):
        if not self.free:
            return None
        b = self.free.pop()
        self.refcount[b] = 1
        return b

    def share(self, b):
        self.refcount[b] += 1
        return b

    def release(self, b):
        self.refcount[b] -= 1
        if self.refcount[b] == 0:
            del self.refcount[b]
            self.free.append(b)


class Sequence:
    def __init__(self, alloc: BlockAllocator, n_tokens=0, shared_prefix_blocks=()):
        self.alloc = alloc
        self.block_table = [alloc.share(b) for b in shared_prefix_blocks]
        self.n_tokens = len(self.block_table) * BLOCK
        for _ in range(n_tokens):
            if not self.append_token():
                raise MemoryError

    def append_token(self) -> bool:
        if self.n_tokens % BLOCK == 0:        # current block full -> need a new one
            b = self.alloc.alloc()
            if b is None:
                return False                  # out of memory -> scheduler must preempt
            self.block_table.append(b)
        self.n_tokens += 1
        return True

    def free(self):
        for b in self.block_table:
            self.alloc.release(b)


def sample_lengths(n, seed=0):
    rng = random.Random(seed)
    return [min(int(rng.lognormvariate(5, 0.8)), MAX_SEQ_LEN) for _ in range(n)]


print("=" * 70)
print("1) How many concurrent requests fit?")
print("=" * 70)
lengths = sample_lengths(1000)
avg = sum(lengths) / len(lengths)
naive_fit = TOTAL_KV_TOKENS // MAX_SEQ_LEN
paged_tokens_per_req = sum(-(-L // BLOCK) * BLOCK for L in lengths) / len(lengths)
paged_fit = int(TOTAL_KV_TOKENS / paged_tokens_per_req)
print(f"Average actual sequence length: {avg:.0f} tokens (max allowed {MAX_SEQ_LEN})")
print(f"Naive (reserve max_seq_len):  {naive_fit} concurrent requests, "
      f"{100 * avg / MAX_SEQ_LEN:.0f}% of reserved memory actually used")
print(f"Paged (block={BLOCK}):          ~{paged_fit} concurrent requests, "
      f"{100 * avg / paged_tokens_per_req:.0f}% used")
print(f"-> {paged_fit / naive_fit:.0f}x larger batch from the same memory. Bigger batch = more throughput (lab 03).")

print("\n" + "=" * 70)
print("2) Block tables in action")
print("=" * 70)
alloc = BlockAllocator(TOTAL_KV_TOKENS // BLOCK)
a = Sequence(alloc, 40)
b = Sequence(alloc, 10)
print(f"seq A: 40 tokens -> blocks {a.block_table}  (physical blocks need not be contiguous)")
print(f"seq B: 10 tokens -> blocks {b.block_table}")
for _ in range(10):
    a.append_token()
print(f"seq A grows to 50 tokens -> blocks {a.block_table}  (allocated on demand)")
a.free(); b.free()
print(f"free blocks after both finish: {len(alloc.free)} / {TOTAL_KV_TOKENS // BLOCK}")

print("\n" + "=" * 70)
print("3) Prefix sharing: 50 requests with the same 1000-token system prompt")
print("=" * 70)
alloc = BlockAllocator(TOTAL_KV_TOKENS // BLOCK)
system = Sequence(alloc, 1000)              # computed once
prefix_blocks = system.block_table[: 1000 // BLOCK]  # only FULL blocks can be shared
users = []
try:
    for i in range(50):
        users.append(Sequence(alloc, 0, prefix_blocks))
        for _ in range(1000 % BLOCK + 100):     # tail of prompt + 100 generated tokens
            if not users[-1].append_token():
                raise MemoryError
    print(f"All 50 fit. Blocks in use: {TOTAL_KV_TOKENS // BLOCK - len(alloc.free)}")
except MemoryError:
    print(f"Ran out after {len(users)} users")
no_share = 50 * (1000 + 100)
print(f"Without sharing they would need {no_share} KV tokens; the GPU has {TOTAL_KV_TOKENS}.")
print("Shared prefix blocks also skip PREFILL compute, so TTFT drops for every user after the first.")

print("""
TAKEAWAYS
- Reserving max_seq_len per request wastes most KV memory. Paging cuts waste to < 1 block/request.
- Block tables add indirection; the attention kernel gathers K/V from scattered blocks.
- Reference-counted blocks enable prefix caching and cheap parallel sampling / beam search.
- When blocks run out, the scheduler PREEMPTS a sequence: swaps its blocks to CPU, or drops
  them and recomputes later.

TRY
1. Change BLOCK to 1, 64, 256. What is the trade-off? (fragmentation vs table size / kernel efficiency)
2. Implement preemption: when append_token fails, free the newest sequence and requeue it.
""")
