"""
LAB 07 — Speculative Decoding
=============================
Decode is memory-bound: verifying K tokens in ONE forward pass of a big model
costs about the same as generating 1 (lab 01: prefill is cheap per token).

So: let a small, fast DRAFT model guess K tokens, then run the big TARGET model
once over all K to check them. Accept the longest prefix where the target
agrees, plus one "free" token from the target. If the draft is often right,
you get several tokens per expensive forward pass.

With greedy decoding the output is IDENTICAL to running the target alone;
this is a pure latency optimization. (With sampling, a rejection-sampling rule
keeps the output distribution exact.)

Draft  = SmolLM2-135M,  Target = SmolLM2-1.7B (same tokenizer, which is required).
Override with TARGET=HuggingFaceTB/SmolLM2-360M-Instruct to see when it does NOT pay off.

Run:  uv run python labs/lab07_speculative_decoding.py
"""
import torch
from transformers import DynamicCache
from common import load, Timer, header, SMALL, LARGE, DEV

tok, draft = load(SMALL)
import os
TARGET = os.environ.get("TARGET", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
_, target = load(TARGET)

PROMPT = "Write a Python function that returns the nth Fibonacci number."
N_NEW = 96


def crop(cache, n):
    """Roll the KV cache back to its first n tokens (discard rejected guesses)."""
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)


@torch.no_grad()
def greedy(model, ids, n):
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, use_cache=True)
    toks = []
    nxt = out.logits[:, -1:].argmax(-1)
    for _ in range(n):
        toks.append(nxt.item())
        out = model(nxt, past_key_values=cache, use_cache=True)
        nxt = out.logits[:, -1:].argmax(-1)
    return toks


@torch.no_grad()
def speculative(ids, n, K):
    d_cache, t_cache = DynamicCache(), DynamicCache()
    # prefill both models on the prompt minus the last token
    draft(ids[:, :-1], past_key_values=d_cache, use_cache=True)
    target(ids[:, :-1], past_key_values=t_cache, use_cache=True)
    seq = ids[0].tolist()
    target_calls, accepted_total = 0, 0
    while len(seq) - ids.shape[1] < n:
        L = len(seq)
        # 1) draft proposes K tokens, one at a time (cheap)
        d_in = torch.tensor([[seq[-1]]], device=DEV)
        guesses = []
        for _ in range(K):
            out = draft(d_in, past_key_values=d_cache, use_cache=True)
            g = out.logits[:, -1].argmax(-1).item()
            guesses.append(g)
            d_in = torch.tensor([[g]], device=DEV)
        # 2) target checks all K in ONE forward pass
        t_in = torch.tensor([[seq[-1]] + guesses], device=DEV)
        logits = target(t_in, past_key_values=t_cache, use_cache=True).logits[0]
        target_calls += 1
        preds = logits.argmax(-1).tolist()   # target's choice after each position
        # 3) accept the longest agreeing prefix, then take the target's own next token
        k = 0
        while k < K and guesses[k] == preds[k]:
            k += 1
        accepted_total += k
        new = guesses[:k] + [preds[k]]
        seq += new
        # 4) roll both caches back to the accepted length
        crop(t_cache, len(seq) - 1)
        crop(d_cache, min(d_cache.get_seq_length(), len(seq) - 1))
        if d_cache.get_seq_length() < len(seq) - 1:      # draft never saw the bonus token
            draft(torch.tensor([seq[d_cache.get_seq_length():-1]], device=DEV),
                  past_key_values=d_cache, use_cache=True)
    out = seq[ids.shape[1]:][:n]
    return out, target_calls, accepted_total


msgs = [{"role": "user", "content": PROMPT}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to(DEV)
greedy(target, ids, 4); greedy(draft, ids, 4)  # warm-up

header("Baselines")
with Timer() as t_target:
    ref = greedy(target, ids, N_NEW)
with Timer() as t_draft:
    greedy(draft, ids, N_NEW)
print(f"target alone: {t_target.ms:6.0f} ms  ({N_NEW} target forward passes)")
print(f"draft alone : {t_draft.ms:6.0f} ms")

header("Speculative decoding")
print(f"{'K':>3} {'time ms':>8} {'speedup':>8} {'target calls':>13} {'tokens/call':>12} {'accept rate':>12} {'same output?':>13}")
for K in [1, 2, 4, 6, 8]:
    with Timer() as t:
        out, calls, acc = speculative(ids, N_NEW, K)
    print(f"{K:3d} {t.ms:8.0f} {t_target.ms / t.ms:7.2f}x {calls:13d} {N_NEW / calls:12.2f} "
          f"{acc / (calls * K) * 100:11.0f}% {str(out == ref):>13}")

print("\nOutput:\n" + tok.decode(ref))
print("""
TAKEAWAYS
- Speedup depends on (a) the acceptance rate and (b) how much cheaper the draft is than the target.
- Here the draft is ~13x smaller than the target and you should see ~1.3x. With TARGET=...360M
  (only ~3x bigger than the draft) speculation is SLOWER: the draft isn't cheap enough.
  In production a 1B draft for a 70B target, or EAGLE/Medusa heads, gets 2-3x.
- Bigger K = more tokens per target call when guesses are right, more wasted draft work when wrong.
- It helps most at LOW batch sizes. At high batch, the GPU is already busy, so speculation adds cost.

TRY
1. Change PROMPT to something open-ended ("Write a poem about rain"). Does the acceptance rate drop?
   Code and boilerplate are predictable; creative text is not.
2. Prompt-lookup decoding: instead of a draft model, propose the K tokens that followed the last
   matching n-gram in the prompt. Great for summarization and code editing. Implement it.
""")
