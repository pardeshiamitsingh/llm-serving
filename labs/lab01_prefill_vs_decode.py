"""
LAB 01 — Prefill vs Decode, TTFT and TPOT
=========================================
Generating text runs in two phases:

  PREFILL  The whole prompt goes through the model in ONE forward pass. Every
           prompt token is processed in parallel, so this phase is
           COMPUTE-BOUND (lots of matrix math per weight loaded).
           Its latency is what the user feels as TTFT (Time To First Token).

  DECODE   Then ONE token is produced per forward pass, each depending on the
           previous one. Each step reloads every weight from memory to do a
           tiny amount of math, so decode is MEMORY-BANDWIDTH-BOUND.
           Its per-step latency is TPOT (Time Per Output Token), also called
           ITL (inter-token latency).

Watch for: prefill time grows slowly with prompt length (parallel work),
while decode is a roughly fixed cost PER TOKEN that you pay sequentially.

Run:  uv run python labs/lab01_prefill_vs_decode.py
"""
import torch
from common import load, Timer, header, DEV

tok, model = load()
print(f"device={DEV}")

header("Prefill: one forward pass over N prompt tokens")
base = "The quick brown fox jumps over the lazy dog. "
for n_repeat in [1, 8, 32, 128]:
    ids = tok(base * n_repeat, return_tensors="pt").input_ids.to(DEV)
    with torch.no_grad():
        model(ids)  # warm-up (first call compiles kernels)
        with Timer() as t:
            model(ids)
    n = ids.shape[1]
    print(f"prompt={n:5d} tokens  prefill={t.ms:7.1f} ms  "
          f"-> {t.ms / n:.3f} ms per prompt token")

header("Decode: one token per forward pass, using the KV cache")
msgs = [{"role": "user", "content": "Explain what a GPU does in one paragraph."}]
prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                 return_dict=True)["input_ids"].to(DEV)
with torch.no_grad():
    with Timer() as t_prefill:
        out = model(prompt, use_cache=True)
    past = out.past_key_values
    next_id = out.logits[:, -1:].argmax(-1)
    step_ms = []
    generated = [next_id.item()]
    for _ in range(64):
        with Timer() as t:
            out = model(next_id, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_id = out.logits[:, -1:].argmax(-1)
        generated.append(next_id.item())
        step_ms.append(t.ms)

tpot = sum(step_ms[2:]) / len(step_ms[2:])
print(f"TTFT  (prefill + first token): {t_prefill.ms:.1f} ms")
print(f"TPOT  (avg per decode step)  : {tpot:.1f} ms  -> {1000 / tpot:.0f} tokens/s for ONE user")
print(f"E2E latency for 64 tokens    : {t_prefill.ms + sum(step_ms):.0f} ms")
print("\nOutput:", tok.decode(generated, skip_special_tokens=True))

print("""
TAKEAWAYS
- Prefill of 1000+ tokens costs about as much as a FEW decode steps: parallel work is cheap.
- Decode is sequential, so long OUTPUTS dominate end-to-end latency.
- E2E latency ~= TTFT + TPOT * (output_tokens - 1). Serving SLOs are usually set on TTFT and TPOT.

TRY
1. Compare the "ms per prompt token" in prefill with TPOT. Why is it so much smaller?
2. Change load() to use LARGE (360M). Which phase slows down more, and why?
""")
