"""
LAB 04 — Continuous (in-flight) Batching: a scheduler simulator
==============================================================
Static batching: gather B requests, run until ALL finish, then take the next B.
Continuous batching (Orca, vLLM, TGI, TensorRT-LLM): after EVERY decode step,
evict finished sequences and admit waiting ones into the free slots.

This lab is a pure-Python discrete-event simulator, so you can play with the
scheduler without a GPU. The cost model comes from lab 03: a decode step costs
roughly the same whatever the batch size (memory-bound), and prefill costs a
little per prompt token.

Run:  uv run python labs/lab04_continuous_batching.py
"""
import os
import random
from dataclasses import dataclass, field

STEP_MS = 20.0           # one decode step for the whole batch
PREFILL_MS_PER_TOK = 0.05
MAX_BATCH = int(os.environ.get("MAX_BATCH", 8))      # TRY 1: MAX_BATCH=32
FIXED_OUT = int(os.environ.get("FIXED_OUT", 0))      # TRY 2: FIXED_OUT=100 (every answer the same length)


@dataclass
class Req:
    rid: int
    arrival: float
    prompt_len: int
    out_len: int
    generated: int = 0
    first_token_at: float | None = None
    done_at: float | None = None


def workload(n=200, rate_per_s=40, seed=0):
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate_per_s) * 1000
        # long-tailed output lengths, like real chat traffic
        out = min(int(rng.lognormvariate(4, 1)), 1000) + 1
        if FIXED_OUT:
            out = FIXED_OUT
        reqs.append(Req(i, t, rng.randint(20, 500), out))
    return reqs


def simulate(reqs, continuous: bool):
    waiting = sorted(reqs, key=lambda r: r.arrival)
    running: list[Req] = []
    now, i, busy_slot_steps, total_slot_steps = 0.0, 0, 0, 0
    while i < len(waiting) or running:
        # admit new requests
        can_admit = (len(running) < MAX_BATCH) if continuous else (not running)
        if can_admit:
            new = []
            while i < len(waiting) and waiting[i].arrival <= now and len(running) + len(new) < MAX_BATCH:
                new.append(waiting[i]); i += 1
            if new:
                now += sum(r.prompt_len for r in new) * PREFILL_MS_PER_TOK  # prefill
                for r in new:
                    r.generated = 1
                    r.first_token_at = now
                running += new
        if not running:
            now = max(now, waiting[i].arrival)  # idle until next arrival
            continue
        # one decode step for everyone in the batch
        now += STEP_MS
        total_slot_steps += MAX_BATCH
        busy_slot_steps += sum(1 for r in running if r.generated < r.out_len)
        for r in running:
            if r.generated < r.out_len:
                r.generated += 1
                if r.generated == r.out_len:
                    r.done_at = now
        if continuous:
            running = [r for r in running if r.done_at is None]
        elif all(r.done_at is not None for r in running):
            running = []  # static: the whole batch leaves together
    return now, busy_slot_steps / total_slot_steps


def pct(xs, p):
    xs = sorted(xs)
    return xs[int(p / 100 * (len(xs) - 1))]


def report(name, reqs, makespan, util):
    ttft = [r.first_token_at - r.arrival for r in reqs]
    e2e = [r.done_at - r.arrival for r in reqs]
    toks = sum(r.out_len for r in reqs)
    print(f"{name:12s} throughput={toks / makespan * 1000:7.0f} tok/s  "
          f"TTFT p50={pct(ttft, 50):7.0f}ms p99={pct(ttft, 99):7.0f}ms  "
          f"E2E p50={pct(e2e, 50):7.0f}ms  slot-util={util * 100:4.0f}%")


if __name__ == "__main__":
    for rate in [1, 3, 5]:
        print(f"\n--- arrival rate {rate} req/s, max batch {MAX_BATCH} ---")
        for cont in [False, True]:
            reqs = workload(rate_per_s=rate)
            mk, util = simulate(reqs, cont)
            report("continuous" if cont else "static", reqs, mk, util)

    print("""
TAKEAWAYS
- Continuous batching keeps slots full, so throughput rises AND tail latency drops.
- Under static batching a short request stuck behind a long one waits for it (head-of-line blocking).
- At high load both saturate; TTFT explodes as the queue grows. That is when you need more
  capacity, admission control, or a larger MAX_BATCH (which needs more KV memory: lab 05).

TRY
1. Set MAX_BATCH = 32. What happens to throughput and TTFT?
2. Make every out_len the same (e.g. 100). Does continuous batching still win by much? Why not?
3. Chunked prefill: in the real world a big prefill stalls every running decode for that time.
   Model it by splitting prefill into chunks of 256 tokens interleaved with decode steps.
""")
