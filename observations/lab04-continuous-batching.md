# Lab 04 observations — continuous batching

A pure-Python simulator: 200 requests arriving at random, long-tailed answer lengths
(like real chat), a decode step costs 20 ms for the whole batch. Results are deterministic.
Run: `uv run python labs/lab04_continuous_batching.py`
Options: `MAX_BATCH=32`, `FIXED_OUT=100`

**Static batching:** gather a batch, run it until *all* its requests finish, then take the next.
**Continuous batching:** after *every* step, remove finished requests and admit waiting ones.

## Baseline — 8 slots, varied answer lengths

| Load | Scheduler | Output (tok/s) | Typical wait for first token (p50) | Worst 1% wait (p99) | Slots doing useful work |
|---|---|---|---|---|---|
| 1 req/s | static | 89 | 3.0 s | 24.6 s | 24% |
| | continuous | 90 | 0.02 s | 0.04 s | 28% |
| 3 req/s | static | 125 | 50 s | 70 s | 32% |
| | continuous | **249** | **0.03 s** | 3.0 s | 65% |
| 5 req/s | static | 125 | 61 s | 93 s | 32% |
| | continuous | **327** | 6.4 s | 8.3 s | 86% |

- **Light load (1 req/s):** same output, but static's unluckiest users wait **25 s**: they
  arrive just after a batch starts and wait for its *longest* answer. This is
  **head-of-line blocking**.
- **3 req/s:** static is already saturated at 125 tok/s with 50 s waits; continuous serves the
  same traffic with a 32 ms typical wait and **2x the output**.
- **5 req/s:** even continuous runs out of slots (6.4 s waits). The fix is more capacity.

## Exercise 1 — `MAX_BATCH=32` (4x more slots)

At 5 req/s:

| | 8 slots | 32 slots |
|---|---|---|
| Continuous: typical wait | 6.4 s | **0.024 s** |
| Continuous: output | 327 tok/s | 384 tok/s |
| Continuous: slots busy | 86% | 25% |
| Static: typical wait | 61 s | 26 s |

- With 32 slots, continuous batching keeps up easily. 384 tok/s is simply all the arriving
  traffic (5 req/s × ~77 tokens each), with 75% of slots spare.
- Static improves but is still poor (26 s typical wait).
- **The catch in real systems:** 4x the users at once needs **4x the KV cache memory**
  (lab 02), which is what PagedAttention solves (lab 05). Each step also gets slower as the
  batch grows (lab 03); this simulator assumes a fixed 20 ms, so the real gain is a bit smaller.

## Exercise 2 — `FIXED_OUT=100` (every answer exactly 100 tokens)

At 3 req/s:

| | Varied lengths | All 100 tokens |
|---|---|---|
| Static output | 125 tok/s | 310 tok/s |
| Continuous output | 249 tok/s | 318 tok/s |
| Static: slots doing useful work | 32% | 81% |
| Static vs continuous typical wait | 50 s vs 0.03 s | 1.4 s vs 0.4 s |

**Continuous batching barely wins when all answers are the same length.** A static batch then
finishes all at once, so no slot sits idle waiting for a long answer. The remaining advantage
is only that new arrivals can join at any step instead of waiting for the batch to end.

## Takeaways

1. Continuous batching's big win comes from **varied answer lengths**, and real chat traffic
   varies enormously ("hi" vs "write an essay").
2. It improves throughput **and** latency at the same time, which is rare.
3. Under overload every scheduler fails: waits grow without limit. Then you need more slots
   (which needs KV memory: lab 05) or more servers (autoscaling: lab 10).
4. Measure tails (p99), not just averages: static's light-load p50 looked fine at 3 s,
   but its p99 was 25 s.
