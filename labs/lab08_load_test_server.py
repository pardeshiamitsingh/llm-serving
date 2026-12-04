"""
LAB 08 — Load-testing a real inference server
=============================================
Everything so far was in-process. A real deployment is an HTTP server
(vLLM, TGI, SGLang, llama.cpp, Ollama) exposing an OpenAI-compatible API with
STREAMING responses. This lab is a small benchmark client in the style of
vLLM's benchmark_serving.py: it fires concurrent streaming requests and
measures the metrics every serving team watches:

    TTFT   time to first token          (responsiveness)
    TPOT   time per output token        (streaming smoothness)
    E2E    total request latency
    Throughput: output tokens/s across all users  (cost efficiency)

Setup (Ollama is already installed on this machine):
    ollama serve                          # in another terminal, if not running
    ollama pull llama3.2:1b
    # Let Ollama process requests in parallel (otherwise it queues them):
    OLLAMA_NUM_PARALLEL=8 ollama serve

Run:
    uv run python labs/lab08_load_test_server.py
    uv run python labs/lab08_load_test_server.py --model llama3.2:1b --concurrency 1 2 4 8 16
Works with any OpenAI-compatible server via --base-url (e.g. a vLLM server on a GPU box).
"""
import argparse
import asyncio
import json
import statistics
import time

import httpx

PROMPTS = [
    "Explain how a hash map works.",
    "Write a haiku about the ocean.",
    "What are the causes of inflation? Answer in 5 bullet points.",
    "Summarize the plot of Romeo and Juliet in 3 sentences.",
    "Write a Python function to reverse a linked list.",
    "Why is the sky blue?",
    "Give me 10 names for a coffee shop.",
    "Explain TCP vs UDP to a beginner.",
]


async def one_request(client, base_url, model, prompt, max_tokens):
    t0 = time.perf_counter()
    first, n_tokens = None, 0
    body = {"model": model, "stream": True, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]}
    async with client.stream("POST", f"{base_url}/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if delta:
                if first is None:
                    first = time.perf_counter()
                n_tokens += 1   # one SSE chunk ~ one token for most servers
    end = time.perf_counter()
    return {"ttft": first - t0, "e2e": end - t0, "tokens": n_tokens,
            "tpot": (end - first) / max(n_tokens - 1, 1)}


async def run_level(base_url, model, concurrency, n_requests, max_tokens):
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=300) as client:
        async def task(i):
            async with sem:
                return await one_request(client, base_url, model, PROMPTS[i % len(PROMPTS)], max_tokens)
        t0 = time.perf_counter()
        res = await asyncio.gather(*(task(i) for i in range(n_requests)))
        wall = time.perf_counter() - t0
    p = lambda xs, q: sorted(xs)[int(q * (len(xs) - 1))]
    ttft = [r["ttft"] * 1000 for r in res]
    tpot = [r["tpot"] * 1000 for r in res]
    toks = sum(r["tokens"] for r in res)
    print(f"{concurrency:5d} {statistics.median(ttft):9.0f} {p(ttft, .99):9.0f} "
          f"{statistics.median(tpot):9.1f} {toks / wall:12.0f} {n_requests / wall:9.2f}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="llama3.2:1b")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=128)
    a = ap.parse_args()
    # warm-up: loads the model into memory so it doesn't count as TTFT
    async with httpx.AsyncClient(timeout=300) as c:
        await one_request(c, a.base_url, a.model, "hi", 4)
    print(f"model={a.model}  requests/level={a.requests}  max_tokens={a.max_tokens}")
    print(f"{'conc':>5} {'TTFT p50':>9} {'TTFT p99':>9} {'TPOT p50':>9} {'out tok/s':>12} {'req/s':>9}")
    print(f"{'':>5} {'(ms)':>9} {'(ms)':>9} {'(ms)':>9}")
    for c in a.concurrency:
        await run_level(a.base_url, a.model, c, a.requests, a.max_tokens)
    print("""
READ THE TABLE
- As concurrency rises, total tok/s should rise (batching, lab 03) while per-user TPOT worsens.
- If tok/s stays flat and TTFT climbs linearly, the server is QUEUEING, not batching:
  check OLLAMA_NUM_PARALLEL.
- The "right" concurrency is the highest one that still meets your SLO (e.g. TTFT p99 < 1s,
  TPOT < 50ms). That number decides how many replicas you need for your traffic.

TRY
1. Run with OLLAMA_NUM_PARALLEL=1 and then 8. Compare.
2. Pull llama3.2:1b-instruct-q8_0 and compare against the default q4 (lab 06 in practice).
3. Raise --max-tokens to 512. Which metric moves?
""")


if __name__ == "__main__":
    asyncio.run(main())
