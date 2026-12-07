# LLM Serving Lab — a beginner's hands-on course

You will learn **how ChatGPT-style services actually run a model for many users at once**,
by running small experiments on your own Mac and then deploying a real model server on
Kubernetes, the way production systems do.

No prior knowledge of serving is assumed. Each lab is one idea. Run it, look at the
numbers, then read the TAKEAWAYS the script prints.

> The numbers below are what these labs printed on this Mac (Apple Silicon). Yours will be close.

---

## The big picture (read this first, 3 minutes)

"Serving" a model = running it behind an API so many people can send it prompts.

Picture a **restaurant kitchen**:

| Kitchen | LLM server |
|---|---|
| A customer's order | A user's prompt (a *request*) |
| The chef | The GPU (or here, your Mac's chip) |
| The recipe book the chef must re-read for every dish | The model **weights** (billions of numbers) |
| Cooking several orders in one pan | **Batching** |
| Notes about what's already done for each order | The **KV cache** |
| Opening more kitchens when the queue gets long | **Autoscaling** on Kubernetes |

The whole field of LLM serving tries to answer one question:
**how do we serve as many users as possible, as fast as possible, on expensive hardware?**

### Words you'll see everywhere

| Term | Plain meaning |
|---|---|
| **Token** | A chunk of text, about ¾ of a word. Models read and write tokens. |
| **Prefill** | Reading your whole prompt. Done in one big parallel step. |
| **Decode** | Writing the answer, **one token at a time**. This is the slow part. |
| **TTFT** | *Time To First Token*: how long until the answer starts appearing. |
| **TPOT** | *Time Per Output Token*: how fast the words then stream out. |
| **Throughput** | Total tokens/second across **all** users. Decides your cost. |
| **Latency** | How long **one** user waits. Decides their experience. |
| **KV cache** | Memory where the model saves its work on previous tokens, so it doesn't redo it. |
| **Batch** | A group of requests processed together in one step. |
| **Quantization** | Storing weights with fewer bits (e.g. 4 instead of 16) to save memory and time. |
| **Memory-bound** | Speed is limited by moving data out of memory, not by math. Decode is memory-bound. |

---

## Setup (once)

```bash
cd ~/Desktop/llm-serving
uv sync          # installs PyTorch + Hugging Face transformers into .venv (already done)
```

The first run of each lab downloads small models (135M–1.7B parameters) from Hugging Face.

---

## Part 1 — Core concepts on your laptop (labs 01–08)

Run each with `uv run python labs/<file>`. Go in order: each builds on the last.

### Lab 01 — Prefill vs decode → `lab01_prefill_vs_decode.py`
**Idea:** reading the prompt is fast (parallel); writing the answer is slow (one token at a time).
**You should see:** a 1281-token prompt prefilled in ~42 ms (0.03 ms/token), but each generated
token takes ~7 ms. So generating is **200x more expensive per token** than reading.
**Why it matters:** long *answers* make users wait, not long *prompts*. That's why TTFT and TPOT
are measured separately.
**My results:** [observations/lab01-prefill-decode.md](observations/lab01-prefill-decode.md): baseline,
and what changes with a 2.7x bigger model.

### Lab 02 — The KV cache → `lab02_kv_cache.py`
**Idea:** without saving past work, the model redoes everything for every new token.
**You should see:** the cache is 1.6x faster at 128 tokens and **3.0x faster at 1024**: the gap
grows with length (try `N=1024 uv run python labs/lab02_kv_cache.py`). Then the memory cost: Llama-3-8B needs **128 KB per token**, so
64 users with 8k-token chats need **64 GB**, four times the model itself.
**Why it matters:** the KV cache, not the model, decides how many users fit on one GPU.
**My results:** [observations/lab02-kv-cache.md](observations/lab02-kv-cache.md): growth with N,
the warm-up pitfall, and how many 4k users fit in 24 GB.

### Lab 03 — Batching → `lab03_batching.py`
**Idea:** the chip has to read every weight from memory for each step anyway, so it can serve
many users in that same pass almost for free.
**You should see:** batch 256 produces **~90x more tokens/s** than batch 1 (137 → 13,000 tok/s), while each user's
speed only drops ~3x.
**Why it matters:** batching is the main reason serving is affordable. It's the main
trade-off too: more total throughput, slower per-user speed.
**My results:** [observations/lab03-batching.md](observations/lab03-batching.md): where the knee is,
and why long prompts cut peak throughput 4x (`REPEAT=100 uv run python labs/lab03_batching.py`).

### Lab 04 — Continuous batching → `lab04_continuous_batching.py`
**Idea:** "static" batching waits for the slowest request in the batch before starting new ones.
"Continuous" batching swaps finished requests out and new ones in **after every step**.
This lab is a simulator (pure Python, instant).
**You should see:** at 3 requests/s, static gives 125 tok/s and **50 seconds** median wait;
continuous gives 249 tok/s and **32 ms** median wait. Same hardware.
**Why it matters:** every modern server (vLLM, TGI, SGLang, llama.cpp) does this.
**My results:** [observations/lab04-continuous-batching.md](observations/lab04-continuous-batching.md):
more slots (`MAX_BATCH=32`) and same-length answers (`FIXED_OUT=100`).

### Lab 05 — PagedAttention → `lab05_paged_attention.py`
**Idea:** instead of reserving KV memory for the *maximum* possible answer length, hand it out
in small pages (blocks) as needed, the way an operating system manages RAM.
**You should see:** 8 users fit the naive way vs **~76 with paging**. Plus, 50 users sharing one
1000-token system prompt fit in a third of the memory (prefix caching).
**Why it matters:** this is the core idea that made vLLM famous.
**My results:** [observations/lab05-paged-attention.md](observations/lab05-paged-attention.md):
the block-size trade-off (`BLOCK=1`, `64`, `256`).

### Lab 06 — Quantization → `lab06_quantization.py`
**Idea:** store each weight in 8 or 4 bits instead of 16. Fewer bytes to read = faster decode.
**You should see:** int8 is nearly lossless (perplexity 20.6 → 21.0, still answers "Paris").
Naive int4 destroys the model (perplexity 4.6 million), but int4 with small groups works
(27.6). *How* you quantize matters.
**Why it matters:** quantization is how big models fit on smaller, cheaper GPUs.

### Lab 07 — Speculative decoding → `lab07_speculative_decoding.py`
**Idea:** a small, fast model guesses the next few tokens; the big model checks all of them
in one pass. Correct guesses = several tokens for the price of one.
**You should see:** ~**1.3x faster** with output **identical** to the big model alone (85% of
guesses accepted). Then try `TARGET=HuggingFaceTB/SmolLM2-360M-Instruct uv run python labs/lab07_speculative_decoding.py`:
it gets *slower*, because the guesser is no longer much cheaper than the checker.
**Why it matters:** a free speed-up for chat, when the draft model is chosen well.

### Lab 08 — Load-testing a real server → `lab08_load_test_server.py`
**Idea:** real servers speak HTTP and stream tokens. You measure them by firing many concurrent
requests, like a benchmarking tool.
```bash
ollama pull llama3.2:1b
OLLAMA_NUM_PARALLEL=8 ollama serve          # in a second terminal (quit the Ollama app first)
uv run python labs/lab08_load_test_server.py
```
**You should see:** total tok/s rising with concurrency while each user's TPOT slows down.
That's lab 03, now on a real server.

---

## Part 2 — Production serving on Kubernetes (labs 09–11)

### Kubernetes in 60 seconds
Kubernetes (k8s) runs your containers on a group of machines and keeps them healthy.
You describe *what you want* in YAML files; k8s makes it so.

| Thing | What it is |
|---|---|
| **Node** | A machine in the cluster. Here, each is a Docker container made by `kind`. |
| **Pod** | One running copy of your model server. |
| **Deployment** | "Keep N pods running, and replace them safely when I change something." |
| **Service** | One stable address that load-balances across all the pods. |
| **Probe** | A health check k8s runs against your pod. |
| **HPA / KEDA** | Autoscalers: add or remove pods based on a metric. |

Production LLM serving uses NVIDIA GPUs with **vLLM**. Your Mac has no NVIDIA GPU, so locally
we run **llama.cpp** (same ideas: continuous batching, KV cache, metrics) on CPU. The real GPU
version is in `k8s/production-gpu/` for you to compare.

### Lab 09 — Deploy a model server → `k8s/local/`
```bash
kind create cluster --config k8s/local/00-kind-cluster.yaml   # 3-node cluster (~1 min)
kubectl apply -f k8s/local/01-model-server.yaml
kubectl -n llm get pods -w        # watch: Init (downloading model) -> Running -> READY 1/1
```
Then talk to it:
```bash
curl localhost:30080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qwen2.5-0.5b","messages":[{"role":"user","content":"Hello!"}]}'
```
**Read `01-model-server.yaml` top to bottom.** Every block is commented with the production
problem it solves:
- *init container* downloads the model (why weights aren't baked into the image)
- *startup / readiness / liveness probes* (why LLM servers need all three)
- *resources* (why memory limit = request)
- *preStop + terminationGracePeriod* (don't cut off users mid-answer during a deploy)
- *PodDisruptionBudget, topology spread* (survive node failures and upgrades)
- `--parallel` and `--ctx-size`: the batch size and KV cache from Part 1, as server flags

### Lab 10 — Autoscaling on queue depth → `k8s/autoscaling/`
```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo add kedacore https://kedacore.github.io/charts
helm install prometheus prometheus-community/prometheus -n monitoring --create-namespace \
  -f k8s/autoscaling/prometheus-values.yaml
helm install keda kedacore/keda -n keda --create-namespace
kubectl apply -f k8s/autoscaling/scaledobject.yaml
```
Now generate load (terminal 1) and watch it scale (terminal 2):
```bash
uv run python labs/lab08_load_test_server.py --base-url http://localhost:30080/v1 \
  --model qwen2.5-0.5b --concurrency 12 --requests 48 --max-tokens 64
kubectl -n llm get hpa,pods -w
```
**You should see (this is what happened in testing):**
```
t=15s  metric=12/3  replicas=3   pods: Running, Init, Init     <- 12 requests in flight, target 3/pod -> scale out
t=45s  metric=4/3   replicas=3   pods: Running, Running, Init  <- new pods still downloading the model...
t=90s  metric=3.6/3 replicas=3   pods: Running, Running, Running
```
**Two lessons:**
1. We scale on **requests waiting/in-flight**, not CPU or GPU %. A busy GPU always looks
   "100% used", whether 2 users are waiting or 200.
2. New pods took **45–90 s** to help, while the queue was already long. This **cold start** is
   the hardest problem in LLM autoscaling. Real GPU pods take *minutes* (8–140 GB of weights).
   Fixes: keep spare warm replicas, share a model cache volume, scale up early, scale down slowly.

### Lab 11 — The real thing on GPUs → `k8s/production-gpu/vllm-deployment.yaml`
**Reference only** (needs a cloud GPU cluster). Open it side by side with `01-model-server.yaml`.
Spot what's different: `nvidia.com/gpu` resources, GPU node tolerations, a shared model-cache
volume, `/dev/shm`, and vLLM flags that map straight to Part 1:
`--gpu-memory-utilization` (lab 05), `--max-num-seqs` (labs 03–04), `--enable-prefix-caching`
(lab 05), `--quantization` (lab 06), `--speculative-config` (lab 07).

---

## Cleanup

```bash
kind delete cluster --name llm-serving      # removes only this lab's cluster
```
Note: Docker has ~7.7 GB of RAM and your separate `k8s-incident-agent` cluster uses ~5.5 GB.
If pods get stuck or OOM-killed, stop that cluster's containers while doing these labs, or raise
Docker Desktop's memory limit (Settings → Resources).

## Where to go next
- Each script ends with **TRY** exercises. Do them; that's where the real learning happens.
- Read: the vLLM paper (*"Efficient Memory Management for LLM Serving with PagedAttention"*),
  the Orca paper (continuous batching), and vLLM's docs on production deployment.
- Advanced topics after this: tensor/pipeline parallelism (one model across many GPUs),
  disaggregated prefill/decode, LLM-aware routing (Gateway API Inference Extension, llm-d),
  and KServe.
