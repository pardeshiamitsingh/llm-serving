"""Shared helpers for the labs: device selection, model loading, accurate timing."""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SMALL = "HuggingFaceTB/SmolLM2-135M-Instruct"   # draft / default model
LARGE = "HuggingFaceTB/SmolLM2-360M-Instruct"   # target model (same tokenizer)


def device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEV = device()


def sync():
    """GPU work is asynchronous. Without a sync, timers measure only the
    launch of the work, not the work itself."""
    if DEV == "mps":
        torch.mps.synchronize()
    elif DEV == "cuda":
        torch.cuda.synchronize()


class Timer:
    def __enter__(self):
        sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync()
        self.s = time.perf_counter() - self.t0
        self.ms = self.s * 1000


def load(name: str = SMALL, dtype=torch.float16):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(DEV).eval()
    return tok, model


def header(title: str):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
