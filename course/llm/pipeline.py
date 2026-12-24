"""Shared helpers so every lab can get "the" corpus, tokenizer and base model.

Artifacts live in ``course/runs/`` (git-ignored). A lab that needs a pretrained base
model calls ``get_base_model()``; if no checkpoint exists it trains one (quick mode:
~1 min, full mode: ~5 min on a laptop CPU).
"""
from __future__ import annotations

import os
from typing import Optional

import torch

from .config import preset
from .data import (make_corpus, corpus_text, tokenize_and_pack, split_train_val,
                   download_tinyshakespeare)
from .model import TinyLM
from .tokenizer import BPETokenizer, CHAT_SPECIAL_TOKENS
from .train import TrainConfig, train

COURSE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(COURSE_DIR, "runs")
FIG_DIR = os.path.join(COURSE_DIR, "figures", "generated")
os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

TOKENIZER_PATH = os.path.join(RUNS_DIR, "tokenizer.json")
BASE_QUICK = os.path.join(RUNS_DIR, "base_nano.pt")
BASE_FULL = os.path.join(RUNS_DIR, "base_small.pt")
VOCAB_SIZE = 1024


def run_path(name: str) -> str:
    return os.path.join(RUNS_DIR, name)


def fig_path(name: str) -> str:
    return os.path.join(FIG_DIR, name)


def get_corpus(n_docs: int = 6000, seed: int = 0) -> list[dict]:
    return make_corpus(n_docs, seed)


def get_tokenizer(docs: Optional[list[dict]] = None, force: bool = False) -> BPETokenizer:
    """The course tokenizer: byte-level BPE trained on Storyland with up to 1024 entries.

    Storyland has only ~400 distinct words, so BPE runs out of pairs to merge after ~600
    merges and the real vocabulary is ~870 (Chapter 2 calls this *saturation*)."""
    if os.path.exists(TOKENIZER_PATH) and not force:
        return BPETokenizer.load(TOKENIZER_PATH)
    docs = docs or get_corpus()
    tok = BPETokenizer().train(corpus_text(docs), VOCAB_SIZE, CHAT_SPECIAL_TOKENS)
    tok.save(TOKENIZER_PATH)
    return tok


def get_tokens(tok: Optional[BPETokenizer] = None, docs: Optional[list[dict]] = None):
    docs = docs or get_corpus()
    tok = tok or get_tokenizer(docs)
    return split_train_val(tokenize_and_pack(docs, tok))


def get_base_model(quick: bool = False, force: bool = False, verbose: bool = True) -> tuple[TinyLM, BPETokenizer]:
    """Return (base model, tokenizer), pretraining one if needed."""
    path = BASE_QUICK if quick else BASE_FULL
    tok = get_tokenizer()
    if os.path.exists(path) and not force:
        return TinyLM.load(path), tok
    # If another process is already training this checkpoint (labs run in parallel), wait for it.
    lock = path + ".lock"
    if os.path.exists(lock) and not force:
        import time
        if verbose:
            print(f"[pipeline] another process is training {os.path.basename(path)}; waiting...")
        for _ in range(120):
            time.sleep(10)
            if os.path.exists(path):
                return TinyLM.load(path), tok
    open(lock, "w").close()
    docs = get_corpus()
    train_tokens, val_tokens = get_tokens(tok, docs)
    cfg = preset("nano" if quick else "small", vocab_size=tok.vocab_size)
    model = TinyLM(cfg)
    tc = TrainConfig(steps=150 if quick else 700, batch_size=32, seq_len=128, optimizer="muon",
                     lr=1e-3, warmup_steps=20 if quick else 50, schedule="wsd", eval_every=50 if quick else 100,
                     log_every=25)
    if verbose:
        print(f"[pipeline] pretraining {'nano' if quick else 'small'} base model "
              f"({model.num_params():,} params, {tc.steps} steps) -> {path}")
    try:
        train(model, train_tokens, val_tokens, tc, verbose=verbose)
        model.save(path, TOKENIZER_PATH, extra={"stage": "base"})
    finally:
        if os.path.exists(lock):
            os.remove(lock)
    return model, tok


# ------------------------------------------------- shared post-training checkpoints
# Part III's labs all start from the same "addition" SFT models, so they are built once,
# here, and cached in runs/. The numbers in the comments were measured on a 4-core CPU.
ADD_SFT_RECIPES = {
    # name: (base size, labelled training sums, SFT steps)
    # The RL *student*: 500 labels is the regime where SFT plateaus (~48% on held-out sums)
    # and more SFT overfits, so RL and distillation have real headroom (Chapters 17-20).
    "student": ("nano", 500, 2000),
    # 1,000 labels is enough for nano to learn the procedure (~94% held-out): the "more labels" reference.
    "nano1000": ("nano", 1000, 2000),
    # The distillation *teacher*: the small model on 4,000 labels (~84% held-out, Chapter 20).
    "teacher": ("small", 4000, 1200),
}


def get_add_sft(name: str = "student", force: bool = False, verbose: bool = True) -> tuple[TinyLM, BPETokenizer]:
    """Return a cached addition-SFT model (see ``ADD_SFT_RECIPES``), training it if missing.

    Training data: ``tasks.make_examples(n, seed=1, tasks=["add"], split="train")``, i.e. the
    digit-by-digit format and never a test-split sum. SFT uses replay (weight 0.5) of the
    pretraining stream so the model keeps its Storyland perplexity (Chapter 15).
    """
    from .sft import SFTConfig, sft_train
    from . import tasks
    size, n_labels, steps = ADD_SFT_RECIPES[name]
    path = run_path(f"sft_add_{name}.pt")
    tok = get_tokenizer()
    if os.path.exists(path) and not force:
        return TinyLM.load(path), tok
    model, tok = get_base_model(quick=(size == "nano"), verbose=verbose)
    train_tokens, _ = get_tokens(tok)
    examples = tasks.make_examples(n_labels, seed=1, tasks=["add"], split="train")
    if verbose:
        print(f"[pipeline] SFT '{name}': {size} base, {n_labels} labelled sums, {steps} steps -> {path}")
    cfg = SFTConfig(steps=steps, lr=1e-3, warmup_steps=20, log_every=max(1, steps // 4), eval_every=10**9,
                    max_len=model.cfg.max_seq_len, replay_weight=0.5)
    sft_train(model, tok, examples, cfg, verbose=verbose, replay_tokens=train_tokens)
    model.save(path, TOKENIZER_PATH, extra={"stage": "sft", "recipe": name, "n_labels": n_labels,
                                            "steps": steps, "size": size})
    return model, tok


def device_summary() -> str:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return f"torch {torch.__version__} | device {dev} | threads {torch.get_num_threads()}"
