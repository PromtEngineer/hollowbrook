"""Lab 15: supervised fine-tuning — the format, the tokenization, the forgetting, and LoRA.

    python3 labs/lab15_sft.py            # --quick: TinyLM-nano throughout, saves runs/sft_nano.pt (~6 min of compute)
    python3 labs/lab15_sft.py --full     # + pass@8, 200-item evals, the multi-task demo on TinyLM-small -> runs/sft_small.pt (~9 min)

What you will see:
  1. one digit-format addition example through the chat template, and the train/test split (zero overlap);
  2. the base model on held-out sums: zero, and it never emits <|end|>;
  3. multi-task SFT (upper / reverse / count / add) with replay: the FORMAT is learned in a few hundred
     steps; upper/reverse score high because their 55 words were all seen in training (memorisation),
     while addition is graded on held-out sums (generalisation). Saves runs/sft_nano.pt (sft_small.pt in --full);
  4. tokenization decides learnability: the same 9,000 labelled sums written three ways
     (plain "23 + 45 = 68", one digit per token "2 3 + 4 5 = 6 8", digits with the answer reversed
     "2 3 + 4 5 = 8 6"), same steps, accuracy on held-out sums;
  5. replay: the digit run again with pretraining text mixed into every step: held-out accuracy and
     Storyland perplexity (catastrophic forgetting, measured and prevented);
  6. LoRA vs full fine-tuning on the digit task: trainable parameters, accuracy, forgetting, cost.
"""
from _common import setup, check, banner, section, savefig, done, plt

import copy
import random
import time

import torch

from llm import tasks
from llm.chat import build_sft_example, encode_chat
from llm.data import OBJECTS, COLORS, PLACES, ANIMALS
from llm.evals import eval_tasks, perplexity
from llm.generate import sample_group
from llm.model import TinyLM
from llm.pipeline import get_tokenizer, get_base_model, get_tokens, run_path, TOKENIZER_PATH
from llm.sft import (SFTConfig, sft_train, build_sft_dataset, sft_loss, describe_mask, apply_lora,
                     trainable_params, LoRALinear, respond)
from llm.tasks import TaskExample, make_examples, spell

args = setup("Lab 15: supervised fine-tuning (format, tokenization, replay, LoRA)")

# ---- multi-task demo (section 3)
TASKS = ["upper", "reverse", "count", "add"]
MT_TRAIN = 2000
MT_VAL = 32 if args.quick else 48
MT_STEPS = 750 if args.quick else 800
# ---- the addition experiments (sections 4-6): TinyLM-nano in both modes, so --full reproduces --quick at a larger eval
N_LABELS = 9000                 # labelled train-split sums (drawn with replacement: ~5,700 distinct pairs)
STEPS = 1200
EVAL_AT = 400                   # constant LR, so the accuracy at step 400/800 is what a 400/800-step run would get
N_TEST = 100 if args.quick else 200
N_PASS = 0 if args.quick else 100   # held-out sums for sampled accuracy and pass@8 (--full only)
LR = 1e-3                       # = SFTConfig's default, TinyLM's pretraining rate (see the chapter)
LORA_RANK, LORA_LR = 8, 3e-3    # adapters tolerate (and need) a higher LR than the full weights
WORDS = OBJECTS + COLORS + PLACES + ANIMALS   # the word list upper/reverse draw from (tasks.make_example)
MAX_NEW = 24                    # a spelled sum "9 9 + 9 9 = 1 9 8" is 15 tokens, plus <|end|>

tok = get_tokenizer()
pad_id, end_id = tok.special_tokens["<|pad|>"], tok.special_tokens["<|end|>"]
base, _ = get_base_model(quick=True, verbose=False)
train_tokens, val_tokens = get_tokens(tok)
n_all = sum(p.numel() for p in base.parameters())
print(f"base model (nano): {base.num_params():,} non-embedding params ({n_all:,} total), max_seq_len {base.cfg.max_seq_len}")


def ppl(model: TinyLM) -> float:
    return perplexity(model, val_tokens, batch_size=8, seq_len=128, n_batches=8)


def reformat(ex: TaskExample, fmt: str) -> TaskExample:
    """The same sum in one of three spellings. ``meta["answer"]`` is what ``tasks.verify`` compares
    (spaces removed) with the text after the model's "=" sign."""
    a, b, s = ex.meta["a"], ex.meta["b"], ex.meta["answer"]
    if fmt == "digits":
        return ex                                                  # the library's format
    if fmt == "plain":                                             # every number below 199 is ONE token
        q = f"{a} + {b}"
        return TaskExample("add", f"What is {q}?", f"{q} = {s}", {"answer": s, "a": a, "b": b})
    q, rev = f"{spell(a)} + {spell(b)}", str(s)[::-1]              # "reversed": least-significant digit first
    return TaskExample("add", f"What is {q}?", f"{q} = {' '.join(rev)}", {"answer": rev, "a": a, "b": b})


@torch.no_grad()
def sampled(model: TinyLM, exs: list[TaskExample], k: int = 8) -> tuple[float, float]:
    """Mean accuracy of k samples at temperature 1, and pass@k (at least one of k right)."""
    s = pk = 0.0
    for i, e in enumerate(exs):
        ids = encode_chat(tok, e.messages(with_answer=False))
        rows = sample_group(model, ids, k, MAX_NEW, temperature=1.0, stop_ids=[end_id], pad_id=pad_id, seed=i)
        ok = [tasks.verify(e, tok.decode([t for t in r[len(ids):].tolist() if t not in (end_id, pad_id)])) for r in rows]
        s += sum(ok) / k
        pk += max(ok)
    return s / len(exs), pk / len(exs)


# ------------------------------------------------------------ 1. data
section("1. digit-format addition through the template; the train/test split")
train_add = make_examples(N_LABELS, seed=1, tasks=["add"], split="train")
test_add = make_examples(N_TEST, seed=2, tasks=["add"], split="test")
ex0 = train_add[0]
print(f"  {ex0.prompt!r} -> {ex0.answer!r}")
ids, mask = build_sft_example(tok, ex0.messages())
print("  " + describe_mask(tok, ids, mask))
print(f"  {len(ids)} tokens, {sum(mask)} trainable: the restated sum, the answer digits (with the spaces between them) and <|end|>")
pairs_tr = {(e.meta["a"], e.meta["b"]) for e in train_add}
pairs_te = {(e.meta["a"], e.meta["b"]) for e in test_add}
print(f"  {N_LABELS} labelled train-split sums ({len(pairs_tr):,} distinct pairs) | {N_TEST} held-out test-split sums "
      f"({len(pairs_te)} distinct) | overlap {len(pairs_tr & pairs_te)}")
check(not pairs_tr & pairs_te, "no held-out sum appears in the training labels (tasks.in_test_split)")
for fmt in ("plain", "digits", "reversed"):
    e = reformat(ex0, fmt)
    pieces = [tok.token_str(i) for i in tok.encode(e.answer)]
    print(f"  {fmt:<9} {e.answer!r:<26} -> {len(pieces):>2} tokens: {'|'.join(pieces)}")

# ------------------------------------------------------------ 2. before
section("2. the base model on held-out sums (greedy, max 24 new tokens)")
ppl_base = ppl(base)
before = eval_tasks(base, tok, test_add[:20], max_new_tokens=MAX_NEW)
for prompt, completion, ok in before.samples[:2]:
    print(f"  {prompt!r:<24} -> {completion!r}")
print(f"  accuracy {before.accuracy:.2f} on 20 held-out sums | Storyland val perplexity {ppl_base:.2f}")
check(before.accuracy == 0.0, "the base model scores 0.00: it has never seen the format")

# ------------------------------------------------------------ 3. multi-task SFT (the format)
mt_size = "nano" if args.quick else "small"
section(f"3. multi-task SFT on {TASKS}: {mt_size}, {MT_STEPS} steps, replay 0.5 -> the checkpoint later labs load")
mt_base = base if args.quick else get_base_model(quick=False, verbose=False)[0]
mt_ppl0 = ppl_base if args.quick else ppl(mt_base)
mt_train = make_examples(MT_TRAIN, seed=args.seed + 1, tasks=TASKS, split="train")
mt_val = make_examples(MT_VAL, seed=args.seed + 2, tasks=TASKS, split="test")
for ex in mt_train[:4]:
    print(f"  [{ex.task:<7}] {ex.prompt!r:<34} -> {ex.answer!r}")
seen = {ex.prompt for ex in mt_train}
copy_val = [ex for ex in mt_val if ex.task in ("upper", "reverse")]
print(f"  upper/reverse validation prompts also in the training set: {sum(ex.prompt in seen for ex in copy_val)}/{len(copy_val)} "
      f"(their words come from one {len(WORDS)}-word list)")
mt = copy.deepcopy(mt_base)
mcfg = SFTConfig(steps=MT_STEPS, batch_size=16, lr=LR, warmup_steps=20, schedule="cosine", log_every=150,
                 eval_every=250, eval_max_new_tokens=MAX_NEW, seed=args.seed, replay_weight=0.5)
t0 = time.perf_counter()
mhist = sft_train(mt, tok, mt_train, mcfg, val_examples=mt_val, verbose=True, replay_tokens=train_tokens)
mt_time = time.perf_counter() - t0
mt_after = eval_tasks(mt, tok, mt_val, max_new_tokens=MAX_NEW)
print(mt_after.table())
shown = set()
for (prompt, completion, ok), task in zip(mt_after.samples, mt_after.tasks):
    if task not in shown:
        shown.add(task)
        want = next(ex.answer for ex in mt_val if ex.prompt == prompt)
        print(f"  [{task:<7}] {prompt!r:<34} -> {completion!r:<22} {'✓' if ok else '✗'} (want {want!r})")
mt_add_seen = eval_tasks(mt, tok, [ex for ex in mt_train if ex.task == "add"][:50], max_new_tokens=MAX_NEW).accuracy
mt_add_test = eval_tasks(mt, tok, test_add[:50], max_new_tokens=MAX_NEW).accuracy
mt_ppl = ppl(mt)
n_add = sum(ex.task == "add" for ex in mt_train)
print(f"  {MT_STEPS} steps in {mt_time:.0f}s | add ({n_add} labels): {mt_add_seen:.2f} on 50 TRAINING sums vs {mt_add_test:.2f} on 50 HELD-OUT sums"
      f" | Storyland perplexity {mt_ppl0:.2f} -> {mt_ppl:.2f}")
replies = [respond(mt, tok, ex.prompt, max_new_tokens=MAX_NEW) for ex in mt_val[:8]]
check(all(len(tok.encode(a, allowed_special=False)) < MAX_NEW for a in replies), "every reply is short and ends with <|end|>: the format is learned")
copy_acc = sum(mt_after.per_task.get(t, 0) for t in ("upper", "reverse")) / 2
check(copy_acc >= 0.5, f"upper/reverse are mostly right ({copy_acc:.2f}) — on words the model saw in training")
check(mt_ppl < 1.5 * mt_ppl0, "with replay the model keeps its Storyland perplexity")
save_path = run_path("sft_nano.pt" if args.quick else "sft_small.pt")
mt.save(save_path, TOKENIZER_PATH, extra={"stage": "sft", "tasks": TASKS, "steps": MT_STEPS, "lr": LR, "replay_weight": 0.5,
                                           "accuracy": mt_after.accuracy, "per_task": mt_after.per_task})
print(f"saved {save_path}: the multi-task instruction follower (Labs 14, 24 and 29 look for it)")

# ------------------------------------------------------------ 4. tokenization
section(f"4. tokenization decides learnability: {N_LABELS} labels, {STEPS} steps each, constant LR {LR:.0e}, held-out accuracy")


def run_add(fmt: str, replay: float = 0.0, lora_rank: int = 0, lr: float = LR, curve: bool = True):
    model = copy.deepcopy(base)
    cfg = SFTConfig(steps=STEPS, batch_size=16, lr=lr, warmup_steps=20, schedule="constant", log_every=STEPS // 2,
                    eval_every=EVAL_AT if curve else 10**9, eval_max_new_tokens=MAX_NEW, seed=args.seed, replay_weight=replay,
                    lora_rank=lora_rank)
    t0 = time.perf_counter()
    hist = sft_train(model, tok, [reformat(e, fmt) for e in train_add], cfg, val_examples=[reformat(e, fmt) for e in test_add],
                     verbose=False, replay_tokens=train_tokens if replay else None)
    secs = time.perf_counter() - t0
    out = {"fmt": fmt, "model": model, "hist": hist, "acc": hist.val_acc[-1], "secs": secs, "ppl": ppl(model)}
    if N_PASS:
        out["sampled"], out["pass8"] = sampled(model, [reformat(e, fmt) for e in test_add[:N_PASS]])
    curve = "  ".join(f"{(s + 1) // 100 * 100}:{a:.2f}" for s, a in zip(hist.val_step, hist.val_acc))
    extra = f" | sampled {out['sampled']:.3f} pass@8 {out['pass8']:.2f}" if N_PASS else ""
    print(f"  {fmt:<9} replay {replay:.1f}{' LoRA r=' + str(lora_rank) if lora_rank else '':<9} held-out acc by step  {curve}"
          f"{extra} | {secs:.0f}s")
    return out


runs = {fmt: run_add(fmt) for fmt in ("plain", "digits", "reversed")}
acc = {f: r["acc"] for f, r in runs.items()}
for fmt in ("plain", "digits", "reversed"):
    e = reformat(test_add[0], fmt)
    print(f"  {fmt:<9} {e.prompt!r:<24} -> {respond(runs[fmt]['model'], tok, e.prompt, max_new_tokens=MAX_NEW)!r:<26} (want {e.answer!r})")
check(acc["plain"] <= 0.15, f"plain numbers (one token each) stay near zero on held-out sums ({acc['plain']:.2f}): only memorisation is possible")
check(acc["digits"] > acc["plain"] + 0.1, f"one digit per token generalises to unseen sums ({acc['digits']:.2f} vs {acc['plain']:.2f})")
check(acc["reversed"] > acc["digits"], f"reversing the answer digits learns faster still ({acc['reversed']:.2f}): each digit needs only digits already seen + a carry")

# ------------------------------------------------------------ 5. replay
section("5. catastrophic forgetting and replay: the digit run again, with replay_weight 0.5")
rep = run_add("digits", replay=0.5, curve=False)
nor = runs["digits"]
print(f"  {'run':<16}{'held-out acc':>13}{'Storyland ppl':>15}{'time':>7}" + (f"{'sampled':>9}{'pass@8':>8}" if N_PASS else ""))
for name, r in (("no replay", nor), ("replay 0.5", rep)):
    print(f"  {name:<16}{r['acc']:>13.2f}{ppl_base:>7.2f} -> {r['ppl']:<7.2f}{r['secs']:>6.0f}s"
          + (f"{r['sampled']:>9.3f}{r['pass8']:>8.2f}" if N_PASS else ""))
check(nor["ppl"] > 10 * ppl_base, f"without replay Storyland perplexity explodes ({ppl_base:.2f} -> {nor['ppl']:.0f}): catastrophic forgetting")
check(rep["ppl"] < 1.2 * ppl_base, f"with replay it stays at {rep['ppl']:.2f}")
check(rep["acc"] > acc["plain"] + 0.1, f"and the replay run still learns the held-out sums ({rep['acc']:.2f})")

# ------------------------------------------------------------ 6. LoRA
section(f"6. LoRA rank {LORA_RANK} vs full fine-tuning on the digit task")
demo = copy.deepcopy(base)
x_probe = torch.tensor([ids[:32]])
with torch.no_grad():
    logits_before, _ = demo(x_probe)
apply_lora(demo, LORA_RANK)
n_lora = trainable_params(demo)
with torch.no_grad():
    logits_after, _ = demo(x_probe)
q = demo.blocks[0].attn.q_proj
print(f"  wrapped {sum(isinstance(m, LoRALinear) for m in demo.modules())} linear layers; block 0 q_proj: W {tuple(q.base.weight.shape)} frozen, "
      f"A {tuple(q.lora_A.shape)} + B {tuple(q.lora_B.shape)} trainable, scale alpha/r = {q.scale:.1f}")
print(f"  trainable params: {n_lora:,} (LoRA) vs {n_all:,} (full) = {100 * n_lora / n_all:.1f}%")
check(torch.allclose(logits_before, logits_after, atol=1e-5), "at initialisation B = 0, so the LoRA model computes exactly what the base did")
lo = run_add("digits", lora_rank=LORA_RANK, lr=LORA_LR, curve=False)
print(f"  LoRA    {test_add[0].prompt!r:<24} -> {respond(lo['model'], tok, test_add[0].prompt, max_new_tokens=MAX_NEW)!r}")
check(not any(isinstance(m, LoRALinear) for m in lo["model"].modules()), "sft_train merged the adapters: the result is a plain TinyLM again")
check(set(k for k, _ in lo["model"].named_parameters()) == set(k for k, _ in base.named_parameters()),
      "...with the same parameter names as the base (so save/load work)")
print(f"\n  {'method':<20}{'trainable':>11}{'held-out acc':>13}{'Storyland ppl':>15}{'time':>7}")
for name, n, r in (("full FT", n_all, nor), ("full FT + replay", n_all, rep), (f"LoRA r={LORA_RANK}", n_lora, lo)):
    print(f"  {name:<20}{n:>11,}{r['acc']:>13.2f}{r['ppl']:>15.2f}{r['secs']:>6.0f}s")
check(lo["ppl"] < nor["ppl"], f"LoRA forgets less than full fine-tuning (perplexity {lo['ppl']:.1f} vs {nor['ppl']:.0f})")


def ms_per_step(m: TinyLM, n: int = 10) -> float:
    """Forward + backward + AdamW step on one batch, without evals."""
    from llm.sft import _batches
    batches = _batches(build_sft_dataset(tok, train_add[:64]), 16, random.Random(0))
    opt = torch.optim.AdamW([p_ for p_ in m.parameters() if p_.requires_grad], lr=1e-4)
    m.train()
    for i in range(n + 2):
        if i == 2:
            t0 = time.perf_counter()                               # two warm-up steps first
        sft_loss(m, next(batches), pad_id, "cpu").backward(); opt.step(); opt.zero_grad()
    m.eval()
    return 1000 * (time.perf_counter() - t0) / n


bench_full = ms_per_step(copy.deepcopy(base))
bench_lora = ms_per_step(apply_lora(copy.deepcopy(base), LORA_RANK))
print(f"  one training step, evals excluded: full FT {bench_full:.0f} ms | LoRA {bench_lora:.0f} ms")
check(bench_lora < 1.5 * bench_full, "a LoRA step is no more expensive than a full step (LoRA's win is memory, not speed, at this size)")

# ------------------------------------------------------------ figure
fig, axes = plt().subplots(1, 3, figsize=(15, 4))
colors = {"plain": "#94a3b8", "digits": "#2563eb", "reversed": "#16a34a"}
ax = axes[0]
for fmt, r in runs.items():
    ax.plot([0] + [(s + 1) // 100 * 100 for s in r["hist"].val_step], [0] + r["hist"].val_acc, marker="o", color=colors[fmt], label=fmt)
ax.set_ylim(0, 1); ax.set_xlabel("SFT step"); ax.set_ylabel("held-out accuracy (greedy)")
ax.set_title(f"same {N_LABELS} sums, three spellings"); ax.legend()
ax = axes[1]
names = ["full FT", "full FT\n+ replay", f"LoRA r={LORA_RANK}"]
rs = [nor, rep, lo]
ax.bar(range(3), [r["acc"] for r in rs], color=["#2563eb", "#16a34a", "#f59e0b"])
ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_ylim(0, 1); ax.set_ylabel("held-out accuracy")
ax2 = ax.twinx()
ax2.plot(range(3), [r["ppl"] for r in rs], "kD--", label="Storyland perplexity"); ax2.set_yscale("log")
ax2.axhline(ppl_base, color="#64748b", ls=":"); ax2.set_ylabel("Storyland perplexity (log)"); ax2.legend(loc="upper right", fontsize=8)
ax.set_title("forgetting: replay and LoRA")
ax = axes[2]
xs = range(len(TASKS))
ax.bar(list(xs), [mt_after.per_task.get(t, 0) for t in TASKS], 0.5, color="#2563eb", label=f"multi-task SFT ({mt_size}), base = 0")
ax.set_xticks(list(xs)); ax.set_xticklabels(TASKS); ax.set_ylim(0, 1.15); ax.set_ylabel("accuracy"); ax.legend(loc="upper right", fontsize=8)
ax.set_title("multi-task SFT (upper/reverse: seen words; add: held-out)")
fig.tight_layout()
savefig(fig, "lab15_sft.png")
done()
