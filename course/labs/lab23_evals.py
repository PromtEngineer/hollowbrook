"""Lab 23: evaluate every TinyLM checkpoint you have, and learn what the numbers can and cannot say.

(a) every loadable checkpoint in runs/ (the shared Part III checkpoints sft_add_student / nano1000 /
    teacher, plus whatever other labs have saved): held-out addition accuracy (test split, greedy,
    24 new tokens), accuracy on a 7-task mix, and Storyland perplexity, as one markdown table saved to
    runs/eval_report.md, with bootstrap confidence intervals;
(b) how many eval items you need: CI width vs n;
(c) contamination: (1) the n-gram check catches story-QA items planted in a training set; (2) leak
    test-split sums into the shared student's training set, fine-tune, and watch the score on the leaked
    sums inflate while the clean held-out sums do not;
(d) LLM-as-judge scaffolding: a position-bias check on a fair judge and on a biased one.

The table changes whenever another lab re-runs and rewrites its checkpoint.

Run:  python3 labs/lab23_evals.py            (quick)
      python3 labs/lab23_evals.py --full
"""
from _common import setup, check, banner, section, savefig, done, plt

import glob
import os
import random
import time

import torch

from llm import tasks
from llm.data import decontaminate
from llm.evals import (bootstrap_ci, compare_checkpoints, contamination_check, eval_tasks, judge_pairwise,
                       perplexity, position_bias_check, rule_based_judge)
from llm.model import TinyLM
from llm.pipeline import get_add_sft, get_tokenizer, get_tokens, run_path
from llm.sft import SFTConfig, sft_train

args = setup("Lab 23: evaluation — every checkpoint, with error bars, contamination and judge checks")

N_ADD = 50 if args.quick else 200            # held-out sums per checkpoint (the Part III measurement set)
N_MIX = 28 if args.quick else 70             # 7-task mix (4 or 10 items per task type)
N_LEAK = 20 if args.quick else 30            # test-split sums planted into the training set
N_CLEAN = 50 if args.quick else 100          # other test-split sums that stay clean
LEAK_STEPS = 150 if args.quick else 300
LEAK_COPIES = 5                              # a popular benchmark appears on many web pages
PPL_BATCHES = 5 if args.quick else 10
MAX_NEW = 24                                 # a spelled 3-digit answer plus the restated question is ~16 tokens

tok = get_tokenizer()
for name in ("student", "nano1000", "teacher"):
    get_add_sft(name, verbose=False)                                    # cached in runs/ (trained only if missing)
add_set = tasks.make_examples(200, seed=2, tasks=["add"], split="test")[:N_ADD]   # never a training sum
mix_set = tasks.make_examples(N_MIX, seed=2023, split="test")
train_tokens, val_tokens = get_tokens(tok)                              # held-out Storyland stream = val_tokens


# ------------------------------------------------------------------ (a) every checkpoint
section("(a) every loadable checkpoint in runs/")
paths = []
for p in sorted(glob.glob(run_path("*.pt"))):
    if p.endswith("_ckpt.pt"):
        continue                                                        # optimizer checkpoints from Lab 10
    try:
        TinyLM.load(p)
        paths.append(p)
    except Exception as e:                                              # noqa: BLE001
        print(f"   skipping {os.path.basename(p)}: {type(e).__name__}")
print(f"   {len(paths)} checkpoints: {[os.path.basename(p) for p in paths]}")
print(f"   held-out addition: {N_ADD} test-split sums, e.g. {add_set[0].prompt!r} -> {add_set[0].answer!r}")

t0 = time.perf_counter()
rows = []
per_ckpt: dict[str, list[float]] = {}
for p in list(paths):
    try:                                                                # another lab may be rewriting this file right now
        model = TinyLM.load(p)
        stage = torch.load(p, map_location="cpu", weights_only=False).get("extra", {}).get("stage", "?")
    except Exception as e:                                              # noqa: BLE001
        print(f"   skipping {os.path.basename(p)} (being rewritten? {type(e).__name__})")
        paths.remove(p)
        continue
    add = eval_tasks(model, tok, add_set, max_new_tokens=MAX_NEW)
    mix = eval_tasks(model, tok, mix_set, max_new_tokens=MAX_NEW)
    ppl_story = perplexity(model, val_tokens, batch_size=8, seq_len=min(128, model.cfg.max_seq_len), n_batches=PPL_BATCHES)
    lo, hi = bootstrap_ci(add.correct)
    rows.append((os.path.basename(p), stage, model.num_params(), add.accuracy, lo, hi, mix.accuracy, ppl_story, mix.per_task))
    per_ckpt[os.path.basename(p)] = add.correct
    print(f"   {os.path.basename(p):26s} {stage:21s} add {add.accuracy:.2f} [{lo:.2f}, {hi:.2f}]  mix {mix.accuracy:.2f}  "
          f"ppl(story) {ppl_story:7.1f}  {time.perf_counter() - t0:5.0f}s")
task_names = sorted({t for r in rows for t in r[8]})
lines = [f"# TinyLM checkpoint evaluation (greedy, {MAX_NEW} new tokens, test-split items, 95% bootstrap CI)", "",
         f"| checkpoint | stage | params | held-out add ({N_ADD}) | 95% CI | 7-task mix ({N_MIX}) | ppl (Storyland) | "
         + " | ".join(task_names) + " |",
         "|---|---|---:|---:|---|---:|---:|" + "---:|" * len(task_names)]
for name, stage, n, acc, lo, hi, mix_acc, ppl, per_task in rows:
    lines.append(f"| {name} | {stage} | {n:,} | {acc:.2f} | [{lo:.2f}, {hi:.2f}] | {mix_acc:.2f} | {ppl:.1f} | "
                 + " | ".join(f"{per_task.get(t, float('nan')):.2f}" for t in task_names) + " |")
lines += ["", "Perplexity on the chat-formatted eval items (compare_checkpoints):", "",
          compare_checkpoints(paths, tok, mix_set[:8], max_new_tokens=MAX_NEW, n_batches=3)]
report = "\n".join(lines)
with open(run_path("eval_report.md"), "w") as f:
    f.write(report + "\n")
print("\n" + report)
print(f"\n   saved runs/eval_report.md")
acc = {r[0]: r[3] for r in rows}
best = max(rows, key=lambda r: r[3])
check(len(paths) >= 2, "at least two checkpoints were evaluated")
if {"sft_add_student.pt", "sft_add_nano1000.pt"} <= set(acc):
    check(acc["sft_add_nano1000.pt"] > acc["sft_add_student.pt"] + 0.2,
          "1,000 labels beat 500 labels on held-out sums by more than the error bar")
base_rows = [r for r in rows if r[1] == "base"]
if base_rows:
    check(best[3] > max(r[3] for r in base_rows), "every base checkpoint scores below the best post-trained one")
by_ppl = min(rows, key=lambda r: r[7])
print(f"   lowest Storyland perplexity: {by_ppl[0]} ({by_ppl[7]:.2f}); highest held-out addition accuracy: {best[0]} ({best[3]:.2f})")
check(True, "perplexity and task accuracy rank checkpoints " + ("the same way" if by_ppl[0] == best[0] else "differently"))

# ------------------------------------------------------------------ (b) how many items?
section("(b) how wide is the error bar? CI half-width vs number of eval items")
mid = min(rows, key=lambda r: abs(r[3] - 0.5))                          # the checkpoint nearest 50%: widest error bars
mid_correct = per_ckpt[mid[0]]
print(f"   resampling the per-item scores of {mid[0]} ({mid[3]:.2f} on {N_ADD} held-out sums)")
rng = random.Random(0)
print(f"   {'n':>5s} {'acc':>6s} {'95% CI':>14s} {'half-width':>11s}")
for n in (10, 25, 50, 100, 400):
    sample = [rng.choice(mid_correct) for _ in range(n)]                   # resample that model's scores
    lo, hi = bootstrap_ci(sample)
    print(f"   {n:5d} {sum(sample) / n:6.2f} [{lo:.2f}, {hi:.2f}]  {(hi - lo) / 2:11.2f}")
print("   rule of thumb: half-width ≈ 1 / sqrt(n) for accuracies near 0.5; a 0.05 gap needs ~400 items")

# ------------------------------------------------------------------ (c) contamination
section("(c1) detecting a leak: the n-gram overlap check on story-QA items")
# story_qa items: a 3-sentence story plus a question, ~45 words, so the production n = 13 applies
leaked_qa = tasks.make_examples(20, seed=31, tasks=["story_qa"])
clean_qa = tasks.make_examples(20, seed=32, tasks=["story_qa"])
train_docs = [{"text": f"{ex.prompt} {ex.answer}", "source": "sft"} for ex in tasks.make_examples(100, seed=33, tasks=["story_qa"])]
contaminated_docs = train_docs + [{"text": f"{ex.prompt} {ex.answer}", "source": "leak"} for ex in leaked_qa] * LEAK_COPIES
n_gram = 13                                                                # the GPT-3 / Llama report value
print(f"   contamination_check (n={n_gram}): clean train set vs leaked eval  {contamination_check(train_docs, leaked_qa, n=n_gram):.2f} | "
      f"contaminated train set vs leaked eval  {contamination_check(contaminated_docs, leaked_qa, n=n_gram):.2f} | "
      f"contaminated vs the clean eval  {contamination_check(contaminated_docs, clean_qa, n=n_gram):.2f}")
kept = decontaminate(contaminated_docs, [ex.prompt for ex in leaked_qa], n=n_gram)
print(f"   decontaminate() drops {len(contaminated_docs) - len(kept)} of {len(contaminated_docs)} documents")
check(contamination_check(contaminated_docs, leaked_qa, n=n_gram) > 0.9, "contamination_check flags the planted items")
check(contamination_check(train_docs, leaked_qa, n=n_gram) < 0.2, "...and does not flag them against the clean training set")

section(f"(c2) the cost of a leak: {N_LEAK} test-split sums x{LEAK_COPIES} in the student's training set")
leaked = tasks.make_examples(N_LEAK, seed=31, tasks=["add"], split="test")
leaked_prompts = {ex.prompt for ex in leaked}
clean = [ex for ex in tasks.make_examples(3 * N_CLEAN, seed=32, tasks=["add"], split="test")
         if ex.prompt not in leaked_prompts][:N_CLEAN]
labels = tasks.make_examples(500, seed=1, tasks=["add"], split="train")    # the student's own 500 labels
train_set = labels + leaked * LEAK_COPIES
in_test = lambda exs: sum(tasks.in_test_split(e.meta["a"], e.meta["b"]) for e in exs)
print(f"   test-split pairs in the training set: clean labels {in_test(labels)} | with the leak {in_test(train_set)} "
      f"(tasks.in_test_split is itself the decontamination check for arithmetic)")
check(in_test(labels) == 0 and in_test(train_set) == N_LEAK * LEAK_COPIES, "the split hash finds every leaked sum and nothing else")
model, _ = get_add_sft("student", verbose=False)
res_leak0, res_clean0 = eval_tasks(model, tok, leaked, max_new_tokens=MAX_NEW), eval_tasks(model, tok, clean, max_new_tokens=MAX_NEW)
t0 = time.perf_counter()
sft_train(model, tok, train_set, SFTConfig(steps=LEAK_STEPS, batch_size=16, lr=1e-3, warmup_steps=10, log_every=10**9,
                                           eval_every=10**9, replay_weight=0.5), verbose=False, replay_tokens=train_tokens)
res_leak1, res_clean1 = eval_tasks(model, tok, leaked, max_new_tokens=MAX_NEW), eval_tasks(model, tok, clean, max_new_tokens=MAX_NEW)
print(f"   fine-tuned sft_add_student.pt for {LEAK_STEPS} steps on its 500 labels + {N_LEAK} leaked sums x{LEAK_COPIES} "
      f"({time.perf_counter() - t0:.0f}s)")
print(f"   {'':24s} {'before':>8s} {'after':>8s}")
print(f"   {f'leaked sums ({N_LEAK})':24s} {res_leak0.accuracy:8.2f} {res_leak1.accuracy:8.2f}   <- inflated: the model saw these exact sums")
print(f"   {f'clean held-out ({N_CLEAN})':24s} {res_clean0.accuracy:8.2f} {res_clean1.accuracy:8.2f}   <- the honest number")
print(f"   a benchmark of the leaked sums would report {res_leak1.accuracy:.2f}; the model's real held-out accuracy is {res_clean1.accuracy:.2f}")
check(res_leak1.accuracy - res_leak0.accuracy > res_clean1.accuracy - res_clean0.accuracy + 0.2,
      "the leaked sums improve far more than the clean ones: the score is contaminated")

# ------------------------------------------------------------------ (d) judge position bias
section("(d) LLM-as-judge scaffolding: position bias")
ex = tasks.make_examples(1, seed=5, tasks=["add"], split="test")[0]
good = ex.answer
bad = f"{tasks.spell(ex.meta['a'])} + {tasks.spell(ex.meta['b'])} = {tasks.spell(ex.meta['answer'] + 1)}"
print(f"   prompt {ex.prompt!r}: A = {good!r} (correct), B = {bad!r} (off by one)")
fair = position_bias_check(rule_based_judge, ex, good, bad)
first_wins = lambda p, a, b: "A"                                          # a judge that always picks the first answer
longer_wins = lambda p, a, b: "A" if len(a) >= len(b) else "B"            # a length-biased judge
biased = position_bias_check(first_wins, ex, good, bad)
print(f"   rule-based judge : forward {fair['forward']}, swapped {fair['swapped']}  -> consistent={fair['consistent']}")
print(f"   'first wins'     : forward {biased['forward']}, swapped {biased['swapped']}  -> position_bias={biased['position_bias']}")
verbose = "Well, let me think carefully about this. " + bad
print(f"   'longer wins'    : {judge_pairwise(ex, good, verbose, longer_wins)} picks the verbose wrong answer over {good!r}")
n_bias = 0
prompts = tasks.make_examples(20, seed=6, tasks=["add", "upper"], split="test")
for p in prompts:
    n_bias += position_bias_check(first_wins, p, p.answer, p.answer + " and more")["position_bias"]
print(f"   over 20 prompts the 'first wins' judge shows position bias on {n_bias}/20; the rule-based judge on "
      f"{sum(position_bias_check(rule_based_judge, p, p.answer, p.answer + ' and more')['position_bias'] for p in prompts)}/20")
check(fair["consistent"] and biased["position_bias"], "the swap test passes a fair judge and catches a position-biased one")

# ------------------------------------------------------------------ figure
fig, axes = plt().subplots(1, 2, figsize=(12, 4))
names = [r[0].replace(".pt", "") for r in rows]
accs = [r[3] for r in rows]; err = [[r[3] - r[4] for r in rows], [r[5] - r[3] for r in rows]]
axes[0].barh(range(len(rows)), accs, xerr=err, color="#2563eb", alpha=0.8, capsize=3)
axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels(names, fontsize=8); axes[0].set_xlim(0, 1)
axes[0].set_xlabel(f"held-out addition accuracy ({N_ADD} test-split sums, 95% CI)"); axes[0].set_title("every checkpoint")
axes[1].bar([0, 1], [res_leak0.accuracy, res_leak1.accuracy], width=0.35, color="#dc2626", label="leaked test sums")
axes[1].bar([0.4, 1.4], [res_clean0.accuracy, res_clean1.accuracy], width=0.35, color="#16a34a", label="clean test sums")
axes[1].set_xticks([0.2, 1.2]); axes[1].set_xticklabels(["before fine-tune", "after fine-tune"]); axes[1].set_ylim(0, 1)
axes[1].legend(); axes[1].set_title("contamination inflates the score")
fig.tight_layout()
savefig(fig, "lab23_evals.png")
done()
