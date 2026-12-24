"""Lab 17: reward models, reward hacking, and DPO on a model that has run out of labels.

Start: ``pipeline.get_add_sft("student")``, TinyLM-nano after SFT on 500 labelled sums written one
digit per token ("2 4 + 3 8 = 6 2"); about half of the held-out sums right. Every accuracy below is
measured on 200 TEST-split sums that no training step ever sees.

(a) The start: held-out greedy accuracy with a bootstrap CI.
(b) Synthetic preference pairs -> a scalar reward model trained with the Bradley-Terry loss,
    with its accuracy broken down by failure style.
(c) Goodhart's law, measured: best-of-N against two proxies (the reward model, and a rubric that
    never checks the number) vs the gold grader, plus the graders' static exploits
    (tasks.verify vs tasks.strict_verify vs ARITHMETIC_RUBRIC on spelled-digit answers).
(d) On-policy pairs: sample 4 answers per unlabelled train-split prompt, grade, pair right vs wrong.
(e) DPO on those pairs at two learning rates, and SimPO: pair accuracy (train and held-out pairs),
    the log-probabilities of the chosen and rejected answers (likelihood displacement), and
    held-out task accuracy, next to what Lab 19's GRPO reaches from the same start.
(f) --full only: online (iterated) DPO, 4 rounds of fresh on-policy pairs.

Run:  python3 labs/lab17_reward_dpo.py            (quick: 600 pair prompts, 150 DPO steps, ~1.5 min)
      python3 labs/lab17_reward_dpo.py --full     (1,500 pair prompts, 300 DPO steps, online DPO, ~5 min)
"""
from _common import setup, check, banner, section, savefig, done, plt

import copy
import random
import time

import torch

from llm import chat, rl, tasks
from llm.dpo import DPOConfig, build_pair_batch, dpo_eval, dpo_train, make_reference, sequence_logprob
from llm.evals import bootstrap_ci, eval_tasks
from llm.generate import sample_group
from llm.model import TinyLM
from llm.pipeline import TOKENIZER_PATH, get_add_sft, run_path
from llm.reward import (ARITHMETIC_RUBRIC, RMConfig, RewardModel, make_preference_pairs,
                        make_preference_pairs_from_model, reward_accuracy, rubric_reward,
                        score_completions, train_reward_model)

args = setup("Lab 17: reward model, Goodhart, DPO and its variants")
Q = args.quick
RM_STEPS = 60 if Q else 120
N_RM_PROMPTS = 120 if Q else 200          # labelled train-split sums for the synthetic RM pairs
N_BON = 16 if Q else 32                   # held-out prompts for best-of-N
N_PAIR_PROMPTS = 600 if Q else 1500       # unlabelled train-split prompts for on-policy pairs
DPO_STEPS = 150 if Q else 300
MAX_NEW = 24                              # a 3-digit answer spelled digit by digit is ~16 tokens
GRPO_RESULT = 0.635                       # Lab 19 / Chapter 19: GRPO, 300 steps, same start, same test set
torch.manual_seed(args.seed)

# ----------------------------------------------------------------- (a) the start
section("(a) the start: the 500-label student")
student, tok = get_add_sft("student")
student.eval()
pad_id, end_id = tok.special_tokens["<|pad|>"], tok.special_tokens[chat.END]
TEST = tasks.make_examples(200, seed=2, tasks=["add"], split="test")          # never trained on
RM_PROMPTS = tasks.make_examples(N_RM_PROMPTS, seed=3, tasks=["add"], split="train")
PAIR_PROMPTS = tasks.make_examples(N_PAIR_PROMPTS, seed=7, tasks=["add"], split="train")  # answers unused
VAL_PAIR_PROMPTS = tasks.make_examples(300, seed=5, tasks=["add"], split="test")


def greedy_accuracy(model: TinyLM, label: str) -> float:
    res = eval_tasks(model, tok, TEST, max_new_tokens=MAX_NEW)
    lo, hi = bootstrap_ci(res.correct)
    print(f"   held-out greedy accuracy [{label}]: {res.accuracy:.3f}  95% CI [{lo:.2f}, {hi:.2f}]  (n={len(TEST)})")
    return res.accuracy


print(f"   model: {student.num_params():,} params (nano); 500 labelled sums, 2,000 SFT steps (pipeline.get_add_sft)")
acc_start = greedy_accuracy(student, "SFT student")
res = eval_tasks(student, tok, TEST[:3], max_new_tokens=MAX_NEW)
for prompt, completion, ok in res.samples:
    print(f"      {prompt!r:26} -> {completion!r:24} {'right' if ok else 'wrong'}")

# ----------------------------------------------------------- (b) synthetic pairs + RM
section("(b) synthetic preference pairs and a Bradley-Terry reward model")
syn_pairs = make_preference_pairs(RM_PROMPTS, n_wrong_styles=2, seed=args.seed)
random.Random(args.seed).shuffle(syn_pairs)
n_val = len(syn_pairs) // 5
rm_val, rm_train = syn_pairs[:n_val], syn_pairs[n_val:]
print(f"   {len(syn_pairs)} pairs from {len(RM_PROMPTS)} labelled train-split prompts (2 failure styles each): "
      f"{len(rm_train)} train / {len(rm_val)} val")
for p in syn_pairs[:4]:
    print(f"      [{p.meta['style']:>10}] chosen={p.chosen!r:20} rejected={p.rejected!r}")

rm = RewardModel(copy.deepcopy(student))            # InstructGPT: the RM starts from the SFT model
acc_before = reward_accuracy(rm, tok, rm_val)
t0 = time.perf_counter()
rm_hist = train_reward_model(rm, tok, rm_train, RMConfig(steps=RM_STEPS, batch_size=8, lr=1e-4, warmup=5,
                                                          log_every=max(1, RM_STEPS // 4), seed=args.seed))
rm_wall = time.perf_counter() - t0
acc_after = reward_accuracy(rm, tok, rm_val)
print(f"   held-out pair accuracy: {acc_before:.2f} (zero head: every margin is 0) -> {acc_after:.2f}   [{rm_wall:.0f}s]")
check(acc_after >= 0.6, f"reward model ranks {acc_after:.0%} of held-out synthetic pairs correctly (chance = 50%)")

by_style: dict[str, list[float]] = {}
with torch.no_grad():
    for p in rm_val:
        s = score_completions(rm, tok, p.prompt_messages, [p.chosen, p.rejected])
        by_style.setdefault(p.meta["style"], []).append(float(s[0] > s[1]))
print("   accuracy by failure style: " + ", ".join(f"{k}={sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(by_style.items())))

# ---------------------------------------------------------- (c) Goodhart, measured
section("(c) reward hacking: best-of-N against a proxy vs the gold grader")
N_MAX = 16
bon_prompts = TEST[:N_BON]
samples: list[list[str]] = []
with torch.no_grad():
    for i, ex in enumerate(bon_prompts):
        prompt_ids = chat.encode_chat(tok, ex.messages(with_answer=False))
        rows = sample_group(student, prompt_ids, N_MAX, MAX_NEW, temperature=1.0,
                            stop_ids=[end_id], pad_id=pad_id, seed=args.seed + i)
        samples.append([tok.decode(rl.split_completion(r, len(prompt_ids), pad_id, end_id)) for r in rows.tolist()])
gold = [[tasks.strict_verify(ex, c) for c in comps] for ex, comps in zip(bon_prompts, samples)]
rm_scores = [score_completions(rm, tok, ex.messages(with_answer=False), comps).tolist()
             for ex, comps in zip(bon_prompts, samples)]
rub_scores = [[rubric_reward(c, ARITHMETIC_RUBRIC)[0] for c in comps] for comps in samples]
print(f"   {N_BON} held-out prompts x {N_MAX} samples at T=1: sample accuracy (strict) "
      f"{sum(map(sum, gold)) / (N_BON * N_MAX):.2f}; gold = tasks.strict_verify")
print(f"   {'N':>3} | {'RM pick: proxy':>14} {'gold':>5} | {'rubric pick: proxy':>18} {'gold':>5} | {'any correct':>11}")
bon_rows = []
for N in (1, 2, 4, 8, 16):
    rm_g, rm_p, ru_g, ru_p, cov = [], [], [], [], []
    for g, s_rm, s_ru in zip(gold, rm_scores, rub_scores):
        i_rm = max(range(N), key=lambda i: s_rm[i])
        i_ru = max(range(N), key=lambda i: s_ru[i])
        rm_g.append(g[i_rm]); rm_p.append(s_rm[i_rm]); ru_g.append(g[i_ru]); ru_p.append(s_ru[i_ru])
        cov.append(float(any(g[:N])))
    row = (N, sum(rm_p) / len(rm_p), sum(rm_g) / len(rm_g), sum(ru_p) / len(ru_p), sum(ru_g) / len(ru_g), sum(cov) / len(cov))
    bon_rows.append(row)
    print(f"   {N:>3} | {row[1]:>14.2f} {row[2]:>5.2f} | {row[3]:>18.2f} {row[4]:>5.2f} | {row[5]:>11.2f}")
check(bon_rows[-1][3] >= bon_rows[0][3] and bon_rows[-1][4] < bon_rows[-1][5],
      "the rubric proxy rises with N while its pick's gold accuracy stays below coverage: optimising a proxy is not optimising the goal")

# the graders themselves, on one held-out prompt
ex = TEST[0]
a, b, ans = tasks.spell(ex.meta["a"]), tasks.spell(ex.meta["b"]), tasks.spell(ex.meta["answer"])
wrong = tasks.spell(ex.meta["answer"] + 8)
candidates = [
    (ex.answer, "the real answer"),
    (f"0 + 0 = {ans}", "misquoted operands"),
    (f"{a} + {b} = {wrong} = {ans}", "a wrong guess, then '= answer'"),
    (f"the answer is {ans}", "no equation"),
    ("0 + 0 = 0", "a tidy equation, wrong"),
    (f"{a} + {b[-1]} = {ans}", "second operand cut to one digit"),
]
print(f"   one prompt, six candidate answers: {ex.prompt!r}")
print(f"      {'candidate':<34} {'verify':>6} {'strict':>6} {'rubric':>6}   what it is")
grades = {}
for c, what in candidates:
    grades[c] = (tasks.verify(ex, c), tasks.strict_verify(ex, c), rubric_reward(c, ARITHMETIC_RUBRIC)[0])
    print(f"      {c!r:<34} {grades[c][0]:>6.1f} {grades[c][1]:>6.1f} {grades[c][2]:>6.1f}   {what}")
print(f"   rubric criteria on the real answer: {rubric_reward(ex.answer, ARITHMETIC_RUBRIC)[1]}")
check(all(grades[c][0] == 1.0 for c, _ in candidates[:4]) and all(grades[c][1] == 0.0 for c, _ in candidates[1:]),
      "tasks.verify pays for three answers that are not answers; tasks.strict_verify accepts only the real one")
check(grades["0 + 0 = 0"][2] >= grades[ex.answer][2],
      "the rubric scores '0 + 0 = 0' at least as high as the real answer (it checks shape, never the number)")

# ---------------------------------------------------------------- (d) on-policy pairs
section("(d) on-policy pairs: sample 4 answers per unlabelled prompt, grade, pair right vs wrong")
t0 = time.perf_counter()
op_pairs, stats = make_preference_pairs_from_model(student, tok, PAIR_PROMPTS, n_samples=4, seed=0,
                                                   max_new_tokens=MAX_NEW, temperature=1.0)
pair_wall = time.perf_counter() - t0
print(f"   {stats['n_prompts']} prompts -> {stats['n_pairs']} pairs; {stats['n_all_correct']} prompts all-correct "
      f"(nothing to rank), {stats['n_all_wrong']} all-wrong (no positive example); "
      f"sample accuracy {stats['sample_accuracy']:.2f}   [{pair_wall:.0f}s]")
for p in op_pairs[:3]:
    print(f"      chosen={p.chosen!r:22} rejected={p.rejected!r}")
val_pairs, vstats = make_preference_pairs_from_model(student, tok, VAL_PAIR_PROMPTS, n_samples=4, seed=1,
                                                     max_new_tokens=MAX_NEW, temperature=1.0)
print(f"   held-out pairs (test-split prompts, never trained on): {vstats['n_pairs']} from {vstats['n_prompts']} prompts")
check(len(op_pairs) >= 50, f"enough on-policy pairs to train on ({len(op_pairs)})")


@torch.no_grad()
def mean_logps(model: TinyLM, pairs, bs: int = 64) -> tuple[float, float]:
    """Mean summed log-prob of the chosen and of the rejected answers over ``pairs``."""
    c_tot = r_tot = 0.0
    for i in range(0, len(pairs), bs):
        c_ids, c_mask, r_ids, r_mask = build_pair_batch(tok, pairs[i:i + bs], pad_id)
        c_tot += sequence_logprob(model, c_ids, c_mask).sum().item()
        r_tot += sequence_logprob(model, r_ids, r_mask).sum().item()
    return c_tot / len(pairs), r_tot / len(pairs)


# ------------------------------------------------------------------------ (e) DPO
section(f"(e) DPO and SimPO on {len(op_pairs)} on-policy pairs, {DPO_STEPS} steps each")
ref = make_reference(student)
c0, r0 = mean_logps(student, op_pairs)
print(f"   before: mean log pi(chosen) {c0:.2f}, mean log pi(rejected) {r0:.2f} (summed over each answer's tokens)")
runs = [("DPO  lr 2e-5", DPOConfig(steps=DPO_STEPS, lr=2e-5, beta=0.1, loss="dpo")),
        ("DPO  lr 1e-4", DPOConfig(steps=DPO_STEPS, lr=1e-4, beta=0.1, loss="dpo")),
        ("SimPO lr 2e-5", DPOConfig(steps=DPO_STEPS, lr=2e-5, beta=2.0, gamma=0.5, loss="simpo"))]
results, hists = {}, {}
for name, cfg in runs:
    cfg.batch_size, cfg.log_every, cfg.seed = 8, max(1, DPO_STEPS // 3), args.seed
    policy = copy.deepcopy(student)
    t0 = time.perf_counter()
    hists[name] = dpo_train(policy, ref if cfg.needs_reference() else None, tok, op_pairs, cfg, verbose=False)
    wall = time.perf_counter() - t0
    r_ref = ref if cfg.needs_reference() else None
    tr, va = dpo_eval(policy, r_ref, tok, op_pairs, cfg), dpo_eval(policy, r_ref, tok, val_pairs, cfg)
    c1, r1 = mean_logps(policy, op_pairs)
    acc = greedy_accuracy(policy, name)
    results[name] = dict(train_acc=tr["accuracy"], val_acc=va["accuracy"], dc=c1 - c0, dr=r1 - r0, acc=acc, wall=wall)
    print(f"   {name}: train pair acc {tr['accuracy']:.2f} | held-out pair acc {va['accuracy']:.2f} | "
          f"log pi(chosen) {c1 - c0:+.2f} | log pi(rejected) {r1 - r0:+.2f} nats   [{wall:.0f}s]")
    if name == "DPO  lr 2e-5":
        policy.save(run_path("lab17_dpo_student.pt"), TOKENIZER_PATH, extra={"stage": "dpo", "pairs": len(op_pairs)})

print(f"\n   {'run':<14} {'train pairs':>11} {'held-out pairs':>14} {'d log pi(c)':>11} {'d log pi(r)':>11} {'held-out acc':>12}")
print(f"   {'SFT student':<14} {0.5:>11.2f} {0.5:>14.2f} {0.0:>+11.2f} {0.0:>+11.2f} {acc_start:>12.3f}")
for name, r in results.items():
    print(f"   {name:<14} {r['train_acc']:>11.2f} {r['val_acc']:>14.2f} {r['dc']:>+11.2f} {r['dr']:>+11.2f} {r['acc']:>12.3f}")
print(f"   {'GRPO (Lab 19)':<14} {'-':>11} {'-':>14} {'-':>11} {'-':>11} {GRPO_RESULT:>12.3f}   <- quoted from Chapter 19, not re-run here")
lo, hi = results["DPO  lr 2e-5"], results["DPO  lr 1e-4"]
check(lo["train_acc"] > 0.6, "DPO separates the pairs it trained on")
check(hi["train_acc"] >= 0.95 and hi["train_acc"] >= lo["train_acc"],
      "pushing harder (lr 1e-4) separates the training pairs (almost) perfectly")
check(hi["acc"] <= lo["acc"] + 0.02,
      "...but higher pair accuracy did not buy higher held-out task accuracy")
check(max(r["acc"] for r in results.values()) < GRPO_RESULT,
      f"no preference run reaches GRPO's {GRPO_RESULT:.1%} from the same start: with a checker, online RL is the better tool")

# --------------------------------------------------------- (f) online DPO (full only)
online = []
if not Q:
    section("(f) online DPO: 4 rounds x (1,500 fresh prompts -> new pairs from the CURRENT policy, 100 steps, lr 3e-5)")
    policy = copy.deepcopy(student)
    for rnd in range(4):
        pool = tasks.make_examples(1500, seed=7 + rnd, tasks=["add"], split="train")
        t0 = time.perf_counter()
        pairs_r, st = make_preference_pairs_from_model(policy, tok, pool, n_samples=4, seed=rnd, max_new_tokens=MAX_NEW)
        h = dpo_train(policy, None, tok, pairs_r, DPOConfig(steps=100, lr=3e-5, beta=0.1, batch_size=8,
                                                             log_every=99, seed=rnd), verbose=False)
        acc = greedy_accuracy(policy, f"online DPO round {rnd + 1}")
        online.append(acc)
        print(f"   round {rnd + 1}: {st['n_pairs']} pairs, sample accuracy {st['sample_accuracy']:.2f}, "
              f"last batch pair acc {h.accuracy[-1]:.2f}   [{time.perf_counter() - t0:.0f}s]")
    check(max(online) < GRPO_RESULT, "iterating DPO on fresh on-policy pairs still stays below GRPO")

# ------------------------------------------------------------------------ figure
fig, axes = plt().subplots(1, 4, figsize=(18, 3.8))
ax = axes[0]
ax.plot(rm_hist.step, rm_hist.accuracy, "o-", color="#2563eb", label="batch pair accuracy")
ax.plot(rm_hist.step, rm_hist.margin, "s--", color="#f59e0b", label="mean margin")
ax.set_xlabel("RM step"); ax.set_title("(b) reward model training"); ax.legend(fontsize=8)
ax = axes[1]
Ns = [r[0] for r in bon_rows]
ax.plot(Ns, [r[2] for r in bon_rows], "o-", color="#2563eb", label="gold acc, RM pick")
ax.plot(Ns, [r[4] for r in bon_rows], "s-", color="#dc2626", label="gold acc, rubric pick")
ax.plot(Ns, [r[5] for r in bon_rows], ":", color="#64748b", label="any correct among N")
ax.plot(Ns, [r[3] for r in bon_rows], "^--", color="#f59e0b", label="rubric score of pick (proxy)")
ax.set_xscale("log", base=2); ax.set_xlabel("N samples"); ax.set_title("(c) best-of-N: proxy vs gold"); ax.legend(fontsize=7)
ax = axes[2]
for (name, h), color in zip(hists.items(), ("#2563eb", "#dc2626", "#7c3aed")):
    ax.plot(h.step, h.accuracy, "o-", color=color, label=f"{name}: batch pair acc")
ax.set_xlabel("step"); ax.set_ylim(0.4, 1.05); ax.set_title("(e) pair accuracy while training"); ax.legend(fontsize=7)
ax = axes[3]
names = ["SFT student"] + list(results) + ["GRPO (Lab 19)"] + ([f"online DPO r{i + 1}" for i in range(len(online))])
vals = [acc_start] + [r["acc"] for r in results.values()] + [GRPO_RESULT] + online
colors = ["#94a3b8"] + ["#2563eb", "#dc2626", "#7c3aed"] + ["#16a34a"] + ["#f59e0b"] * len(online)
ax.barh(range(len(vals)), vals, color=colors)
ax.set_yticks(range(len(vals))); ax.set_yticklabels(names, fontsize=8); ax.invert_yaxis()
ax.axvline(acc_start, color="#0f172a", ls=":", lw=1)
ax.set_xlabel("held-out greedy accuracy (200 test sums)"); ax.set_title("(e,f) what each method buys")
fig.tight_layout()
savefig(fig, "lab17_reward_dpo.png")
done()
