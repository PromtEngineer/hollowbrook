"""Lab 19: GRPO with a verifiable reward: RL keeps improving a model after its labels run out.

Start: ``pipeline.get_add_sft("student")``, TinyLM-nano after SFT on 500 labelled sums written one
digit per token ("2 4 + 3 8 = 6 2"). It answers all 500 of its training sums and about half of the
held-out ones: the labels are used up.

(a) The start: greedy accuracy on its own labels and on 200 held-out (test-split) sums with a
    bootstrap CI, plus sampled accuracy and pass@8 on 100 held-out sums at temperature 1.
(b) The pieces: the strict verifiable reward, one rollout group, group-relative advantages.
(c) GRPO on 2,000 UNLABELLED train-split prompts with the tuned ``GRPOConfig`` defaults
    (DAPO-style: clip-higher, dynamic sampling, token-level loss, no KL), logging every signal.
(d) Before vs after on the held-out sums, and the control: more SFT on the same 500 labels.
(e) Test-time compute: majority vote and pass@N against the number of samples N.
(f) --full only: ablations (sequence-level loss, no dynamic sampling, Dr. GRPO, and, with two
    PPO epochs so that the clip acts, symmetric clip and GSPO), each from the same start.

Saves runs/grpo_nano.pt (the RL'd student; Lab 29 reuses it).

Run:  python3 labs/lab19_grpo.py            (quick: 200 GRPO steps, 500-step SFT control, ~3 min)
      python3 labs/lab19_grpo.py --full     (300 steps, 1,500-step SFT control, ablations, ~12 min)
"""
from _common import setup, check, banner, section, savefig, done, plt

import collections
import copy
import time

import numpy as np
import torch

from llm import chat, rl, tasks
from llm.evals import bootstrap_ci, eval_tasks
from llm.generate import sample_group
from llm.model import TinyLM
from llm.pipeline import TOKENIZER_PATH, get_add_sft, get_tokens, run_path
from llm.sft import SFTConfig, sft_train

args = setup("Lab 19: GRPO with verifiable rewards")
STEPS = 200 if args.quick else 300          # GRPOConfig's default is 300
SFT_MORE = 500 if args.quick else 1500      # extra SFT steps for the control in (d)
ABL_STEPS = 120
MAX_NEW = 24                                # a 3-digit answer spelled digit by digit is ~16 tokens
N_SAMPLED = 100                             # held-out prompts for sampled accuracy, pass@N, voting
torch.manual_seed(args.seed)

# ----------------------------------------------------------------- (a) the start
section("(a) the start: a student whose 500 labels are used up")
student, tok = get_add_sft("student")
student.eval()
pad_id, end_id = tok.special_tokens["<|pad|>"], tok.special_tokens[chat.END]
LABELS = tasks.make_examples(500, seed=1, tasks=["add"], split="train")     # exactly the student's SFT data
RL_PROMPTS = tasks.make_examples(2000, seed=7, tasks=["add"], split="train")  # prompts only: answers never used
TEST = tasks.make_examples(200, seed=2, tasks=["add"], split="test")          # never seen by any training step
REWARD = lambda e, text, ids: tasks.strict_verify(e, text) + 0.1 * tasks.format_reward(e, text)
print(f"   model: {student.num_params():,} params (nano); example prompt {TEST[0].prompt!r} -> {TEST[0].answer!r}")
print(f"   RL prompts: {len(RL_PROMPTS)} train-split sums (answers unused), "
      f"{len({e.prompt for e in RL_PROMPTS} & {e.prompt for e in LABELS})} of them among the 500 labels; "
      f"test-split sums in any training set: {sum(tasks.in_test_split(e.meta['a'], e.meta['b']) for e in RL_PROMPTS + LABELS)}")


def greedy_eval(model: TinyLM, label: str, examples=TEST):
    res = eval_tasks(model, tok, examples, max_new_tokens=MAX_NEW)
    lo, hi = bootstrap_ci(res.correct)
    print(f"   greedy accuracy [{label}]: {res.accuracy:.3f}  95% CI [{lo:.2f}, {hi:.2f}]  (n={len(examples)})")
    return res.accuracy, (lo, hi)


@torch.no_grad()
def sample_answers(model: TinyLM, examples, n: int = 16, seed: int = 100) -> list[list[str]]:
    """n answers per prompt at temperature 1 (the same rollout primitive GRPO uses)."""
    out = []
    for i, ex in enumerate(examples):
        prompt_ids = chat.encode_chat(tok, ex.messages(with_answer=False))
        ids = sample_group(model, prompt_ids, n, MAX_NEW, temperature=1.0, stop_ids=[end_id], pad_id=pad_id, seed=seed + i)
        out.append([tok.decode(rl.split_completion(r, len(prompt_ids), pad_id, end_id)) for r in ids.tolist()])
    return out


def sampled_stats(examples, answers) -> tuple[float, float]:
    """(mean accuracy of single samples, pass@8 = fraction of prompts with a correct answer among the first 8)."""
    ok = np.array([[tasks.verify(ex, a) for a in ans] for ex, ans in zip(examples, answers)])
    return float(ok.mean()), float(ok[:, :8].max(1).mean())


acc_train, _ = greedy_eval(student, "the 500 labelled training sums, first 200", LABELS[:200])
acc0, ci0 = greedy_eval(student, "held-out sums, start")
ttc_set = TEST[:N_SAMPLED]
t0 = time.perf_counter()
samples_before = sample_answers(student, ttc_set)
s_before, p8_before = sampled_stats(ttc_set, samples_before)
print(f"   at T=1 on {N_SAMPLED} held-out prompts: sample accuracy {s_before:.3f}, pass@8 {p8_before:.2f}   [{time.perf_counter() - t0:.0f}s]")
check(acc_train > acc0 + 0.3, "the student has memorised its labels: training-sum accuracy is far above held-out accuracy")

# ---------------------------------------------------------------- (b) the pieces
section("(b) the pieces: verifiable reward, one rollout group, group-relative advantages")
ex = RL_PROMPTS[0]
a, b, s = ex.meta["a"], ex.meta["b"], ex.meta["answer"]
cands = [ex.answer, f"{tasks.spell(a)} + {tasks.spell(b)} = {tasks.spell(s + 1)}",
         f"{tasks.spell(a + 1)} + {tasks.spell(b)} = {tasks.spell(s)}",
         f"the answer is {tasks.spell(s)}", "kite kite"]
print(f"   prompt {ex.prompt!r}; reward = strict_verify + 0.1 x format   (lenient verify shown for comparison)")
for c in cands:
    print(f"   {c!r:30} reward {REWARD(ex, c, [0]):.1f}   (strict {tasks.strict_verify(ex, c):.0f}, lenient verify {tasks.verify(ex, c):.0f}, format {tasks.format_reward(ex, c):.0f})")
cfg = rl.GRPOConfig(steps=STEPS, seed=args.seed, log_every=max(1, STEPS // 8))
for i, ex in enumerate(RL_PROMPTS):          # the first prompt whose group carries a signal
    ro = rl.rollout_group(student, tok, ex, cfg, reward_fn=REWARD, seed=args.seed + i)
    if ro.rewards.max() - ro.rewards.min() > 1e-6:   # not .std() > 0: float rounding makes that true for equal rewards
        break
    a0 = rl.grpo_advantages(ro.rewards)[0].item()
    print(f"   group {i}: {ex.prompt!r}, all {cfg.group_size} rewards = {ro.rewards[0]:.1f} -> no signal, the group is skipped"
          + (f" (grpo_advantages gives {a0:+.4f}, not 0: float rounding divided by std + 1e-6)" if a0 != 0 else ""))
adv = rl.grpo_advantages(ro.rewards)
print(f"   group {i}: {ex.prompt!r} (answer {tasks.spell(ex.meta['answer'])}), G={cfg.group_size} rollouts at T={cfg.temperature}, "
      f"ids {tuple(ro.ids.shape)}, mask {tuple(ro.mask.shape)}, prompt_len {ro.prompt_len}")
groups = collections.OrderedDict()
for c, r, A in zip(ro.completions, ro.rewards.tolist(), adv.tolist()):
    groups.setdefault(c, [0, r, A])[0] += 1
for c, (n, r, A) in sorted(groups.items(), key=lambda kv: -kv[1][1]):
    print(f"      {n:2d} x {c!r:26} reward {r:.1f}  advantage {A:+.2f}")
print(f"   mean {ro.rewards.mean():.3f}, std {ro.rewards.std(unbiased=False):.3f}; advantages sum to {adv.sum():+.1e}; "
      f"Dr. GRPO (no std) would give {sorted({round(x, 2) for x in rl.grpo_advantages(ro.rewards, normalize_std=False).tolist()}, reverse=True)}")
check(abs(adv.sum().item()) < 1e-4, "group-relative advantages sum to zero")

# ------------------------------------------------------------------ (c) GRPO run
section(f"(c) GRPO: {STEPS} steps x {cfg.prompts_per_step} prompts x G={cfg.group_size} = {STEPS * cfg.prompts_per_step * cfg.group_size:,} samples, "
        f"lr {cfg.lr}, clip {cfg.clip_eps_low}/{cfg.clip_eps_high}, ppo_epochs {cfg.ppo_epochs}, dynamic sampling, token-level loss, no KL")
policy = copy.deepcopy(student)
t0 = time.perf_counter()
hist = rl.grpo_train(policy, tok, RL_PROMPTS, cfg, reward_fn=REWARD, verbose=True)
grpo_wall = time.perf_counter() - t0
print(f"   {STEPS} steps in {grpo_wall:.0f}s ({grpo_wall / STEPS:.2f}s/step, of which rollouts {np.mean([h['t_rollout'] for h in hist]):.2f}s)")
k = STEPS // 5
r_first, r_last = np.mean([h["reward"] for h in hist[:k]]), np.mean([h["reward"] for h in hist[-k:]])
H_first, H_last = np.nanmean([h["entropy"] for h in hist[:k]]), np.nanmean([h["entropy"] for h in hist[-k:]])
sk_first, sk_last = np.mean([h["skipped_frac"] for h in hist[:k]]), np.mean([h["skipped_frac"] for h in hist[-k:]])
print(f"   first {k} steps -> last {k}: reward {r_first:.3f} -> {r_last:.3f} | sample acc {np.mean([h['accuracy'] for h in hist[:k]]):.2f} -> "
      f"{np.mean([h['accuracy'] for h in hist[-k:]]):.2f} | entropy {H_first:.3f} -> {H_last:.3f} | groups skipped {sk_first:.2f} -> {sk_last:.2f} | "
      f"resp len {np.mean([h['resp_len'] for h in hist[:k]]):.1f} -> {np.mean([h['resp_len'] for h in hist[-k:]]):.1f}")
check(r_last > r_first, "the training reward rose over the run")
check(all(h["clip_frac"] == 0 for h in hist), "with ppo_epochs=1 every ratio is exactly 1, so the clip never fires (by construction)")
check(all(np.isfinite(h["loss"]) for h in hist), "every step produced a finite loss")

# ------------------------------------------- (d) before vs after, and the SFT control
section(f"(d) held-out accuracy before vs after, and the control: {SFT_MORE} more SFT steps on the same 500 labels")
acc1, ci1 = greedy_eval(policy, "after GRPO")
samples_after = sample_answers(policy, ttc_set)
s_after, p8_after = sampled_stats(ttc_set, samples_after)
acc_train1 = eval_tasks(policy, tok, LABELS[:200], max_new_tokens=MAX_NEW).accuracy
sft_more = copy.deepcopy(student)
train_tokens, _ = get_tokens(tok)
t0 = time.perf_counter()
sft_train(sft_more, tok, LABELS, SFTConfig(steps=SFT_MORE, lr=1e-3, warmup_steps=20, log_every=10 ** 9, eval_every=10 ** 9,
                                           max_len=sft_more.cfg.max_seq_len, replay_weight=0.5),
          verbose=False, replay_tokens=train_tokens)
sft_wall = time.perf_counter() - t0
acc_sft, ci_sft = greedy_eval(sft_more, f"start + {SFT_MORE} more SFT steps ({sft_wall:.0f}s)")
print(f"\n   {'held-out, n=200/100':<28} {'greedy':>7} {'95% CI':>13} {'sample acc':>11} {'pass@8':>7}")
print(f"   {'start (500-label SFT)':<28} {acc0:>7.3f} [{ci0[0]:.2f}, {ci0[1]:.2f}] {s_before:>11.3f} {p8_before:>7.2f}")
print(f"   {f'+ {SFT_MORE} SFT steps, same labels':<28} {acc_sft:>7.3f} [{ci_sft[0]:.2f}, {ci_sft[1]:.2f}] {'':>11} {'':>7}")
print(f"   {f'+ {STEPS} GRPO steps, no labels':<28} {acc1:>7.3f} [{ci1[0]:.2f}, {ci1[1]:.2f}] {s_after:>11.3f} {p8_after:>7.2f}")
print(f"   training-label accuracy after GRPO: {acc_train1:.2f} (was {acc_train:.2f})")
print(f"   greedy {acc0:.3f} -> {acc1:.3f}: {'the 95% CIs do not overlap' if ci1[0] > ci0[1] else 'the 95% CIs overlap; a paired comparison is needed'}")
print(f"   gain at pass@1 (greedy) {acc1 - acc0:+.3f} vs at pass@8 {p8_after - p8_before:+.2f}: "
      f"{'mostly sharpening' if (p8_after - p8_before) < (acc1 - acc0) else 'pass@8 rose as much as pass@1'}")
check(acc1 > acc0, "GRPO raised held-out greedy accuracy above the start")
check(acc1 > acc_sft, "GRPO on unlabelled prompts beat more SFT on the same labels")
if args.full:
    check(acc1 >= acc0 + 0.08, "the full run's gain is at least 8 points on 200 held-out sums")

# ----------------------------------------------------- (e) test-time compute
section("(e) test-time compute: majority vote vs pass@N (an oracle verifier) vs N samples")


def majority(answers: list[str], task: str) -> str:
    votes = collections.Counter(tasks.extract_answer(task, a) for a in answers)
    votes.pop(None, None)
    return votes.most_common(1)[0][0] if votes else ""


def ttc_curve(examples, answers):
    rows = []
    for N in (1, 2, 4, 8, 16):
        maj = np.mean([float(majority(ans[:N], ex.task) == str(ex.meta["answer"])) for ex, ans in zip(examples, answers)])
        oracle = np.mean([max(tasks.verify(ex, a) for a in ans[:N]) for ex, ans in zip(examples, answers)])
        rows.append((N, maj, oracle))
    return rows


ttc_before, ttc_after = ttc_curve(ttc_set, samples_before), ttc_curve(ttc_set, samples_after)
print(f"   {'N':>3} | {'majority (before)':>17} {'majority (after)':>16} | {'pass@N (before)':>15} {'pass@N (after)':>14}")
for (N, mb, ob), (_, ma, oa) in zip(ttc_before, ttc_after):
    print(f"   {N:>3} | {mb:>17.2f} {ma:>16.2f} | {ob:>15.2f} {oa:>14.2f}")
check(all(ttc_after[i][2] <= ttc_after[i + 1][2] for i in range(4)), "pass@N never decreases with N (an oracle only gains from more samples)")
check(all(r[2] >= r[1] for r in ttc_before + ttc_after), "pass@N is an upper bound on majority voting")
print(f"   majority vote at N=16 vs one sample: before {ttc_before[-1][1]:.2f} vs {ttc_before[0][1]:.2f}, after {ttc_after[-1][1]:.2f} vs {ttc_after[0][1]:.2f}")

policy.save(run_path("grpo_nano.pt"), TOKENIZER_PATH,
            extra={"stage": "grpo", "parent": "sft_add_student.pt", "steps": STEPS, "task": "add", "heldout_greedy": acc1})
print(f"\n   saved {run_path('grpo_nano.pt')}")

# ------------------------------------------------------------------ (f) ablations
abl_results = []
if args.full:
    section(f"(f) ablations: {ABL_STEPS} steps each from the same start and seed, greedy accuracy on the 200 held-out sums")
    variants = [
        ("DAPO defaults", {}),
        ("sequence-level loss", {"token_level_loss": False}),
        ("no dynamic sampling", {"dynamic_sampling": False}),
        ("Dr. GRPO (no std norm)", {"normalize_std": False}),
        ("2 epochs, clip 0.2/0.28", {"ppo_epochs": 2}),
        ("2 epochs, symmetric 0.2/0.2", {"ppo_epochs": 2, "clip_eps_high": 0.2}),
        ("2 epochs, GSPO", {"ppo_epochs": 2, "sequence_ratio": True, "clip_eps_low": 3e-4, "clip_eps_high": 4e-4}),
    ]
    for name, over in variants:
        vcfg = rl.GRPOConfig(**{**cfg.__dict__, "steps": ABL_STEPS, "log_every": 10 ** 9, **over})
        m = copy.deepcopy(student)
        t0 = time.perf_counter()
        h = rl.grpo_train(m, tok, RL_PROMPTS, vcfg, reward_fn=REWARD, verbose=False)
        acc = eval_tasks(m, tok, TEST, max_new_tokens=MAX_NEW).accuracy
        q = ABL_STEPS // 5
        row = (name, np.mean([x["reward"] for x in h[:q]]), np.mean([x["reward"] for x in h[-q:]]), acc,
               np.mean([x["clip_frac"] for x in h]), np.nanmean([x["entropy"] for x in h[-q:]]), np.mean([x["skipped_frac"] for x in h]),
               np.mean([x["resp_len"] for x in h[-q:]]))
        abl_results.append(row)
        print(f"   {name:<28} reward {row[1]:.2f} -> {row[2]:.2f} | held-out greedy {acc:.3f} | clip {row[4]:.3f} | "
              f"H {row[5]:.3f} | skipped {row[6]:.2f} | len {row[7]:.1f} | {time.perf_counter() - t0:.0f}s")
    print(f"   start: {acc0:.3f}; a 200-item 95% CI is about +-0.07, so only gaps above ~0.1 between variants mean anything")
    check(all(np.isfinite(r[2]) for r in abl_results), "every variant trains without NaNs")

# ------------------------------------------------------------------- figures
fig, axes = plt().subplots(1, 4, figsize=(18, 3.8))
steps = [h["step"] for h in hist]
w = max(1, STEPS // 15)
smooth = lambda v: np.convolve(v, np.ones(w) / w, mode="valid")
ax = axes[0]
ax.plot(steps, [h["accuracy"] for h in hist], color="#2563eb", alpha=0.25)
ax.plot(steps[w - 1:], smooth([h["accuracy"] for h in hist]), color="#2563eb", lw=2, label=f"sample accuracy ({w}-step mean)")
ax.plot(steps[w - 1:], smooth([h["skipped_frac"] for h in hist]), color="#64748b", ls="--", label="groups skipped")
ax.set_xlabel("GRPO step"); ax.set_ylim(0, 1); ax.set_title("(c) training prompts (no labels)"); ax.legend(fontsize=7)
ax = axes[1]
ax.plot(steps[w - 1:], smooth(np.nan_to_num([h["entropy"] for h in hist])), color="#7c3aed", label="entropy (nats/token)")
ax.set_xlabel("GRPO step"); ax.set_title("(c) policy entropy at answer tokens"); ax.legend(fontsize=8)
ax = axes[2]
names = ["start", f"+{SFT_MORE} SFT", f"+{STEPS} GRPO"]
vals, cis = [acc0, acc_sft, acc1], [ci0, ci_sft, ci1]
ax.bar(range(3), vals, color=["#94a3b8", "#f59e0b", "#2563eb"],
       yerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]], capsize=4)
ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_ylim(0, 1); ax.set_title("(d) held-out greedy accuracy, 95% CI")
ax = axes[3]
Ns = [r[0] for r in ttc_after]
ax.plot(Ns, [r[1] for r in ttc_before], "o--", color="#94a3b8", label="majority, before RL")
ax.plot(Ns, [r[1] for r in ttc_after], "o-", color="#2563eb", label="majority, after RL")
ax.plot(Ns, [r[2] for r in ttc_before], "s--", color="#fbbf24", label="pass@N, before")
ax.plot(Ns, [r[2] for r in ttc_after], "s-", color="#f59e0b", label="pass@N, after")
ax.set_xscale("log", base=2); ax.set_xlabel("N samples"); ax.set_ylim(0, 1); ax.set_title("(e) test-time compute"); ax.legend(fontsize=7)
fig.tight_layout()
savefig(fig, "lab19_grpo.png")
if abl_results:
    fig, ax = plt().subplots(figsize=(10, 3.6))
    names = [r[0] for r in abl_results]
    ax.bar(range(len(names)), [r[3] for r in abl_results], color="#2563eb")
    ax.axhline(acc0, color="#94a3b8", ls="--", label=f"start ({acc0:.2f})")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8); ax.set_ylim(0, 1)
    ax.set_ylabel("held-out greedy accuracy"); ax.legend(fontsize=8)
    ax.set_title(f"(f) ablations, {ABL_STEPS} steps each; 95% CI about +-0.07")
    fig.tight_layout()
    savefig(fig, "lab19_ablations.png")
done()
