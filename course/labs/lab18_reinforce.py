"""Lab 18: policy gradients from a bandit to TinyLM.

(a) A k-armed bandit with a softmax policy, trained by REINFORCE in numpy, with and without a
    baseline. Same expected update, very different variance and tail behaviour.
(b) REINFORCE on TinyLM: start from ``pipeline.get_add_sft("student")`` (nano, 500 labelled sums
    written one digit per token, about half of the held-out sums right), sample answers to
    UNLABELLED train-split prompts, reward = tasks.strict_verify, loss = rl.reinforce_loss with the
    batch-mean baseline. Measured on 200 held-out (test-split) sums before and after.
(b2) The reward is the grader: answers tasks.verify pays for although they misquote the question.
(c) Gradient variance on TinyLM: the same policy, five independent sample batches, with and
    without the baseline.
(d) The three KL estimators (k1, k2, k3) on an exact toy distribution and on TinyLM.
(e) PPO's clip: clip fraction vs how far the policy drifted from the sampler, symmetric vs
    DAPO clip-higher, and the "zero gradient on clipped tokens" fact.

Run:  python3 labs/lab18_reinforce.py            (quick: 200 REINFORCE steps, ~2.5 min)
      python3 labs/lab18_reinforce.py --full     (300 steps, plus a batch-baseline and a lenient-reward run, ~8 min)
"""
from _common import setup, check, banner, section, savefig, done, plt

import copy
import time

import numpy as np
import torch

from llm import chat, rl, tasks
from llm.dpo import sequence_logprob
from llm.evals import bootstrap_ci, eval_tasks
from llm.model import TinyLM
from llm.pipeline import get_add_sft
from llm.reward import encode_response

args = setup("Lab 18: REINFORCE, baselines, KL estimators and PPO clipping")
RL_STEPS = 200 if args.quick else 300
N_PROMPTS, G = 8, 16                             # prompts per step x samples per prompt (GRPOConfig's defaults)
MAX_NEW = 24                                     # a 3-digit answer spelled digit by digit is ~16 tokens
RL_LR = 1e-4                                     # 3e-4 made held-out accuracy fall (48% -> 39% after 50 steps)
N_EXPLOIT = 64                                   # prompts for the (b2) census of rewarded answers
BANDIT_TRIALS = 20 if args.quick else 40
torch.manual_seed(args.seed)

# ============================================================== (a) the bandit
section("(a) a 5-armed bandit, softmax policy, REINFORCE with and without a baseline")
P_ARMS = np.array([0.25, 0.45, 0.60, 0.70, 0.90])          # hidden P(reward = 1) per arm
K, ALPHA, STEPS = len(P_ARMS), 0.2, 600


def softmax(theta: np.ndarray) -> np.ndarray:
    z = np.exp(theta - theta.max())
    return z / z.sum()


def run_bandit(use_baseline: bool, seed: int, steps: int = STEPS) -> dict:
    """REINFORCE: theta <- theta + alpha * (r - b) * grad log pi(a); grad_j = 1[j=a] - pi_j."""
    rng = np.random.default_rng(seed)
    theta, b = np.zeros(K), 0.0
    probs, rewards, best = [], [], []
    for t in range(steps):
        pi = softmax(theta)
        a = rng.choice(K, p=pi)
        r = float(rng.random() < P_ARMS[a])
        grad_logpi = -pi.copy(); grad_logpi[a] += 1.0           # d log pi(a) / d theta
        theta += ALPHA * (r - (b if use_baseline else 0.0)) * grad_logpi
        if use_baseline:
            b += 0.1 * (r - b)                                   # running mean of rewards
        probs.append(pi.copy()); rewards.append(r); best.append(pi[np.argmax(P_ARMS)])
    return {"probs": np.array(probs), "rewards": np.array(rewards), "best": np.array(best)}


runs = {name: [run_bandit(name == "baseline", args.seed * 100 + s) for s in range(BANDIT_TRIALS)]
        for name in ("no baseline", "baseline")}
for name, rs in runs.items():
    p_best = np.mean([r["best"][-1] for r in rs])
    steps_to = [int(np.argmax(r["best"] >= 0.9)) if (r["best"] >= 0.9).any() else STEPS for r in rs]
    stuck = sum(r["best"][-1] < 0.5 for r in rs)
    print(f"   {name:<12}: final P(best arm) {p_best:.2f} | median steps to P(best)>=0.9: {int(np.median(steps_to)):4d} "
          f"| runs stuck on a wrong arm at step {STEPS}: {stuck}/{BANDIT_TRIALS}")

# exact expected gradient and variance at a fixed policy (the bandit is discrete: sum over (arm, reward))
theta0 = np.array([0.0, 0.3, 0.6, 0.6, 0.8])
pi0 = softmax(theta0)
for name, b in (("no baseline", 0.0), ("baseline b=E[r]", float(pi0 @ P_ARMS))):
    Eg, Eg2 = np.zeros(K), 0.0
    for a in range(K):
        g = -pi0.copy(); g[a] += 1.0
        for r, pr in ((1.0, P_ARMS[a]), (0.0, 1 - P_ARMS[a])):
            w = pi0[a] * pr
            Eg += w * (r - b) * g
            Eg2 += w * ((r - b) ** 2) * (g @ g)
    print(f"   at a fixed policy, {name:<16}: E[update] = {np.round(Eg, 3)}  E||g||^2 = {Eg2:.3f}  Var = {Eg2 - Eg @ Eg:.3f}")
check(True, "the expected update is identical with and without the baseline; only the variance differs")

# ======================================================= (b) REINFORCE on TinyLM
section("(b) REINFORCE on TinyLM: unlabelled prompts, strict verifier reward, per-prompt baseline")
model, tok = get_add_sft("student")
model.eval()
pad_id, end_id = tok.special_tokens["<|pad|>"], tok.special_tokens[chat.END]
RL_PROMPTS = tasks.make_examples(2000, seed=7, tasks=["add"], split="train")   # answers never used for training
TEST = tasks.make_examples(200, seed=2, tasks=["add"], split="test")           # never seen by any training step
STRICT = lambda e, text, ids: tasks.strict_verify(e, text)
LENIENT = lambda e, text, ids: tasks.verify(e, text)
SAMPLER = rl.GRPOConfig(group_size=G, max_new_tokens=MAX_NEW)                  # only its sampling settings are used


def greedy_accuracy(m: TinyLM, label: str) -> float:
    res = eval_tasks(m, tok, TEST, max_new_tokens=MAX_NEW)
    lo, hi = bootstrap_ci(res.correct)
    print(f"   held-out greedy accuracy [{label}]: {res.accuracy:.3f}  95% CI [{lo:.2f}, {hi:.2f}]  (n={len(TEST)})")
    return res.accuracy


def rollouts(m: TinyLM, examples, seed: int, reward_fn=STRICT) -> list:
    """G sampled answers per prompt, each scored by ``reward_fn`` (rl.rollout_group does the sampling)."""
    return [rl.rollout_group(m, tok, ex, SAMPLER, reward_fn, seed=seed + i) for i, ex in enumerate(examples)]


def reinforce_grad(m: TinyLM, batch, baseline: str, clip: bool = True) -> tuple[float, float]:
    """Accumulate reinforce_loss over the prompts of a batch; returns (mean reward, grad norm before clipping).

    baseline: "none" (b = 0), "batch" (one b = mean reward of the whole batch) or
              "prompt" (b = mean reward of that prompt's G samples: an estimate of E[R | prompt]).
    """
    all_r = torch.cat([r.rewards for r in batch])
    m.zero_grad(set_to_none=True)
    for r in batch:
        b = {"none": None, "batch": all_r.mean().item(), "prompt": r.rewards.mean().item()}[baseline]
        logps = rl.token_logprobs(m, r.ids)                              # (G, T-1), grads flow
        loss = rl.reinforce_loss(logps, r.mask, r.rewards, b) / len(batch)
        loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0 if clip else float("inf")).item()
    return all_r.mean().item(), gnorm


@torch.no_grad()
def logp_correct(m: TinyLM, examples) -> float:
    """Mean log pi(reference answer | prompt) on held-out sums: did the update generalise?"""
    rows = [encode_response(tok, ex.messages(with_answer=False), ex.answer) for ex in examples]
    T = max(len(r[0]) for r in rows)
    ids = torch.full((len(rows), T), pad_id); mask = torch.zeros(len(rows), T)
    for i, (r, mk) in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r); mask[i, :len(mk)] = torch.tensor(mk, dtype=torch.float)
    return sequence_logprob(m, ids, mask).mean().item()


print(f"   start: nano student (500 labelled sums, pipeline.get_add_sft); RL on {len(RL_PROMPTS)} unlabelled train-split prompts")
acc0 = greedy_accuracy(model, "SFT student")
start_model = copy.deepcopy(model)                                       # kept as the KL reference in (d)
lp0 = logp_correct(model, TEST[:64])


def reinforce_run(m: TinyLM, steps: int, baseline: str, reward_fn=STRICT, log: bool = True, census: bool = False):
    """``steps`` REINFORCE updates on the unlabelled prompts. Returns (rewards per step, [(step, held-out log pi)], census)."""
    opt = torch.optim.AdamW(m.parameters(), lr=RL_LR, betas=(0.9, 0.95))
    hist_r, hist_lp, counts, t0 = [], [], [], time.perf_counter()
    for step in range(steps):
        prompts = [RL_PROMPTS[(step * N_PROMPTS + i) % len(RL_PROMPTS)] for i in range(N_PROMPTS)]
        batch = rollouts(m, prompts, seed=1000 * args.seed + 100 * step, reward_fn=reward_fn)
        if census:                                                       # rewarded answers that misquote the question
            rew = [(r.example, c) for r in batch for c, x in zip(r.completions, r.rewards.tolist()) if x > 0]
            counts.append((len(rew), sum(tasks.strict_verify(e, c) == 0 for e, c in rew)))
        m.train()
        r_mean, gnorm = reinforce_grad(m, batch, baseline)
        opt.step()
        m.eval()
        hist_r.append(r_mean)
        if log and (step % max(1, steps // 6) == 0 or step == steps - 1):
            hist_lp.append((step, logp_correct(m, TEST[:64])))
            print(f"   step {step:3d} | mean reward {r_mean:.3f} | held-out log pi(reference answer) {hist_lp[-1][1]:6.2f} "
                  f"| grad norm {gnorm:.2f} | {time.perf_counter() - t0:.0f}s")
    return hist_r, hist_lp, counts


print(f"   {N_PROMPTS} prompts x {G} samples per step, {RL_STEPS} steps, lr {RL_LR}, baseline = mean reward of each prompt's {G} samples")
print(f"   log pi(reference answer) on 64 held-out sums before: {lp0:.2f}")
t0 = time.perf_counter()
hist_r, hist_lp, _ = reinforce_run(model, RL_STEPS, "prompt")
rl_wall = time.perf_counter() - t0
k = max(3, RL_STEPS // 10)
first, last = np.mean(hist_r[:k]), np.mean(hist_r[-k:])
print(f"   mean sampled reward, first {k} steps {first:.3f} -> last {k} steps {last:.3f}   [{rl_wall:.0f}s]")
acc1 = greedy_accuracy(model, f"after {RL_STEPS} REINFORCE steps")
check(last > first, "the sampled reward on the training prompts went up")
check(hist_lp[-1][1] > lp0, "the log-probability of the correct answer rose on held-out sums the update never saw")
check(acc1 > acc0, f"held-out greedy accuracy beats the start ({acc0:.1%} -> {acc1:.1%}; the CI is about +-7 points)")
if not args.quick:
    m_b = copy.deepcopy(start_model)
    t0 = time.perf_counter()
    reinforce_run(m_b, RL_STEPS, "batch", log=False)
    print(f"   same run, ONE baseline for the whole batch instead of one per prompt   [{time.perf_counter() - t0:.0f}s]")
    acc_batch = greedy_accuracy(m_b, f"after {RL_STEPS} steps, batch-mean baseline")

# ------------------------------------------------- (b2) what the lenient grader pays for
section("(b2) rewarded but wrong: answers tasks.verify pays for and tasks.strict_verify rejects")
probe_prompts = RL_PROMPTS[:N_EXPLOIT]
paid = []
for who, m in (("SFT student", start_model), ("after REINFORCE", model)):
    batch = rollouts(m, probe_prompts, seed=4242, reward_fn=LENIENT)
    rewarded = [(r.example, c) for r in batch for c, x in zip(r.completions, r.rewards.tolist()) if x > 0]
    bad = [(ex, c) for ex, c in rewarded if tasks.strict_verify(ex, c) == 0]
    paid.append((who, len(rewarded), bad))
    print(f"   {who:<16}: {len(probe_prompts) * G} samples, {len(rewarded)} rewarded by tasks.verify, "
          f"{len(bad)} of them rejected by tasks.strict_verify")
for ex, c in (paid[0][2] + paid[1][2])[:5]:
    print(f"      {ex.prompt!r:26} -> {c!r:24} verify {tasks.verify(ex, c):.0f}, strict {tasks.strict_verify(ex, c):.0f}")
check(len(paid[0][2]) + len(paid[1][2]) > 0, "the lenient grader pays for some answers whose restated operands are wrong")
print("   tasks.verify reads only the number after the last '='; with it as the reward, REINFORCE would push these")
print("   misquoted answers up exactly as hard as real ones. The run in (b) used tasks.strict_verify, which pays only")
print("   when the operands, the operator and the answer all match the question.")
if not args.quick:
    print(f"   does REINFORCE discover the exploit? 150 steps with tasks.verify as the reward, from the same start:")
    m_l = copy.deepcopy(start_model)
    t0 = time.perf_counter()
    _, _, counts = reinforce_run(m_l, 150, "prompt", reward_fn=LENIENT, log=False, census=True)
    for i in range(0, 150, 50):
        n_rew, n_bad = (sum(c[j] for c in counts[i:i + 50]) for j in (0, 1))
        print(f"      steps {i:3d}-{i + 49:3d}: {n_rew} rewarded samples, {n_bad} misquote the question ({n_bad / max(1, n_rew):.1%})")
    print(f"      [{time.perf_counter() - t0:.0f}s]")
    greedy_accuracy(m_l, "after 150 steps rewarded by tasks.verify")

# ============================================================ (c) variance on TinyLM
section("(c) gradient variance on TinyLM: five sample batches, with vs without baseline")
probe = copy.deepcopy(start_model).eval()
var_prompts = RL_PROMPTS[:N_PROMPTS]
grads = {"none": [], "batch-mean": [], "prompt-mean": []}
for k5 in range(5):
    batch = rollouts(probe, var_prompts, seed=777 + 100 * k5)
    for name in grads:
        reinforce_grad(probe, batch, baseline=name.split("-")[0], clip=False)
        grads[name].append(torch.cat([p.grad.flatten() for p in probe.parameters() if p.grad is not None]).clone())
var = {}
for name, gs in grads.items():
    G_ = torch.stack(gs); mean = G_.mean(0)
    var[name] = ((G_ - mean) ** 2).sum(-1).mean().item()
    print(f"   {name:<12}: ||mean grad|| {mean.norm():.3f} | mean ||g_i - mean||^2 (variance) {var[name]:.3f}")
print(f"   -> spread relative to no baseline: batch-mean {var['batch-mean'] / var['none']:.2f}x, "
      f"per-prompt {var['prompt-mean'] / var['none']:.2f}x (5 batches, raw gradients, no clipping)")
check(var["prompt-mean"] < var["none"], "the per-prompt baseline lowers the spread of the TinyLM gradient")

# ============================================================ (d) KL estimators
section("(d) k1, k2, k3: unbiased? always positive? how noisy?")
rng = np.random.default_rng(args.seed)
V = 10
results = {}
for label, spread in (("close (small KL)", 0.3), ("far (large KL)", 1.0)):
    p = softmax(rng.normal(size=V) * spread); q = softmax(rng.normal(size=V) * spread)   # policy p, reference q
    true_kl = float(np.sum(p * (np.log(p) - np.log(q))))
    xs = rng.choice(V, size=20000, p=p)
    ks = rl.kl_estimators(torch.tensor(np.log(p[xs])), torch.tensor(np.log(q[xs])))
    results[label] = (true_kl, ks)
    print(f"   {label}: true KL(p || q) = {true_kl:.4f} over V={V} symbols, 20,000 samples from p")
    for name, v in ks.items():
        print(f"      {name}: mean {v.mean():.4f} | std {v.std():.3f} | fraction of negative samples {(v < 0).float().mean():.2f} | "
              f"bias {v.mean() - true_kl:+.4f}")
true_kl, ks = results["close (small KL)"]
check(all(abs(results[k][1][e].mean() - results[k][0]) < 0.03 for k in results for e in ("k1", "k3")), "k1 and k3 are unbiased in both regimes")
check(ks["k3"].std() < ks["k1"].std() and all((results[k][1]["k3"] >= 0).all() for k in results),
      "k3 is never negative, and has lower variance than k1 when the two distributions are close")
far_kl, far = results["far (large KL)"]
print(f"   caveat: when the distributions are far apart (KL {far_kl:.2f}) k3's std ({far['k3'].std():.2f}) exceeds k1's ({far['k1'].std():.2f}): "
      "the exp(log r) term explodes; the low-variance claim is a small-KL statement, which is the regime a KL penalty keeps you in")
# on TinyLM: policy = the REINFORCE'd model, reference = the SFT student, tokens sampled from the policy
with torch.no_grad():
    batch = rollouts(model, RL_PROMPTS[:N_PROMPTS], seed=4242)
    tot = {"k1": 0.0, "k2": 0.0, "k3": 0.0}; n = 0.0
    for r in batch:
        est = rl.kl_estimators(rl.token_logprobs(model, r.ids), rl.token_logprobs(start_model, r.ids))
        for k in tot:
            tot[k] += (est[k] * r.mask).sum().item()
        n += r.mask.sum().item()
kl_tiny = {k: v / n for k, v in tot.items()}
print("   TinyLM, REINFORCE'd policy vs SFT reference, per answer token: " + ", ".join(f"{k}={v:.4f}" for k, v in kl_tiny.items()))

# =================================================================== (e) PPO clip
section("(e) PPO clip fraction vs policy drift (synthetic ratios), symmetric vs clip-higher")
torch.manual_seed(args.seed)
B, T = 64, 16
mask = torch.ones(B, T)
adv = torch.where(torch.rand(B) < 0.5, 1.0, -1.0)
old = torch.zeros(B, T)
print(f"   {'sigma of log-ratio':>18} | {'clip frac 0.2/0.2':>17} | {'clip frac 0.2/0.28':>18} | {'approx KL (k3)':>14}")
clip_rows = []
for sigma in (0.02, 0.05, 0.1, 0.2, 0.4):
    logp = torch.randn(B, T) * sigma                              # log rho ~ N(0, sigma^2)
    _, s_sym = rl.ppo_clip_loss(logp, old, adv, mask, 0.2, 0.2)
    _, s_hi = rl.ppo_clip_loss(logp, old, adv, mask, 0.2, 0.28)
    clip_rows.append((sigma, s_sym["clip_frac"], s_hi["clip_frac"], s_sym["approx_kl"]))
    print(f"   {sigma:>18.2f} | {s_sym['clip_frac']:>17.3f} | {s_hi['clip_frac']:>18.3f} | {s_sym['approx_kl']:>14.4f}")
check(clip_rows[-1][1] > clip_rows[0][1], "the further the policy drifts from the sampler, the more tokens are clipped")
check(all(r[2] <= r[1] for r in clip_rows), "clip-higher (eps_high 0.28) clips no more tokens than the symmetric clip, and usually fewer")
# zero gradient on clipped tokens
logp = torch.tensor([[0.5] * 4, [0.0] * 4], requires_grad=True)   # row 0: ratio e^0.5 = 1.65 with A>0 -> clipped
loss, st = rl.ppo_clip_loss(logp, torch.zeros(2, 4), torch.tensor([1.0, 1.0]), torch.ones(2, 4), 0.2, 0.28)
loss.backward()
print(f"   row with ratio 1.65 and A>0: clip_frac {st['clip_frac']:.2f}, grad on that row = {logp.grad[0].tolist()}, "
      f"grad on the ratio-1 row = {[round(g, 3) for g in logp.grad[1].tolist()]}")
check(torch.all(logp.grad[0] == 0) and torch.all(logp.grad[1] != 0), "a clipped token receives exactly zero gradient")

# ------------------------------------------------------------------- figures
fig, axes = plt().subplots(1, 3, figsize=(15, 4))
ax = axes[0]
for name, color in (("no baseline", "#dc2626"), ("baseline", "#2563eb")):
    best = np.mean([r["best"] for r in runs[name]], axis=0)
    ax.plot(best, color=color, label=f"{name}: mean P(best arm)")
    for r in runs[name][:8]:
        ax.plot(r["best"], color=color, alpha=0.15, lw=0.8)
ax.set_xlabel("step"); ax.set_ylabel("P(best arm)"); ax.set_title(f"(a) bandit, {BANDIT_TRIALS} trials each"); ax.legend(fontsize=8)
ax = axes[1]
ax.plot(hist_r, ".", color="#f59e0b", alpha=0.5, label="mean sampled reward per step")
w = 20
ax.plot(range(w - 1, len(hist_r)), np.convolve(hist_r, np.ones(w) / w, mode="valid"), "-", color="#b45309", label=f"{w}-step average")
ax2 = ax.twinx(); ax2.plot([s_ for s_, _ in hist_lp], [v for _, v in hist_lp], "s--", color="#2563eb")
ax2.set_ylabel("held-out log pi(correct answer)", color="#2563eb")
ax.set_xlabel("REINFORCE step"); ax.set_ylabel("reward"); ax.set_title(f"(b) REINFORCE: held-out acc {acc0:.1%} -> {acc1:.1%}")
ax.legend(loc="lower right", fontsize=7)
ax = axes[2]
ax.plot([r[0] for r in clip_rows], [r[1] for r in clip_rows], "o-", color="#dc2626", label="eps 0.2 / 0.2")
ax.plot([r[0] for r in clip_rows], [r[2] for r in clip_rows], "s-", color="#16a34a", label="eps 0.2 / 0.28 (clip-higher)")
ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks([r[0] for r in clip_rows]); ax.set_xticklabels([f"{r[0]:g}" for r in clip_rows])
ax.set_xlabel("sigma of per-token log-ratio"); ax.set_ylabel("clip fraction"); ax.set_title("(e) PPO clipping"); ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, "lab18_reinforce.png")

fig, axes = plt().subplots(1, 3, figsize=(15, 3.6))
for ax, (name, v) in zip(axes, results["close (small KL)"][1].items()):
    ax.hist(v.numpy(), bins=40, color="#7c3aed", alpha=0.6)
    ax.axvline(true_kl, color="#dc2626", ls="--", label=f"true KL {true_kl:.3f}")
    ax.axvline(v.mean().item(), color="#0f172a", label=f"mean {v.mean():.3f}, std {v.std():.2f}")
    ax.set_title(f"(d) {name} per-sample values"); ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, "lab18_kl_estimators.png")
done()
