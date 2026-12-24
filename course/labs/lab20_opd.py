"""Lab 20: distillation: logit KD, rejection-sampling SFT, on-policy distillation, and GRPO.

Teacher: ``pipeline.get_add_sft("teacher")``, TinyLM-small after SFT on 4,000 labelled sums (~84% on
held-out sums). Students: ``get_add_sft("student")`` (nano, 500 labels, ~48%) and a weaker nano
student trained here on 300 labels (~22%; cached as runs/lab20_student300.pt). All training prompts
are UNLABELLED train-split sums; all accuracies are on held-out test-split sums.

(a) kd_logit_loss on one batch: forward KL between the student's and teacher's next-token distributions.
(b) One on-policy distillation step by hand: the student samples, the teacher scores every token,
    and we print the per-token advantage table of figures/20_opd.svg with real numbers.
(c) Dense reward (the 500-label student is right about half the time): offline distillation
    (teacher samples -> verifier -> SFT), on-policy distillation and GRPO at about 5,000 samples
    each. --full adds offline distillation with 4,800 teacher samples.
(d) Sparse reward (the 300-label student is mostly wrong): a census of the learning signal each
    method gets from the same samples; --full then runs OPD and GRPO at 25,600 samples each.

Run:  python3 labs/lab20_opd.py            (quick: ~3 min, plus ~2 min once for the 300-label student)
      python3 labs/lab20_opd.py --full     (~11 min)
"""
from _common import setup, check, banner, section, savefig, done, plt

import copy
import os
import time

import numpy as np
import torch

from llm import chat, rl, tasks
from llm.distill import OPDConfig, kd_logit_loss, offline_distill, opd_train
from llm.evals import bootstrap_ci, eval_tasks
from llm.generate import sample_group
from llm.model import TinyLM
from llm.pipeline import TOKENIZER_PATH, get_add_sft, get_base_model, get_tokens, run_path
from llm.rl import GRPOConfig, grpo_train, masked_mean, response_mask, split_completion, token_logprobs
from llm.sft import SFTConfig, build_sft_dataset, sft_train

args = setup("Lab 20: distillation and on-policy distillation")
MAX_NEW = 24
SMALL = dict(opd_steps=150, opd_prompts=8, grpo_steps=40)              # 150*8*4 = 4,800 vs 40*8*16 = 5,120 samples
LARGE = dict(opd_steps=400, opd_prompts=16, grpo_steps=200)            # 400*16*4 = 25,600 vs 200*8*16 = 25,600 samples
torch.manual_seed(args.seed)

POOL = tasks.make_examples(2000, seed=7, tasks=["add"], split="train")    # unlabelled prompts (answers unused by OPD)
TEST = tasks.make_examples(200, seed=2, tasks=["add"], split="test")      # held out from every training set
REWARD = lambda e, text, ids: tasks.strict_verify(e, text) + 0.1 * tasks.format_reward(e, text)


def evaluate(model: TinyLM, label: str, pass8: bool = True) -> dict:
    """Greedy accuracy on 200 held-out sums (with a 95% CI), and pass@8 on the first 100 at T=1."""
    res = eval_tasks(model, tok, TEST, max_new_tokens=MAX_NEW)
    lo, hi = bootstrap_ci(res.correct)
    out = {"greedy": res.accuracy, "ci": (lo, hi), "pass8": float("nan")}
    if pass8:
        hits = []
        with torch.no_grad():
            for i, ex in enumerate(TEST[:100]):
                p = chat.encode_chat(tok, ex.messages(with_answer=False))
                ids = sample_group(model, p, 8, MAX_NEW, temperature=1.0, stop_ids=[end_id], pad_id=pad_id, seed=500 + i)
                hits.append(max(tasks.verify(ex, tok.decode(split_completion(r, len(p), pad_id, end_id))) for r in ids.tolist()))
        out["pass8"] = float(np.mean(hits))
    print(f"   {label:<44} held-out greedy {res.accuracy:.3f} [{lo:.2f}, {hi:.2f}]   pass@8 {out['pass8']:.2f}")
    return out


# ------------------------------------------------------------------ models
section("models: a small teacher and two nano students")
teacher, tok = get_add_sft("teacher")
student, _ = get_add_sft("student")
pad_id, end_id = tok.special_tokens["<|pad|>"], tok.special_tokens[chat.END]
p300 = run_path("lab20_student300.pt")
if os.path.exists(p300):
    student300 = TinyLM.load(p300)
    print(f"   loaded {p300}")
else:
    print("   [one-time] training the 300-label student: base_nano + 1,500 SFT steps on 300 labelled sums, replay 0.5")
    student300, _ = get_base_model(quick=True, verbose=False)
    train_tokens, _ = get_tokens(tok)
    t0 = time.perf_counter()
    sft_train(student300, tok, tasks.make_examples(300, seed=1, tasks=["add"], split="train"),
              SFTConfig(steps=1500, lr=1e-3, warmup_steps=20, log_every=10 ** 9, eval_every=10 ** 9,
                        max_len=student300.cfg.max_seq_len, replay_weight=0.5), verbose=False, replay_tokens=train_tokens)
    student300.save(p300, TOKENIZER_PATH, extra={"stage": "sft", "n_labels": 300, "steps": 1500, "size": "nano"})
    print(f"   saved {p300} after {time.perf_counter() - t0:.0f}s")
for m in (teacher, student, student300):
    m.eval()
print(f"   teacher {teacher.num_params():,} params (small), students {student.num_params():,} params (nano)")
r_teacher = evaluate(teacher, "teacher (small, 4,000 labels)")
r_student = evaluate(student, "student (nano, 500 labels)")
r_s300 = evaluate(student300, "weak student (nano, 300 labels)")
check(r_teacher["greedy"] > r_student["greedy"] + 0.2, "the teacher is clearly better than the student on held-out sums")

# ------------------------------------------------------------------ (a) logit KD
section("(a) logit distillation: forward KL on one batch of dataset text")
batch = build_sft_dataset(tok, TEST[:8])
x, y, m = chat.collate(batch, pad_id)                              # x (8, T-1), y (8, T-1), m (8, T-1)
with torch.no_grad():
    t_logits, _ = teacher(x)                                       # (8, T-1, V)
    s_logits, _ = student(x)                                       # (8, T-1, V)
for temp in (1.0, 2.0, 4.0):
    print(f"   tau = {temp:.0f}: KL(teacher || student) on assistant tokens = {kd_logit_loss(s_logits, t_logits, m, temperature=temp).item():.3f} nats/token")
kd_self = kd_logit_loss(t_logits, t_logits, m).item()
print(f"   teacher vs itself: {kd_self:.6f}   |   over ALL positions (prompt included): {kd_logit_loss(s_logits, t_logits, torch.ones_like(m)).item():.3f}")
check(kd_self < 1e-5, "KL(teacher || teacher) is zero: the loss measures disagreement only")
check(kd_logit_loss(s_logits, t_logits, m).item() > 0.01, "the student disagrees with the teacher on answer tokens")

# ------------------------------------------------------------------ (b) one OPD step by hand
section("(b) one on-policy step by hand: the student samples, the teacher grades each token")
ex = next(e for e in TEST if eval_tasks(student, tok, [e], max_new_tokens=MAX_NEW).accuracy == 0
          and eval_tasks(teacher, tok, [e], max_new_tokens=MAX_NEW).accuracy == 1)
prompt_ids = chat.encode_chat(tok, ex.messages(with_answer=False))
ids = sample_group(student, prompt_ids, 4, MAX_NEW, temperature=1.0, stop_ids=[end_id], pad_id=pad_id, seed=args.seed)  # (4, T)
mask = response_mask(ids, len(prompt_ids), pad_id, end_id)                                                            # (4, T-1)
with torch.no_grad():
    logp_s = token_logprobs(student, ids)                          # (4, T-1)
    logp_t = token_logprobs(teacher, ids)                          # (4, T-1)
adv = logp_t - logp_s                                              # per-token advantage
comps = [tok.decode(split_completion(ids[g].tolist(), len(prompt_ids), pad_id, end_id)) for g in range(4)]
print(f"   prompt: {ex.prompt!r}   (answer {tasks.spell(ex.meta['answer'])}; the student gets it wrong greedily, the teacher right)")
for g, comp in enumerate(comps):
    print(f"   sample {g}: {comp!r:24s} {'correct' if tasks.verify(ex, comp) else 'wrong  '} | reverse KL {masked_mean(-adv[g:g + 1], mask[g:g + 1]).item():6.3f}")
g_show = next((g for g, c in enumerate(comps) if not tasks.verify(ex, c)), 0)
print(f"   per-token table for sample {g_show}:")
print(f"   {'token':>9s} {'log pi_s':>9s} {'log pi_t':>9s} {'A_t':>8s}")
for t in range(ids.shape[1] - 1):
    if mask[g_show, t] > 0:
        print(f"   {tok.token_str(ids[g_show, t + 1].item())!r:>9s} {logp_s[g_show, t]:9.3f} {logp_t[g_show, t]:9.3f} {adv[g_show, t]:8.3f}")
worst = adv[g_show][mask[g_show] > 0].min().item()
print(f"   most negative advantage in this sample: {worst:.2f}  (the token the teacher would not have written)")
check(worst < -1.0, "the teacher's per-token grade singles out at least one token of a wrong answer")

# ------------------------------------------------------------------ (c) and (d) the comparisons
results = []          # (regime, method, samples, eval dict, extra)


def run_opd(start: TinyLM, steps: int, prompts: int, label: str, regime: str):
    m = copy.deepcopy(start)
    cfg = OPDConfig(steps=steps, prompts_per_step=prompts, group_size=4, seed=args.seed, log_every=max(1, steps // 4))
    t0 = time.perf_counter()
    h = opd_train(m, teacher, tok, POOL, cfg, verbose=True)
    wall = time.perf_counter() - t0
    k = max(1, steps // 5)
    kl0, kl1 = np.mean([x["reverse_kl"] for x in h[:k]]), np.mean([x["reverse_kl"] for x in h[-k:]])
    print(f"   OPD {steps} x {prompts} x 4 = {steps * prompts * 4:,} student samples, {wall:.0f}s; reverse KL first {k} steps {kl0:.3f} -> last {k} {kl1:.3f}; "
          f"sample acc {np.mean([x['accuracy'] for x in h[:k]]):.2f} -> {np.mean([x['accuracy'] for x in h[-k:]]):.2f}")
    r = evaluate(m, label)
    results.append((regime, "on-policy distillation", steps * prompts * 4, r, f"rKL {kl0:.2f}->{kl1:.2f}, {wall:.0f}s"))
    return m, h, (kl0, kl1)


def run_grpo(start: TinyLM, steps: int, label: str, regime: str):
    m = copy.deepcopy(start)
    cfg = GRPOConfig(steps=steps, seed=args.seed, log_every=max(1, steps // 4))
    t0 = time.perf_counter()
    h = grpo_train(m, tok, POOL, cfg, reward_fn=REWARD, verbose=True)
    wall = time.perf_counter() - t0
    skipped = float(np.mean([x["skipped_frac"] for x in h]))
    all_wrong = float(np.mean([x["accuracy"] == 0 for x in h]))
    print(f"   GRPO {steps} x 8 x 16 = {steps * 128:,} samples, {wall:.0f}s; groups skipped (all rewards equal) {skipped:.2f}")
    r = evaluate(m, label)
    results.append((regime, "GRPO (strict verifier)", steps * 128, r, f"skipped {skipped:.2f}, {wall:.0f}s"))
    return m, h, skipped


section("(c) dense reward: from the 500-label student, ~5,000 samples per method")
s_off = copy.deepcopy(student)
torch.manual_seed(args.seed)                                       # offline_distill samples from the global RNG
t0 = time.perf_counter()
off = offline_distill(s_off, teacher, tok, POOL[:300], n_samples=4, sft_steps_n=150, max_new_tokens=MAX_NEW, lr=1e-4, verbose=False)
print(f"   offline: teacher wrote 300 x 4 = {off['n_total']} answers, the verifier kept {off['n_kept']} ({off['keep_rate']:.2f}); "
      f"150 SFT steps x 8 = 1,200 sequences; {time.perf_counter() - t0:.0f}s")
r_off = evaluate(s_off, "offline distillation (rejection-sampling SFT)")
results.append(("dense", "offline distillation", off["n_total"], r_off, f"kept {off['keep_rate']:.2f}"))
if args.full:
    s_off4 = copy.deepcopy(student)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    off4 = offline_distill(s_off4, teacher, tok, POOL[:1200], n_samples=4, sft_steps_n=600, max_new_tokens=MAX_NEW, lr=1e-4, verbose=False)
    t_off4 = time.perf_counter() - t0
    print(f"   offline, 4x the teacher samples: 1,200 x 4 = {off4['n_total']} answers, kept {off4['n_kept']} ({off4['keep_rate']:.2f}), "
          f"on {len({e.prompt for e in POOL[:1200]})} distinct new sums; 600 SFT steps; {t_off4:.0f}s")
    r_off4 = evaluate(s_off4, "offline distillation, 4,800 teacher samples")
    results.append(("dense", "offline distillation", off4["n_total"], r_off4, f"kept {off4['keep_rate']:.2f}, {t_off4:.0f}s"))
s_opd, h_opd, kl_dense = run_opd(student, SMALL["opd_steps"], SMALL["opd_prompts"], f"on-policy distillation, {SMALL['opd_steps']} steps", "dense")
s_grpo, h_grpo_dense, skip_dense = run_grpo(student, SMALL["grpo_steps"], f"GRPO, {SMALL['grpo_steps']} steps", "dense")
check(kl_dense[1] < kl_dense[0], "OPD lowered the student's reverse KL to the teacher")
check(results[-2][3]["greedy"] > r_student["greedy"], "on-policy distillation raised held-out accuracy above the 500-label start")
s_opd.save(run_path("lab20_student_opd.pt"), TOKENIZER_PATH,
           extra={"stage": "distilled", "recipe": "opd", "parent": "sft_add_student.pt", "teacher": "sft_add_teacher.pt",
                  "heldout_greedy": results[-2][3]["greedy"]})
print(f"   saved {run_path('lab20_student_opd.pt')}")


@torch.no_grad()
def signal_census(model: TinyLM, label: str, n_prompts: int = 32, G: int = 16) -> tuple[float, float]:
    """Sample G answers per prompt and count where each method gets a learning signal.

    GRPO: a group teaches only if its strict rewards are mixed (some right, some wrong).
    OPD: a wrong answer teaches if the teacher flags one of its tokens (A_t < -1 nat), right or not."""
    mixed, flagged, n_wrong, n_right = 0, 0, 0, 0
    for i, ex in enumerate(POOL[-n_prompts:]):
        p = chat.encode_chat(tok, ex.messages(with_answer=False))
        ids = sample_group(model, p, G, MAX_NEW, temperature=1.0, stop_ids=[end_id], pad_id=pad_id, seed=900 + i)
        r = [tasks.strict_verify(ex, tok.decode(split_completion(row, len(p), pad_id, end_id))) for row in ids.tolist()]
        mixed += 0 < sum(r) < G
        n_right += int(sum(r))
        A = token_logprobs(teacher, ids) - token_logprobs(model, ids)            # (G, T-1)
        mask = response_mask(ids, len(p), pad_id, end_id)
        for g in range(G):
            if r[g] == 0:
                n_wrong += 1
                flagged += int(A[g][mask[g] > 0].min().item() < -1.0)
    print(f"   {label:<34} correct samples {n_right / (n_prompts * G):.2f} | GRPO: groups with mixed rewards {mixed}/{n_prompts} "
          f"| OPD: wrong answers with a flagged token {flagged}/{n_wrong}")
    return mixed / n_prompts, flagged / max(1, n_wrong)


section("(d) sparse reward: where does each method's learning signal come from?")
print(f"   16 samples on each of 32 unlabelled prompts, per student")
mixed_dense, _ = signal_census(student, "500-label student (dense)")
mixed_sparse, flag_sparse = signal_census(student300, "300-label student (sparse)")
check(mixed_sparse < mixed_dense, "the weaker student leaves GRPO fewer informative groups")
check(flag_sparse > 0.5, "the teacher flags a token in most of the weak student's wrong answers")
if args.full:
    n_sp = LARGE["opd_steps"] * LARGE["opd_prompts"] * 4
    section(f"(d, continued) sparse reward: OPD vs GRPO from the 300-label student, {n_sp:,} samples each")
    _, h_opd_sp, kl_sparse = run_opd(student300, LARGE["opd_steps"], LARGE["opd_prompts"], f"on-policy distillation, {LARGE['opd_steps']} steps", "sparse")
    r_opd_sp = results[-1][3]
    _, h_grpo_sp, skip_sparse = run_grpo(student300, LARGE["grpo_steps"], f"GRPO, {LARGE['grpo_steps']} steps", "sparse")
    r_grpo_sp = results[-1][3]
    print(f"   GRPO groups skipped: dense start ({SMALL['grpo_steps']} steps) {skip_dense:.2f} vs sparse start {skip_sparse:.2f}")
    check(r_opd_sp["greedy"] > r_grpo_sp["greedy"] + 0.03, "with a sparse reward, OPD beat GRPO at a matched number of samples")
    check(r_opd_sp["pass8"] > r_s300["pass8"], "OPD raised the weak student's pass@8 (new sums became reachable, not only sharper)")

# ------------------------------------------------------------------ summary
print(f"\n   {'regime':<7} {'method':<26} {'samples':>8} {'greedy':>7} {'95% CI':>13} {'pass@8':>7}   notes")
print(f"   {'':<7} {'teacher':<26} {'':>8} {r_teacher['greedy']:>7.3f} [{r_teacher['ci'][0]:.2f}, {r_teacher['ci'][1]:.2f}] {r_teacher['pass8']:>7.2f}")
for regime, start in (("dense", r_student), ("sparse", r_s300)):
    print(f"   {regime:<7} {'start':<26} {'':>8} {start['greedy']:>7.3f} [{start['ci'][0]:.2f}, {start['ci'][1]:.2f}] {start['pass8']:>7.2f}")
    for reg, meth, n, r, note in results:
        if reg == regime:
            print(f"   {reg:<7} {meth:<26} {n:>8,} {r['greedy']:>7.3f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] {r['pass8']:>7.2f}   {note}")

# ------------------------------------------------------------------ figure
fig, axes = plt().subplots(1, 3, figsize=(16, 4))
w = 10
smooth = lambda v: np.convolve(v, np.ones(w) / w, mode="valid")
ax = axes[0]
ax.plot(smooth([x["reverse_kl"] for x in h_opd]), color="#2563eb", label="dense start (500 labels)")
if args.full:
    ax.plot(smooth([x["reverse_kl"] for x in h_opd_sp]), color="#dc2626", label="sparse start (300 labels)")
ax.set_xlabel("OPD step"); ax.set_ylabel(f"reverse KL, nats/token ({w}-step mean)"); ax.set_title("student -> teacher reverse KL"); ax.legend(fontsize=8)
ax = axes[1]
if args.full:
    ax.plot(smooth([x["skipped_frac"] for x in h_grpo_sp]), color="#dc2626", label="sparse start")
ax.plot(smooth([x["skipped_frac"] for x in h_grpo_dense]), color="#2563eb", label="dense start")
ax.set_xlabel("GRPO step"); ax.set_ylim(0, 1); ax.set_ylabel("fraction of groups skipped"); ax.set_title("GRPO groups with no signal"); ax.legend(fontsize=8)
ax = axes[2]
labels = [f"{reg}\n{meth.split(' (')[0].replace('on-policy distillation', 'OPD').replace('offline distillation', 'offline')}\n{n:,}"
          for reg, meth, n, r, note in results]
vals = [r["greedy"] for *_, r, note in results]
ax.bar(range(len(vals)), vals, color=["#2563eb" if reg == "dense" else "#dc2626" for reg, *_ in results])
ax.axhline(r_student["greedy"], color="#2563eb", ls="--", lw=1, label="dense start")
ax.axhline(r_s300["greedy"], color="#dc2626", ls="--", lw=1, label="sparse start")
ax.axhline(r_teacher["greedy"], color="#16a34a", ls=":", lw=1, label="teacher")
ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7); ax.set_ylim(0, 1)
ax.set_ylabel("held-out greedy accuracy"); ax.set_title("after each method (samples under the name)"); ax.legend(fontsize=7)
fig.tight_layout()
savefig(fig, "lab20_opd.png")
done()
