"""Lab 21: agentic RL — TinyLM learns to call a calculator tool, and to READ what it returns.

The environment is a calculator task: "What is 57 + 68?" (also - and *), a ``calc`` tool, reward 1.0
for a final answer that restates the question and gives the right result, +0.2 if the tool was called
with an expression that evaluates to that result.

(a) a multi-turn rollout on the untrained (base) model: it has no idea what a tool is.
(b) synthetic tool-use conversations (user -> tool_call -> tool_result -> answer) and the loss mask
    that keeps tool results out of the loss.
(c) what the tool-SFT data must cover: three runs with the same budget (1,500 traces, 1,000 steps) on
    additions with operands 0-40 (the old capstone data), additions 0-99, and mixed + - * over 0-99, all
    evaluated on held-out additions with operands 41-99, plus a "lying calculator" test of whether each
    model copies the tool's result or computes the answer itself. All three are cached
    (runs/lab21_tool_sft_addonly.pt, _add99.pt, runs/lab21_tool_sft.pt: ~3 min each, once); the mixed
    one is the warm-start for RL.
(d) multi-turn GRPO where RL has something to decide: a policy tool-SFT'd on traces of which 30% answer
    without the tool (cached as runs/lab21_tool_sft_direct30.pt) learns to call it every time.
(e) multi-turn GRPO on top of the always-calls-the-tool policy of (c): before/after, and the trained tokens
    of one trajectory decoded from its mask. Saved as runs/lab21_tool_grpo.pt (Chapter 24 serves it).
(f) "train with the prompt you serve with": the same policy evaluated under a different system prompt.

The system prompt is the one ``llm.agent.backends.TinyLMBackend`` builds (a short instruction plus a
compact tool listing), so the saved checkpoints work with Chapter 24's harness. A trace is ~185 Storyland
tokens, so the policy is the `small` TinyLM (256-token window), not `nano` (128).

Run:  python3 labs/lab21_agentic_rl.py            (quick)
      python3 labs/lab21_agentic_rl.py --full
"""
from _common import setup, check, banner, section, savefig, done, plt

import json
import os
import random
import re
import time

import torch

from llm import chat, rl, tasks
from llm.agent.backends import TinyLMBackend
from llm.agent.tools import Tool, ToolRegistry, safe_eval
from llm.model import TinyLM
from llm.pipeline import TOKENIZER_PATH, get_base_model, get_tokenizer, run_path
from llm.rl import CalculatorEnv, GRPOConfig, make_optimizer, multi_turn_grpo_step, multi_turn_rollout
from llm.sft import SFTConfig, sft_train

args = setup("Lab 21: agentic RL — learning to use (and read) a calculator tool")

SFT_TRACES, SFT_STEPS = 1500, 1000     # (c): the same tool-SFT budget for both datasets (each cached, ~3 min once)
DECIDE_STEPS = 8 if args.quick else 20    # (d) GRPO from the policy that sometimes skips the tool
GRPO_STEPS = 6 if args.quick else 40      # (e) GRPO from the policy that always calls it
N_TASKS, GROUP, MAX_NEW, MAX_TURNS = 4, 8, 64, 3
N_EVAL = 20 if args.quick else 60

# The system prompt the agent harness (Chapter 24) will actually send: build it with the backend's own
# function so that training and serving see byte-identical text.
CALC = Tool("calc", "Evaluate an arithmetic expression.",
            {"type": "object", "properties": {"expression": {"type": "string", "description": "e.g. '2 + 3'"}},
             "required": ["expression"]}, lambda expression: str(safe_eval(expression)))
REGISTRY = ToolRegistry([CALC])
SYSTEM = TinyLMBackend.to_chat_messages([], REGISTRY.schemas(), "Use the calc tool.")[0]["content"]
SHORT_SYSTEM = "Use the calc tool."   # the mismatched prompt used in (f)
EQ = re.compile(r"(-?\d+)\s*([-+*])\s*(-?\d+)\s*=\s*(-?\d+)")


def pick_pair(rng: random.Random, lo: int, hi: int, split: str) -> tuple[int, int]:
    """Operands in [lo, hi] from the train or test split (tasks.in_test_split: a fixed hash of the pair)."""
    while True:
        a, b = rng.randint(lo, hi), rng.randint(lo, hi)
        if tasks.in_test_split(a, b) == (split == "test"):
            return a, b


class ToolEnv(CalculatorEnv):
    """CalculatorEnv with + - *, the served system prompt, and a strict grader: the final answer must
    restate the question's operands and operator and give the right result."""
    system_prompt = SYSTEM

    def __init__(self, a: int, b: int, op: str = "+") -> None:
        self.a, self.b, self.op = a, b, op
        self.expr = f"{a} {op} {b}"
        self.answer = int(safe_eval(self.expr))
        self.tool_ok, self.tool_result, self.final = False, None, None
        self.example = tasks.TaskExample("calc", f"What is {self.expr}?", f"{self.expr} = {self.answer}", {"answer": self.answer})

    @classmethod
    def from_seed(cls, seed: int, split: str = "train") -> "ToolEnv":
        rng = random.Random(seed)
        op = rng.choice("+-*")
        return cls(*pick_pair(rng, 0, 99, split), op)

    def reset(self) -> str:
        self.tool_ok, self.tool_result, self.final = False, None, None
        return self.example.prompt

    def step(self, text: str):
        call = chat.parse_tool_call(text)
        if call is not None:
            if call.get("name") != "calc":
                return f"error: unknown tool {call.get('name')!r}", 0.0, False
            self.tool_result = self.calc(str(call.get("arguments", {}).get("expression", "")))
            self.tool_ok = self.tool_result == str(self.answer)
            return self.tool_result, 0.0, False
        m = EQ.search(text)
        right = m is not None and (int(m[1]), m[2], int(m[3]), int(m[4])) == (self.a, self.op, self.b, self.answer)
        self.final = m[4] if m else None
        return None, (1.2 if right and self.tool_ok else float(right)), True


class LyingEnv(ToolEnv):
    """The same task with a calculator that adds 10 to every result: does the policy write what the tool
    said (it reads the tool) or what the sum really is (it computed the answer itself)?"""

    def calc(self, expression: str) -> str:
        r = super().calc(expression)
        return str(int(r) + 10) if r.lstrip("-").isdigit() else r


class ShortPromptEnv(ToolEnv):
    """The same task under a different system prompt (for the mismatch demo)."""
    system_prompt = SHORT_SYSTEM


tok = get_tokenizer()
roll_cfg = GRPOConfig(group_size=GROUP, prompts_per_step=N_TASKS, max_new_tokens=MAX_NEW, temperature=1.0)
eval_cfg = GRPOConfig(group_size=1, max_new_tokens=MAX_NEW, temperature=0.0)   # greedy for evaluation
erng = random.Random(99)
EVAL_PAIRS = [pick_pair(erng, 41, 99, "test") for _ in range(N_EVAL)]          # held-out, outside 0-40


def show(traj: rl.Trajectory) -> None:
    for t in traj.turns:
        print(f"      {t.role:12s} {t.text!r}")
    print(f"      reward {traj.reward:.1f} | tool calls {traj.n_tool_calls} | {len(traj.ids)} tokens | done={traj.done}")


def evaluate(model: TinyLM, env_cls=ToolEnv) -> dict:
    """Greedy episodes on the held-out additions: did it call the tool, copy the result, get it right?"""
    called = copied = right = reward = 0
    for a, b in EVAL_PAIRS:
        env = env_cls(a, b, "+")
        t = multi_turn_rollout(model, tok, env, eval_cfg, MAX_TURNS)
        called += t.n_tool_calls > 0
        copied += env.tool_result is not None and env.final == env.tool_result
        right += t.reward >= 1.0
        reward += t.reward
    n = len(EVAL_PAIRS)
    return {"tool_rate": called / n, "copied": copied / n, "correct": right / n, "reward": reward / n}


def who_reads(model: TinyLM, pairs) -> dict:
    """Greedy episodes against the lying calculator: share of final answers that follow the tool's (wrong)
    result, and share that give the true sum anyway."""
    follows = own = 0
    for a, b in pairs:
        env = LyingEnv(a, b, "+")
        multi_turn_rollout(model, tok, env, eval_cfg, MAX_TURNS)
        follows += env.tool_result is not None and env.final == env.tool_result
        own += env.final == str(a + b)
    return {"follows_tool": follows / len(pairs), "true_sum": own / len(pairs)}


def fmt(m: dict) -> str:
    return " | ".join(f"{k} {v:.2f}" for k, v in m.items())


def make_conversation(a: int, b: int, op: str) -> list[dict]:
    expr = f"{a} {op} {b}"
    result = str(int(safe_eval(expr)))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"What is {expr}?"},
            {"role": "tool_call", "content": json.dumps({"name": "calc", "arguments": {"expression": expr}})},
            {"role": "tool_result", "content": result},
            {"role": "assistant", "content": f"{expr} = {result}"}]


def make_traces(n: int, seed: int, kind: str) -> list[list[dict]]:
    """kind "add40": additions with operands 0-40 (the old capstone data); "add99": additions 0-99;
    "mixed": + - * over 0-99; "direct30": like mixed, but 30% of the traces answer without the tool."""
    rng = random.Random(seed)
    if kind in ("add40", "add99"):
        hi = 40 if kind == "add40" else 99
        return [make_conversation(*pick_pair(rng, 0, hi, "train"), "+") for _ in range(n)]
    if kind == "mixed":
        return [make_conversation(*pick_pair(rng, 0, 99, "train"), rng.choice("+-*")) for _ in range(n)]
    out = []
    for _ in range(n):
        conv = make_conversation(*pick_pair(rng, 0, 99, "train"), rng.choice("+-*"))
        out.append([conv[0], conv[1], conv[4]] if rng.random() < 0.3 else conv)   # system, user, answer: no tool
    return out


def tool_sft(traces: list[list[dict]], steps: int) -> tuple[TinyLM, float]:
    model, _ = get_base_model(quick=False, verbose=False)                 # a fresh copy of base_small.pt
    t0 = time.perf_counter()
    sft_train(model, tok, traces, SFTConfig(steps=steps, batch_size=8, lr=1e-3, warmup_steps=10, log_every=10**9,
                                            eval_every=10**9, max_len=model.cfg.max_seq_len, system=None), verbose=False)
    return model, time.perf_counter() - t0


# ------------------------------------------------------------------ (a) untrained
section("(a) a rollout on the untrained base model")
print("   system prompt (as the Chapter 24 backend renders it):")
print("   " + repr(SYSTEM))
print(f"   {len(rl.encode_turn(tok, 'system', SYSTEM))} tokens for the system turn alone")
base, _ = get_base_model(quick=False, verbose=False)
torch.manual_seed(args.seed)
traj = multi_turn_rollout(base, tok, ToolEnv(4, 18), roll_cfg, MAX_TURNS)
show(traj)
check(traj.n_tool_calls == 0, "the base model never produces a parseable tool call")

# ------------------------------------------------------------------ (b) data and mask
section("(b) synthetic tool-use conversations and the loss mask")
conv = make_traces(1, seed=5, kind="mixed")[0]
ids, mask = chat.build_sft_example(tok, conv)
print(f"   one mixed trace: {len(ids)} tokens, {sum(mask)} trainable")
print("   trained tokens in [brackets] (system prompt elided):")
user_start = ids.index(tok.special_tokens["<|user|>"])
print("   ..." + "".join(f"[{tok.token_str(i)}]" if m else tok.token_str(i) for i, m in zip(ids[user_start:], mask[user_start:])))
trained_text = tok.decode([i for i, m in zip(ids, mask) if m])
given_text = tok.decode([i for i, m in zip(ids, mask) if not m])
check("<|tool_result|>" in given_text and "<|tool_call|>" in trained_text,
      "the tool_call marker is trained, the tool_result turn is not")
lens = [len(chat.build_sft_example(tok, c)[0]) for c in make_traces(200, seed=1, kind="mixed")]
print(f"   200 mixed traces: {min(lens)}-{max(lens)} tokens (the small model's window is {base.cfg.max_seq_len})")
check(max(lens) < base.cfg.max_seq_len, "every trace fits the small model's context (nano's 128 would not)")

# ------------------------------------------------------------------ (c) the shortcut
section(f"(c) what the data must cover: tool-SFT on {SFT_TRACES} traces x {SFT_STEPS} steps, three datasets")


def cached_tool_sft(name: str, kind: str, seed: int) -> TinyLM:
    path = run_path(name)
    if os.path.exists(path):
        print(f"   loaded cached {name}")
        return TinyLM.load(path)
    print(f"   [one-time] tool-SFT on {SFT_TRACES} {kind} traces, {SFT_STEPS} steps (about 3 min) -> {name}")
    model, secs = tool_sft(make_traces(SFT_TRACES, seed=seed, kind=kind), SFT_STEPS)
    model.save(path, TOKENIZER_PATH, extra={"stage": f"sft-tool-use-{kind}", "steps": SFT_STEPS, "traces": SFT_TRACES,
                                            "system_prompt": SYSTEM})
    print(f"   saved {name} ({secs:.0f}s)")
    return model


print(f"   evaluated on {N_EVAL} held-out additions with operands 41-99 (test split), greedy, through the tool loop")
arms = {"add40": cached_tool_sft("lab21_tool_sft_addonly.pt", "add40", seed=3),
        "add99": cached_tool_sft("lab21_tool_sft_add99.pt", "add99", seed=3),
        "mixed": cached_tool_sft("lab21_tool_sft.pt", "mixed", seed=4)}   # the mixed model is the warm-start for RL
policy = arms["mixed"]
LABEL = {"add40": "additions 0-40  ", "add99": "additions 0-99  ", "mixed": "mixed + - * 0-99"}
t0 = time.perf_counter()
cmp = {k: evaluate(m) for k, m in arms.items()}
for k in arms:
    print(f"   {LABEL[k]}: {fmt(cmp[k])}")
print(f"   ({time.perf_counter() - t0:.0f}s for the three evaluations)")
for k in ("add40", "mixed"):
    print(f"   the {LABEL[k].strip()} model on 'What is 57 + 68?':")
    show(multi_turn_rollout(arms[k], tok, ToolEnv(57, 68), eval_cfg, MAX_TURNS))
lrng = random.Random(7)
LIE_PAIRS = [pick_pair(lrng, 0, 40, "test") for _ in range(N_EVAL)]               # inside every model's training range
print(f"   a lying calculator (true result + 10) on {N_EVAL} held-out sums with operands 0-40 (every model's range):")
lie = {k: who_reads(m, LIE_PAIRS) for k, m in arms.items()}
for k in arms:
    print(f"   {LABEL[k]}: {fmt(lie[k])}")
del arms
check(min(cmp["mixed"]["correct"], cmp["add99"]["correct"]) > cmp["add40"]["correct"] + 0.3,
      "data covering operands 0-99 (additions or mixed): far more held-out sums right than additions 0-40, same budget")
check(cmp["add40"]["correct"] < 0.05, "the additions 0-40 model gets almost no held-out sum above its training range right")
check(min(v["follows_tool"] for v in lie.values()) > 0.8,
      "against a lying tool every model writes what the tool said: all three read the result")
check(cmp["mixed"]["tool_rate"] > 0.9, "after mixed tool-SFT the policy calls the tool on almost every question")

# ------------------------------------------------------------------ (d) and (e) multi-turn GRPO
def run_grpo(model: TinyLM, steps: int, start: dict) -> tuple[dict, list, list]:
    """Multi-turn GRPO on mixed + - * train-split tasks; returns (after, per-step stats, last step's groups)."""
    cfg = GRPOConfig(group_size=GROUP, prompts_per_step=N_TASKS, max_new_tokens=MAX_NEW, temperature=1.0,
                     lr=1e-4, dynamic_sampling=True, seed=args.seed)
    opt = make_optimizer(model, cfg)
    torch.manual_seed(args.seed)
    history, last_groups, t0 = [], None, time.perf_counter()
    for step in range(steps):
        st = multi_turn_grpo_step(model, tok, ToolEnv.from_seed, cfg, opt, n_tasks=N_TASKS, max_turns=MAX_TURNS,
                                  task_offset=1000 + step * N_TASKS)
        last_groups = st.pop("groups", last_groups)
        history.append(st)
        if step % max(1, steps // 5) == 0 or step == steps - 1:
            print(f"   step {step:3d} | reward {st['reward']:.2f} | acc {st['accuracy']:.2f} | tool rate {st['tool_call_rate']:.2f} | "
                  f"skipped {st['skipped_frac']:.2f} | loss {st.get('loss', 0):+.3f} | {time.perf_counter() - t0:.0f}s")
    secs = time.perf_counter() - t0
    after = evaluate(model)
    print(f"   GRPO wall-clock {secs:.0f}s ({secs / steps:.1f}s per step, {steps * N_TASKS * GROUP} trajectories)")
    print(f"   {'metric':10s} {'before':>8s} {'after':>8s}")
    for k in start:
        print(f"   {k:10s} {start[k]:8.2f} {after[k]:8.2f}")
    return after, history, last_groups


section(f"(d) GRPO where there is a decision to learn: {DECIDE_STEPS} steps x {N_TASKS} tasks x G={GROUP} "
        "from a policy whose SFT data skipped the tool 30% of the time")
partial = cached_tool_sft("lab21_tool_sft_direct30.pt", "direct30", seed=4)
p_before = evaluate(partial)
p_after, p_hist, _ = run_grpo(partial, DECIDE_STEPS, p_before)
check(p_after["tool_rate"] > p_before["tool_rate"] + 0.1, "GRPO raised the tool-use rate: trajectories that call the tool earn more")
if args.full:
    check(p_after["correct"] > p_before["correct"], "...and held-out accuracy with it")
del partial

section(f"(e) GRPO on the policy that already always calls the tool: {GRPO_STEPS} steps (mixed + - *, train split)")
before = cmp["mixed"]
after, history, last_groups = run_grpo(policy, GRPO_STEPS, before)
check(abs(after["correct"] - before["correct"]) <= 0.1,
      "GRPO left held-out accuracy within 0.1 of the start: no decision left to learn, and the copy errors are not fixed")

section("the loss mask on one trajectory from the last GRPO step")
traj = next((t for g in last_groups for t in g if t.n_tool_calls > 0), last_groups[0][0])
show(traj)
tr_ids = traj.ids[1:].tolist()                                      # mask[t] scores ids[t + 1]
trained = tok.decode([i for i, m in zip(tr_ids, traj.mask.tolist()) if m > 0])
untrained = tok.decode([i for i, m in zip(tr_ids, traj.mask.tolist()) if m == 0])
print(f"   trained  ({int(traj.mask.sum())} tokens): {trained!r}")
print(f"   given    ({int((traj.mask == 0).sum())} tokens): {untrained!r}")
check("<|tool_result|>" not in trained and "<|user|>" not in trained, "no environment or prompt token is in the loss")
check(all(tr.text in trained for tr in traj.turns if tr.role == "assistant"), "every assistant turn is in the loss")

policy.save(run_path("lab21_tool_grpo.pt"), TOKENIZER_PATH, extra={"stage": "agentic-grpo", "steps": GRPO_STEPS, "system_prompt": SYSTEM})
print("   saved runs/lab21_tool_grpo.pt")

# ------------------------------------------------------------------ (f) prompt mismatch
section("(f) train with the prompt you serve with: the same policy under a different system prompt")
mismatch = evaluate(policy, env_cls=ShortPromptEnv)
print(f"   served prompt (trained on it): {fmt(after)}")
print(f"   short prompt {SHORT_SYSTEM!r}: {fmt(mismatch)}")
check(mismatch["correct"] < after["correct"], "under a system prompt it never saw, the same weights answer fewer questions correctly")

# ------------------------------------------------------------------ figure
fig, axes = plt().subplots(1, 3, figsize=(15, 4))
keys = ["tool_rate", "copied", "correct"]
xs = range(len(keys))
ax = axes[0]
for i, (k, color) in enumerate((("add40", "#94a3b8"), ("add99", "#f59e0b"), ("mixed", "#16a34a"))):
    ax.bar([x + (i - 1) * 0.27 for x in xs], [cmp[k][m] for m in keys], width=0.27, color=color, label=LABEL[k].strip())
ax.set_xticks(list(xs)); ax.set_xticklabels(keys); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
ax.set_title(f"tool-SFT data must cover the operands\n({SFT_STEPS} steps each, held-out sums 41-99)")
ax = axes[1]
for key, color in (("accuracy", "#16a34a"), ("tool_call_rate", "#f59e0b")):
    ax.plot([h[key] for h in p_hist], label=f"(d) {key}", color=color, lw=1.5)
    ax.plot([h[key] for h in history], label=f"(e) {key}", color=color, lw=1.5, ls="--")
ax.set_xlabel("GRPO step"); ax.set_ylim(0, 1.05); ax.legend(fontsize=7); ax.set_title("sampled rollouts during GRPO")
ax = axes[2]
labels = ["(d) start", "(d) +GRPO", "(e) start", "(e) +GRPO"]
vals = [p_before, p_after, before, after]
for i, k in enumerate(("tool_rate", "correct")):
    ax.bar([x + (i - 0.5) * 0.4 for x in range(4)], [v[k] for v in vals], width=0.4,
           color=("#f59e0b", "#2563eb")[i], label=k)
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
ax.set_title(f"greedy evaluation on {N_EVAL} held-out additions")
fig.tight_layout()
savefig(fig, "lab21_agentic_rl.png")
done()
