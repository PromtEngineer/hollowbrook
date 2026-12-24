"""Lab 29: the capstone — the whole TinyLM pipeline, end to end, in one script.

    python3 labs/lab29_capstone.py            # --quick: shortened GRPO / OPD / tool-SFT, ~4 min on a 4-core CPU
    python3 labs/lab29_capstone.py --full     # the tuned defaults of Chapters 19-20 plus DPO, ~13 min
    python3 labs/lab29_capstone.py --fresh    # ignore capstone_* checkpoints and retrain them
    python3 labs/lab29_capstone.py --reuse-labs   # use Labs 19-21's checkpoints where their lineage fits

Stages (each one is a chapter you have already done):

    corpus -> curation report (8) -> tokenizer (2) -> base models (10) -> mid-training anneal (13)
    -> SFT on digit-by-digit sums with replay (15) -> [DPO, --full only] (17) -> GRPO (19)
    -> on-policy distillation from the small teacher (20) -> evals of every checkpoint on
       held-out sums (23) -> a small-model agent that calls a calculator and copies its result (21, 24)

The arithmetic chain uses the course's shared checkpoints (``pipeline.get_add_sft``): the nano
"student" (500 labelled sums) and the small "teacher" (4,000 labelled sums); they are trained
only if missing. Every evaluation uses ``split="test"`` sums that no stage ever trained on.
The stage table and the eval table are written to runs/capstone_report_{quick,full}.md.
"""
from _common import setup, check, banner, section, savefig, done, plt

import copy
import json
import os
import random
import time

import torch

from llm import distill, tasks
from llm.agent import Agent, AgentConfig, ScriptedBackend, TinyLMBackend, Tool, ToolRegistry
from llm.agent.tools import safe_eval
from llm.chat import encode_chat
from llm.data import (CurationReport, QualityClassifier, add_noise, corpus_text, curate, make_corpus,
                      mix_sources, tokenize_and_pack)
from llm.dpo import DPOConfig, dpo_train
from llm.evals import bootstrap_ci, eval_tasks, perplexity
from llm.generate import sample_group
from llm.model import TinyLM
from llm.optim import build_optimizer, lr_at, set_lr
from llm.pipeline import (BASE_FULL, BASE_QUICK, TOKENIZER_PATH, device_summary, get_add_sft, get_base_model,
                          get_corpus, get_tokenizer, get_tokens, run_path)
from llm.reward import make_preference_pairs_from_model
from llm.rl import GRPOConfig, grpo_train
from llm.sft import SFTConfig, sft_train
from llm.train import estimate_loss, get_batch

def _flags(p):
    p.add_argument("--fresh", action="store_true", help="retrain every capstone_* checkpoint")
    p.add_argument("--reuse-labs", action="store_true",
                   help="prefer the checkpoints Labs 19-21 saved, when their recorded lineage fits")


args = setup("Lab 29: capstone — TinyLM end to end", extra=_flags)
MODE = "quick" if args.quick else "full"
T_LAB = time.perf_counter()
print(f"{device_summary()} | load average {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores")

# Stage budgets. --full uses the tuned library defaults (GRPOConfig(), OPDConfig()) and the
# tool-SFT recipe of Result 7; --quick shortens the three trained stages to fit a few minutes.
GRPO_STEPS = 120 if args.quick else GRPOConfig().steps            # 300 in --full
OPD_STEPS = 100 if args.quick else distill.OPDConfig().steps      # 400 in --full
TOOL_TRACES, TOOL_STEPS = (600, 400) if args.quick else (1500, 1000)
N_AGENT = 30 if args.quick else 60                                # held-out agent questions

# ------------------------------------------------------------------ helpers
stages: list[tuple[str, str, float]] = []           # (stage, note, seconds)


class Stage:
    """Time one stage and record a one-line note for the report."""

    def __init__(self, name: str) -> None:
        self.name, self.note = name, ""
        section(name)

    def __enter__(self) -> "Stage":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        secs = time.perf_counter() - self.t0
        stages.append((self.name, self.note, secs))
        print(f"   [{self.name}: {secs:.1f}s]")


def _stamp(path: str) -> str:
    """Identity of a checkpoint file: its name plus its modification time, so a checkpoint
    that was rebuilt under the same name counts as a different parent."""
    return f"{os.path.basename(path)}@{int(os.path.getmtime(path))}"


def _extra(path: str) -> dict:
    try:
        return torch.load(path, map_location="cpu").get("extra", {}) or {}
    except Exception:
        return {}


def existing(name: str, parent: str) -> str | None:
    """This script's own checkpoint ``name`` if it exists and was trained from ``parent``
    (the checkpoint this run is actually using upstream); --fresh ignores it."""
    p = run_path(name)
    if args.fresh or not os.path.exists(p):
        return None
    return p if _extra(p).get("parent") == _stamp(parent) else None


def from_lab(name: str, parent: str, **must) -> str | None:
    """With --reuse-labs: another lab's checkpoint ``name`` if it exists, records ``parent``
    (by file name) as its own parent, and matches every ``must`` field of its ``extra``.
    Other labs record lineage by name only, so a rebuilt parent is not detected here."""
    p = run_path(name)
    if not args.reuse_labs or not os.path.exists(p):
        return None
    e = _extra(p)
    if parent is not None and str(e.get("parent", "")).split("@")[0] != os.path.basename(parent):
        return None
    if any(e.get(k) != v for k, v in must.items()):
        return None
    print(f"   reusing {name} from an earlier lab; its recorded lineage: "
          + ", ".join(f"{k}={v!r}" for k, v in e.items() if k not in ("system_prompt", "system_text")))
    return p


def save_stage(model: TinyLM, name: str, stage: str, parent: str, **extra) -> str:
    p = run_path(name)
    model.save(p, TOKENIZER_PATH, extra={"stage": stage, "parent": _stamp(parent), **extra})
    return p


tok = get_tokenizer()
END, PAD = tok.special_tokens["<|end|>"], tok.special_tokens["<|pad|>"]
TEST = tasks.make_examples(200, seed=2, tasks=["add"], split="test")          # held-out sums for every row
PROMPTS = tasks.make_examples(2000, seed=7, tasks=["add"], split="train")     # unlabelled RL / OPD prompts
REWARD = lambda e, text, ids: tasks.strict_verify(e, text) + 0.1 * tasks.format_reward(e, text)


@torch.no_grad()
def held_out(model: TinyLM, n_sampled: int = 100) -> dict:
    """Greedy accuracy on the 200 held-out sums; in --full also sampled accuracy and pass@8 on
    the first ``n_sampled`` (8 samples each at temperature 1)."""
    g = eval_tasks(model, tok, TEST, max_new_tokens=24)
    out = {"greedy": g.accuracy, "correct": g.correct, "samples": g.samples, "sampled": None, "pass8": None}
    if args.quick:
        return out
    s = pk = 0.0
    for e in TEST[:n_sampled]:
        ids = encode_chat(tok, e.messages(with_answer=False))
        rows = sample_group(model, ids, 8, 24, temperature=1.0, stop_ids=[END], pad_id=PAD, seed=0)
        ok = [tasks.verify(e, tok.decode([i for i in r[len(ids):].tolist() if i not in (END, PAD)])) for r in rows]
        s += sum(ok) / 8
        pk += max(ok)
    return {**out, "sampled": s / n_sampled, "pass8": pk / n_sampled}


fmt = lambda v, nd=3: "-" if v is None else f"{v:.{nd}f}"


paths: dict[str, str] = {}

# ================================================================ 0. corpus
with Stage("0. corpus and curation report (Chapter 8)") as st:
    N_DOCS = 1500 if args.quick else 6000
    EVAL_QUESTIONS = [
        "What color was the kite that Mia carried up the tallest hill in Storyland?",
        "Which animal returned the lost silver bell to Leo at the old stone bridge?",
        "How many pears did Zoe count in the purple box beside the frozen lake?",
    ]
    clean = make_corpus(N_DOCS, seed=0)
    dirty = add_noise(clean, seed=0, eval_questions=EVAL_QUESTIONS)
    junk = [d["text"] for d in dirty if d.get("planted") in ("spam", "non_english", "too_short")]
    n_lab = min(300, int(len(junk) * 0.6))
    clf = QualityClassifier().fit([d["text"] for d in clean[:n_lab]] + junk[:n_lab], [1] * n_lab + [0] * n_lab)
    report = CurationReport()
    curated = curate(dirty, eval_texts=EVAL_QUESTIONS, clf=clf, report=report)
    print(report.table())
    print(f"   {len(dirty):,} raw docs -> {len(curated):,} curated")
    st.note = f"{len(dirty):,} raw -> {len(curated):,} docs"
    check(len(curated) < len(dirty) and all(d.get("planted") != "contaminated" for d in curated),
          "curation drops planted junk and every contaminated document")

# ============================================================= 1. tokenizer
with Stage("1. tokenizer (Chapter 2)") as st:
    sample = corpus_text(curated[:300])
    ratio = tok.compression_ratio(sample)
    a, b, c = TEST[0].meta["a"], TEST[0].meta["b"], TEST[0].meta["answer"]
    spelled, plain = TEST[0].answer, f"{a} + {b} = {c}"
    print(f"   vocab {tok.vocab_size} ({len(tok.special_tokens)} specials), {ratio:.2f} bytes/token on the curated sample")
    print(f"   a held-out sum: {plain!r} is {len(tok.encode(plain))} tokens (one per number); "
          f"{spelled!r} is {len(tok.encode(spelled))} (one per digit, the format SFT trains on)")
    st.note = f"vocab {tok.vocab_size}, {ratio:.2f} bytes/token"
    check(tok.vocab_size > 256 and ratio > 2.5, "the course tokenizer compresses Storyland > 2.5×")

# ============================================================ 2. base models
with Stage("2. base models: pretrain or load (Chapter 10)") as st:
    had = os.path.exists(BASE_QUICK), os.path.exists(BASE_FULL)
    base, _ = get_base_model(quick=True, verbose=True)                 # nano: the arithmetic chain
    base_small, _ = get_base_model(quick=False, verbose=True)          # small: teacher and agent
    train_tokens, val_tokens = get_tokens(tok)
    ppl = lambda m: perplexity(m, val_tokens, batch_size=16, seq_len=128, n_batches=10)
    ppl_base, ppl_small = ppl(base), ppl(base_small)
    for m, p, v, h in ((base, BASE_QUICK, ppl_base, had[0]), (base_small, BASE_FULL, ppl_small, had[1])):
        print(f"   {'loaded' if h else 'trained'} {os.path.basename(p)}: {m.num_params():,} non-embedding params, "
              f"{m.cfg.n_layers} layers × d {m.cfg.d_model}, context {m.cfg.max_seq_len}; val perplexity {v:.2f}")
    st.note = f"base_nano ppl {ppl_base:.2f}, base_small ppl {ppl_small:.2f}"
    paths["base"], paths["base_small"] = BASE_QUICK, BASE_FULL
    check(ppl_base < 10 and ppl_small < 10, "both base models' Storyland perplexity is far below uniform (~870)")

# ======================================================== 3. mid-training
with Stage("3. mid-training anneal on a math-heavy mix (Chapter 13)") as st:
    # A side branch: the shared SFT checkpoints start from the base model, so this stage shows
    # the anneal's own effect (held-out math loss) and its checkpoint is evaluated, not built on.
    eval_docs = make_corpus(600, seed=12345)
    math_eval = tokenize_and_pack([d for d in eval_docs if d["source"] == "math"], tok)
    before = estimate_loss(base, math_eval, 16, 128, 4)
    p = existing(f"capstone_mid_{MODE}.pt", paths["base"])
    if p is None:
        model = copy.deepcopy(base)
        steps, B = (40, 8) if args.quick else (120, 16)
        mix = tokenize_and_pack(mix_sources(get_corpus(), {"stories": 1, "math": 4}, n_out=3000, seed=0), tok)
        opts = build_optimizer(model, "adamw", lr=3e-4, weight_decay=0.1)
        g = torch.Generator().manual_seed(0)
        model.train()
        for step in range(steps):
            set_lr(opts, lr_at(step, steps, 1.0, 0, "wsd", decay_frac=1.0))     # linear decay to 0
            x, y = get_batch(mix, B, 128, g)
            _, loss = model(x, y)
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
        model.eval()
        p = save_stage(model, f"capstone_mid_{MODE}.pt", "mid-training", paths["base"])
        how = f"{steps} anneal steps on stories:math = 1:4"
    else:
        model, how = TinyLM.load(p), f"reused {os.path.basename(p)}"
    after = estimate_loss(model, math_eval, 16, 128, 4)
    print(f"   {how}; held-out MATH loss {before:.3f} -> {after:.3f}")
    st.note = f"{how}, math loss {before:.3f} -> {after:.3f}"
    paths["mid"] = p
    check(after < before, "annealing on a math-heavy mix lowers the held-out math loss")

# =================================================================== 4. SFT
with Stage("4. SFT on digit-by-digit sums with replay (Chapter 15)") as st:
    had = {n: os.path.exists(run_path(f"sft_add_{n}.pt")) for n in ("student", "teacher")}
    student, _ = get_add_sft("student")          # nano, 500 labelled train-split sums, 2,000 steps, replay 0.5
    teacher, _ = get_add_sft("teacher")          # small, 4,000 labelled sums, 1,200 steps, replay 0.5
    paths["sft"], paths["teacher"] = run_path("sft_add_student.pt"), run_path("sft_add_teacher.pt")
    for n, p in (("student", paths["sft"]), ("teacher", paths["teacher"])):
        e = _extra(p)
        print(f"   {'reused' if had[n] else 'trained'} {os.path.basename(p)}: {e.get('size')} model, "
              f"{e.get('n_labels')} labelled sums, {e.get('steps')} steps")
    ex = TEST[0]
    print(f"   held-out question {ex.prompt!r} -> student says {eval_tasks(student, tok, [ex], max_new_tokens=24).samples[0][1]!r}")
    st.note = "reused" if all(had.values()) else "trained"
    st.note += " sft_add_student.pt (nano, 500 labels) and sft_add_teacher.pt (small, 4,000 labels)"

# ================================================================ 5. DPO
if not args.quick:
    with Stage("5. DPO on verifier-built pairs (Chapter 17) [--full only]") as st:
        p = existing(f"capstone_dpo_{MODE}.pt", paths["sft"])
        if p is None:
            model = TinyLM.load(paths["sft"])
            t0 = time.perf_counter()
            pairs, stats = make_preference_pairs_from_model(model, tok, tasks.make_examples(1500, seed=7, tasks=["add"], split="train"),
                                                            n_samples=4, seed=0)
            print(f"   {len(pairs)} pairs from 1,500 unlabelled prompts × 4 samples in {time.perf_counter() - t0:.0f}s "
                  f"({stats['n_all_correct']} prompts all-correct, {stats['n_all_wrong']} all-wrong: no pair)")
            hist = dpo_train(model, None, tok, pairs, DPOConfig(steps=300, lr=2e-5, beta=0.1, batch_size=8, log_every=100),
                             verbose=True)
            p = save_stage(model, f"capstone_dpo_{MODE}.pt", "dpo", paths["sft"], n_pairs=len(pairs))
            st.note = f"{len(pairs)} pairs, 300 steps, final pair accuracy {hist.accuracy[-1]:.2f}"
        else:
            print(f"   reusing {os.path.basename(p)}")
            st.note = f"reused {os.path.basename(p)}"
        paths["dpo"] = p

# ================================================================ 6. GRPO
with Stage("6. GRPO on unlabelled prompts with a verifier (Chapter 19)") as st:
    p = from_lab("grpo_nano.pt", paths["sft"], stage="grpo") or existing(f"capstone_grpo_{MODE}.pt", paths["sft"])
    if p is None:
        model = TinyLM.load(paths["sft"])
        cfg = GRPOConfig(steps=GRPO_STEPS, log_every=max(1, GRPO_STEPS // 6))   # 8 prompts × 16 samples, lr 1e-4
        hist = grpo_train(model, tok, PROMPTS, cfg, reward_fn=REWARD, verbose=True)
        k = max(1, GRPO_STEPS // 10)
        r0 = sum(h["reward"] for h in hist[:k]) / k
        r1 = sum(h["reward"] for h in hist[-k:]) / k
        skipped = sum(h["skipped_frac"] for h in hist) / len(hist)
        print(f"   mean reward, first {k} steps {r0:.3f} -> last {k} steps {r1:.3f}; "
              f"{skipped:.0%} of groups skipped (all samples equally right or wrong)")
        p = save_stage(model, f"capstone_grpo_{MODE}.pt", "grpo", paths["sft"], steps=GRPO_STEPS)
        st.note = f"{GRPO_STEPS} steps × 8 prompts × 16, reward {r0:.2f} -> {r1:.2f}, {skipped:.0%} groups skipped"
    else:
        print(f"   reusing {os.path.basename(p)}")
        st.note = f"reused {os.path.basename(p)}"
    paths["grpo"] = p

# ================================================================= 7. OPD
with Stage("7. on-policy distillation from the small teacher (Chapter 20)") as st:
    p = (from_lab("lab20_student_opd.pt", paths["sft"], recipe="opd", teacher=os.path.basename(paths["teacher"]))
         or existing(f"capstone_opd_{MODE}.pt", paths["sft"]))
    if p is None:
        model = TinyLM.load(paths["sft"])
        cfg = distill.OPDConfig(steps=OPD_STEPS, log_every=max(1, OPD_STEPS // 5))   # 16 prompts × 4 samples, lr 1e-4
        hist = distill.opd_train(model, teacher, tok, PROMPTS, cfg, verbose=True)
        print(f"   student sft_add_student.pt <- teacher sft_add_teacher.pt: "
              f"reverse KL {hist[0]['reverse_kl']:.3f} -> {hist[-1]['reverse_kl']:.3f}")
        p = save_stage(model, f"capstone_opd_{MODE}.pt", "opd", paths["sft"], teacher=_stamp(paths["teacher"]),
                       steps=OPD_STEPS)
        st.note = f"{OPD_STEPS} steps × 16 prompts × 4, rKL {hist[0]['reverse_kl']:.2f} -> {hist[-1]['reverse_kl']:.2f}"
    else:
        print(f"   reusing {os.path.basename(p)}")
        st.note = f"reused {os.path.basename(p)}"
    paths["opd"] = p

# =============================================================== 8. evals
with Stage("8. evaluate every checkpoint on the same held-out sums (Chapter 23)") as st:
    train_sums = {(e.meta["a"], e.meta["b"]) for e in tasks.make_examples(4000, seed=1, tasks=["add"], split="train")}
    overlap = sum((e.meta["a"], e.meta["b"]) in train_sums for e in TEST)
    print(f"   {len(TEST)} held-out sums (split='test'); {overlap} of them appear in the 4,000 labelled training sums")
    get_add_sft("nano1000")                      # reference row: the same nano model given 1,000 labels
    paths["nano1000"] = run_path("sft_add_nano1000.pt")
    order = ["base", "mid", "sft"] + (["dpo"] if "dpo" in paths else []) + ["grpo", "opd", "teacher", "nano1000"]
    rows = []
    for name in order:
        m = TinyLM.load(paths[name])
        t0 = time.perf_counter()
        r = held_out(m)
        lo, hi = bootstrap_ci(r["correct"])
        pp = ppl(m)
        rows.append({"stage": name, "ckpt": os.path.basename(paths[name]), "size": "small" if m.cfg.d_model > 96 else "nano",
                     **r, "lo": lo, "hi": hi, "ppl": pp, "secs": time.perf_counter() - t0})
        print(f"   {name:<8} {os.path.basename(paths[name]):<27} greedy {r['greedy']:.3f} [{lo:.2f}, {hi:.2f}]  "
              f"sampled {fmt(r['sampled'])}  pass@8 {fmt(r['pass8'], 2)}  ppl {pp:5.2f}  ({time.perf_counter() - t0:.0f}s)")
    R = {r["stage"]: r for r in rows}
    # one held-out sum through every checkpoint: the first one the SFT student gets wrong and GRPO gets right
    i = next((k for k in range(len(TEST)) if not R["sft"]["correct"][k] and R["grpo"]["correct"][k]), 0)
    print(f"   one held-out sum through every checkpoint: {TEST[i].prompt!r} (answer {TEST[i].meta['answer']})")
    for r in rows:
        print(f"      {r['stage']:<8} -> {r['samples'][i][1][:24]!r}")
    st.note = f"{len(rows)} checkpoints × {len(TEST)} held-out sums"
    check(overlap == 0, "no held-out sum is a training sum")
    check(R["sft"]["greedy"] > R["base"]["greedy"] + 0.3, "SFT teaches the digit procedure: held-out accuracy far above the base model")
    check(R["sft"]["ppl"] < 1.2 * ppl_base, "with replay, SFT keeps the Storyland perplexity (< 1.2 × the base model's)")
    check(R["grpo"]["greedy"] > R["sft"]["greedy"], "GRPO raises held-out accuracy above its SFT start (no new labels)")
    check(R["opd"]["greedy"] > R["sft"]["greedy"], "on-policy distillation from the teacher raises held-out accuracy")

# ============================================================ 9. the agent
with Stage("9. a small-model agent calls a calculator and copies its result (Chapters 21, 24)") as st:
    SYS = "Use the calc tool."
    calc = Tool("calc", "Evaluate an arithmetic expression.",
                {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
                lambda expression: str(safe_eval(expression)))
    reg = ToolRegistry([calc])
    system_text = TinyLMBackend.to_chat_messages([], reg.schemas(), SYS)[0]["content"]   # exactly what the backend renders
    agent_cfg = AgentConfig(max_turns=3, permission_policy="allow_all")

    # (a) the scripted reference: what a tool-using turn looks like in this harness
    scripted = ScriptedBackend([{"text": "", "tool_calls": [{"name": "calc", "arguments": {"expression": "17 + 25"}}]},
                                "17 + 25 = 42"])
    t_ref = Agent(scripted, reg, agent_cfg, system_prompt=SYS).run("What is 17 + 25?")
    print("   scripted reference transcript:\n" + "\n".join("      " + l for l in t_ref.pretty().splitlines()))

    # (b) tool-SFT on the SMALL model: a trace is ~182 tokens and nano's context is 128.
    # MIXED + - * traces: the model cannot compute 57 * 68 itself, so copying the tool result
    # is the only way to be right (Result 7); additions alone teach it to skip the result.
    def trace(x: int, y: int, op: str) -> list[dict]:
        expr = f"{x} {op} {y}"
        return [{"role": "system", "content": system_text},
                {"role": "user", "content": f"What is {expr}?"},
                {"role": "tool_call", "content": json.dumps({"name": "calc", "arguments": {"expression": expr}})},
                {"role": "tool_result", "content": str(safe_eval(expr))},
                {"role": "assistant", "content": f"{expr} = {safe_eval(expr)}"}]

    p = existing(f"capstone_tool_{MODE}.pt", paths["base_small"])
    if p is not None and _extra(p).get("system_text") != system_text:
        p = None                                               # trained under a different tool listing: retrain
    # Lab 21's mixed-trace tool-SFT model (small, same tool listing) records no parent: reuse it only on request
    p = from_lab("lab21_tool_sft.pt", None, stage="sft-tool-use-mixed", system_prompt=system_text) or p
    if p is None:
        model = TinyLM.load(paths["base_small"])
        model.extend_context(512)
        rng = random.Random(3)
        convs = []
        while len(convs) < TOOL_TRACES:
            x, y, op = rng.randint(0, 99), rng.randint(0, 99), rng.choice("+-*")
            if not tasks.in_test_split(x, y):                  # held-out pairs stay held out here too
                convs.append(trace(x, y, op))
        n_tok = len(encode_chat(tok, convs[0], add_generation_prompt=False))
        hist = sft_train(model, tok, convs, SFTConfig(steps=TOOL_STEPS, batch_size=8, lr=1e-3, warmup_steps=10,
                                                      log_every=max(1, TOOL_STEPS // 4), max_len=512), verbose=True)
        losses = hist.train_loss
        print(f"   tool-SFT: {len(convs)} mixed + - * traces of ~{n_tok} tokens, {TOOL_STEPS} steps, "
              f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")
        p = save_stage(model, f"capstone_tool_{MODE}.pt", "tool-sft", paths["base_small"], system_text=system_text,
                       traces=TOOL_TRACES, steps=TOOL_STEPS)
        st.note = f"tool-SFT {TOOL_TRACES} traces, {TOOL_STEPS} steps, loss {losses[0]:.2f} -> {losses[-1]:.2f}"
    else:
        model = TinyLM.load(p)
        print(f"   reusing {os.path.basename(p)}")
        st.note = f"reused {os.path.basename(p)}"
    paths["tool"] = p
    backend = TinyLMBackend(model, tok, max_new_tokens=80)      # a tool-call turn is ~50 tokens

    # (c) the agent on held-out sums: tool calls and tool results keep plain numbers ("57 + 68")
    agent_test = tasks.make_examples(N_AGENT, seed=29, tasks=["add"], split="test")
    called = right = copied = right_expr = 0
    shown = failed = None
    t0 = time.perf_counter()
    for e in agent_test:
        x, y = e.meta["a"], e.meta["b"]
        q = f"What is {x} + {y}?"
        t = Agent(backend, reg, agent_cfg, system_prompt=SYS).run(q)
        ex = tasks.TaskExample("add", q, f"{x} + {y} = {x + y}", {"answer": x + y, "a": x, "b": y})
        ok = tasks.verify(ex, t.final_text) == 1.0
        res = [m["content"] for m in t.messages if m["role"] == "tool_result"]
        called += t.tool_calls_made > 0
        right += ok
        copied += bool(res) and tasks.extract_answer("add", t.final_text) == res[-1].strip()
        exprs = [c["arguments"].get("expression", "") for m in t.messages for c in m.get("tool_calls", [])]
        right_expr += f"{x} + {y}" in exprs                    # the call carried the question's operands
        if shown is None and ok and x + y >= 100:
            shown = t
        if failed is None and not ok:
            failed = t
    secs = time.perf_counter() - t0
    shown = shown or t
    print("   TinyLM transcript (a held-out sum):\n" + "\n".join("      " + l for l in shown.pretty().splitlines()))
    if failed is not None:
        print("   one it got wrong:\n" + "\n".join("      " + l for l in failed.pretty().splitlines()))
    print(f"   tool calls with the question's exact expression: {right_expr}/{N_AGENT}")
    agent_line = (f"on {N_AGENT} held-out sums the agent called the tool {called}/{N_AGENT} times, copied the tool "
                  f"result {copied}/{N_AGENT} times and answered correctly {right}/{N_AGENT} times ({secs:.0f}s)")
    print("   " + agent_line)
    st.note += f"; tool called {called}/{N_AGENT}, correct {right}/{N_AGENT}"
    check(t_ref.final_text == "17 + 25 = 42" and t_ref.tool_calls_made == 1, "the scripted reference agent uses the tool and answers")
    check(called >= 0.9 * N_AGENT, "the tool-SFT'd small model calls the calculator on ≥ 90% of held-out sums")
    check(right >= 0.3 * N_AGENT and right <= copied + 1, "its correct answers come from copying the tool result (≥ 30% correct)")

# ============================================================== report
total = time.perf_counter() - T_LAB
lines = [f"# Capstone report ({MODE} mode)", "",
         f"{device_summary()} | total wall-clock {total:.0f}s", "",
         "## Stages", "", "| stage | what happened | seconds |", "|---|---|---:|"]
lines += [f"| {n} | {note} | {s:.1f} |" for n, note, s in stages]
lines += ["", "## Every checkpoint on the same 200 held-out sums", "",
          "greedy accuracy (95% bootstrap CI); in --full also sampled accuracy and pass@8 on the first 100 "
          "(8 samples at T = 1); Storyland validation perplexity.", "",
          "| stage | checkpoint | model | greedy | 95% CI | sampled | pass@8 | perplexity |",
          "|---|---|---|---:|---|---:|---:|---:|"]
lines += [f"| {r['stage']} | {r['ckpt']} | {r['size']} | {r['greedy']:.3f} | [{r['lo']:.2f}, {r['hi']:.2f}] | "
          f"{fmt(r['sampled'])} | {fmt(r['pass8'], 2)} | {r['ppl']:.2f} |" for r in rows]
lines += ["", "## Agent (small model, tool-SFT on mixed + - * traces)", "", agent_line, ""]
report_path = run_path(f"capstone_report_{MODE}.md")
with open(report_path, "w") as f:
    f.write("\n".join(lines))
banner("capstone summary")
print("\n".join(lines[4:]))
print(f"report written to {os.path.relpath(report_path)}; total {total:.0f}s")

fig, axes = plt().subplots(1, 2, figsize=(11, 3.6))
ax = axes[0]
x = range(len(rows))
ax.bar(list(x), [r["greedy"] for r in rows], color="#2563eb", label="greedy (200 held-out sums)",
       yerr=[[r["greedy"] - r["lo"] for r in rows], [r["hi"] - r["greedy"] for r in rows]], capsize=3)
if not args.quick:
    ax.plot(list(x), [r["pass8"] for r in rows], "o", color="#f59e0b", label="pass@8 (100)")
ax.set_xticks(list(x)); ax.set_xticklabels([r["stage"] for r in rows]); ax.set_ylim(0, 1); ax.legend(fontsize=8)
ax.set_title(f"Lab 29: every checkpoint on the same held-out sums ({MODE})")
ax = axes[1]
ax.barh(range(len(stages)), [s for _, _, s in stages], color="#16a34a")
ax.set_yticks(range(len(stages))); ax.set_yticklabels([n.split(" (")[0][:34] for n, _, _ in stages], fontsize=7)
ax.invert_yaxis(); ax.set_xlabel("seconds"); ax.set_title("where the time went")
fig.tight_layout()
savefig(fig, "lab29_capstone.png")
done()
