# Chapter 29: Capstone — TinyLM end to end, then the scale-up map

**Part IV · ~3 hours · Prerequisites: every chapter; at minimum 2, 8, 10, 13, 15, 17, 19, 20, 23, 24, 27**

> 🎯 Goal: Run the whole pipeline in one sitting, see every stage do its job on questions it never trained on, and know exactly what changes at scale.
> 🧪 Lab: `labs/lab29_capstone.py` · 🎛️ Interactive: none for this chapter (open `interactive/00_pipeline_map.html` again and tick the stages off)

## Why this matters

The outline promised that you would take a language model through every stage a frontier model goes through in 2026, on a laptop, with code you can read in full. This chapter cashes that promise in one script: `lab29_capstone.py` starts from raw documents and ends with a model that calls a calculator inside the harness of Chapter 27, with curation, tokenization, pretraining, mid-training, SFT, GRPO, on-policy distillation and an evaluation of every checkpoint in between. The questions are 200 **held-out sums**, written digit by digit (`What is 1 0 + 4 6?`) and drawn from the test split that no stage ever trains on, so a gain is a learned procedure, not a memorised sum. On them the stages do measurably different jobs: SFT takes the nano model from 1 % to 48 % without costing its Storyland fluency, GRPO lifts that to 63.5 % with no new labels, on-policy distillation from a larger teacher lifts it to 57.5 %, and a tool-SFT'd small model answers 50 of 60 held-out additions correctly by calling the calculator and copying what it returns. The **capstone** is not a new technique but the discipline of running the old ones in one command and reading one table. The second half of the chapter maps what changes at $100, 1B, 10B and 100B+, and how to keep up.

## The idea in pictures 📐

The pipeline is the one from Chapter 0, now with a filename at every arrow:

```mermaid
flowchart LR
    R["raw docs<br/>make_corpus + add_noise"] --> C["curate()<br/>CurationReport"]
    C --> T["BPETokenizer<br/>runs/tokenizer.json"]
    T --> B["pretrain / load<br/>base_nano.pt"]
    T --> BS["pretrain / load<br/>base_small.pt"]
    B -. side branch .-> M["anneal on math mix<br/>capstone_mid_*.pt"]
    B --> S["get_add_sft('student')<br/>sft_add_student.pt"]
    BS --> TE["get_add_sft('teacher')<br/>sft_add_teacher.pt"]
    S --> G["grpo_train<br/>capstone_grpo_*.pt"]
    S --> O["opd_train<br/>capstone_opd_*.pt"]
    TE -- teacher --> O
    S -. full mode only .-> D["pairs + dpo_train<br/>capstone_dpo_full.pt"]
    BS --> A["tool-SFT → TinyLMBackend agent<br/>capstone_tool_*.pt"]
    B & M & S & D & G & O & TE --> E["eval on 200 held-out sums<br/>runs/capstone_report_*.md"]
```

Read it as: every stage consumes a checkpoint and writes its own; the evaluation reads all of them. The arithmetic line runs on the nano model: the course's shared SFT student (Chapter 20's word for the model being distilled into; 500 labelled sums, built once by `pipeline.get_add_sft` and cached in `runs/`) is the starting point for both GRPO and on-policy distillation, so the two can be compared from the same start. The small model plays two roles: the teacher for distillation (4,000 labelled sums), and the agent, because a tool-use trace is about 190 tokens and nano's context holds only 128. Mid-training and DPO are drawn dotted because nothing downstream builds on them here; they are measured and reported, not chained.

Two rules make the script re-runnable. **Checkpoint reuse**: every stage first looks in `runs/` and trains only what is missing, so a second run takes seconds and a crash in stage 9 does not cost you stages 0–8. The **lineage rule**: every `capstone_*` checkpoint records which checkpoint it was trained from (`extra["parent"]`, its file name plus modification time), and it is reused only if that parent is the one the current run is actually using upstream. If `sft_add_student.pt` is rebuilt, every capstone checkpoint trained from the old one is retrained, so a row of the table never describes a model descended from a different start. By default the capstone trains its own GRPO, OPD and tool-SFT checkpoints so its table is reproducible; `--reuse-labs` takes the earlier labs' versions instead when their recorded parent matches.

The second figure is the **scale-up map**: one column per scale (TinyLM, nanochat's $100 run, 1B, 10B, 100B+), one row per pipeline stage, showing what stops being simple as you move right; its own section below walks through it.

![The scale-up map: what changes from TinyLM to a frontier run](../figures/29_scale_map.svg)

## The idea in code

There is no new library code in this chapter. The script is about 480 lines of calls into functions you have already read, and every trained stage follows one pattern: reuse a checkpoint whose recorded parent matches, or train one and record its parent:

```python
import os, torch
from llm.pipeline import get_add_sft, run_path

def stamp(path):                       # a checkpoint's identity: file name + modification time
    return f"{os.path.basename(path)}@{int(os.path.getmtime(path))}"

def existing(name, parent):            # reuse our own checkpoint only if it was trained from `parent`
    p = run_path(name)
    if not os.path.exists(p):
        return None
    extra = torch.load(p, map_location="cpu").get("extra", {})
    return p if extra.get("parent") == stamp(parent) else None

student, tok = get_add_sft("student")  # the shared SFT checkpoint: loaded from runs/, trained only if missing
p = existing("capstone_grpo_quick.pt", run_path("sft_add_student.pt"))
print(os.path.basename(p) if p else "no reusable GRPO checkpoint: the lab trains one")
# capstone_grpo_quick.pt          (after one run of the lab; before it, the second message)
```

When the lab trains a stage it saves with `model.save(path, TOKENIZER_PATH, extra={"stage": "grpo", "parent": stamp(parent)})`, which is what `existing` reads back. The evaluation (Chapter 23) is one call per checkpoint: greedy decoding on the 200 held-out sums with `max_new_tokens=24` (a three-digit answer spelled digit by digit, with the restated question, is about 16 tokens), `tasks.verify` as the grader, and perplexity on held-out Storyland text to see what each stage did to the model's general fluency:

```python
from llm import tasks
from llm.evals import eval_tasks, perplexity
from llm.pipeline import get_base_model, get_tokens

test = tasks.make_examples(200, seed=2, tasks=["add"], split="test")    # no stage ever trains on these
_, val_tokens = get_tokens(tok)                                          # held-out Storyland
base, _ = get_base_model(quick=True)
for name, m in (("base", base), ("sft", student)):
    r = eval_tasks(m, tok, test, max_new_tokens=24)
    ppl = perplexity(m, val_tokens, batch_size=16, seq_len=128, n_batches=10)
    print(f"{name}: held-out {r.accuracy:.3f}  ppl {ppl:.2f}  {r.samples[0][0]!r} -> {r.samples[0][1]!r}")
# base: held-out 0.010  ppl 2.91  'What is 1 0 + 4 6?' -> '+ 78 = 78'
# sft: held-out 0.480  ppl 2.71  'What is 1 0 + 4 6?' -> '1 0 + 4 6 = 5 6'
```

The base model continues the question as if it were a document; the SFT student answers it, at a *lower* Storyland perplexity than the base model's, because `get_add_sft` trains with replay (Chapter 15).

**Tool-SFT** is supervised fine-tuning on conversations that contain a tool call and a tool result, so that the model learns to emit the harness's format. Two details decide whether it works. The training conversations use *exactly* the system text that `TinyLMBackend` renders at inference, because a format learned under one system prompt does not transfer to another. And the questions mix `+`, `-` and `*`:

```python
import json, random
from llm.agent import TinyLMBackend, Tool, ToolRegistry
from llm.agent.tools import safe_eval

calc = Tool("calc", "Evaluate an arithmetic expression.",
            {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
            lambda expression: str(safe_eval(expression)))
reg = ToolRegistry([calc])
system_text = TinyLMBackend.to_chat_messages([], reg.schemas(), "Use the calc tool.")[0]["content"]

def trace(x, y, op):                    # one training conversation; numbers stay plain: the tool does the arithmetic
    expr = f"{x} {op} {y}"
    return [{"role": "system", "content": system_text},
            {"role": "user", "content": f"What is {expr}?"},
            {"role": "tool_call", "content": json.dumps({"name": "calc", "arguments": {"expression": expr}})},
            {"role": "tool_result", "content": str(safe_eval(expr))},
            {"role": "assistant", "content": f"{expr} = {safe_eval(expr)}"}]

rng = random.Random(3)
convs = [trace(rng.randint(0, 99), rng.randint(0, 99), rng.choice("+-*")) for _ in range(600)]
print(convs[0][1]["content"], "->", convs[0][3]["content"])
# What is 30 * 75? -> 2250
```

`sft_train` accepts such conversations directly, and its mask trains only the `tool_call` and `assistant` turns, so the model learns to produce the call and the final answer, never the tool's output. Why the data's range matters is the capstone's most instructive result. If every trace is a small addition (say, of numbers up to 40), the model has never had to copy an operand above 40 into a call, and it learns a rule that fits every trace but is not the one intended: write a familiar-looking expression. Asked about 57 + 68, Chapter 21's 0–40 policy sends `calc("22 + 18")` and faithfully copies the wrong result. The traces here use operands up to 99 (and mix in `-` and `*`, whose answers the model cannot compute itself), so they cover what the agent will be asked. The general name is **shortcut learning**: a model learns the cheapest rule that predicts its training targets, and if the data allows a shortcut, the intended skill is never learned. The lab also skips any `(x, y)` pair in the held-out split, so the agent is graded on sums it never saw in a trace.

## Worked example 🧪

```bash
python3 labs/lab29_capstone.py            # --quick: shortened GRPO / OPD / tool-SFT; about 4 minutes
python3 labs/lab29_capstone.py --full     # the tuned defaults of Chapters 19-20, plus DPO; about 13 minutes
python3 labs/lab29_capstone.py --fresh    # retrain every capstone_* checkpoint
python3 labs/lab29_capstone.py --reuse-labs   # use Labs 19-21's checkpoints where their recorded lineage fits
```

Timings are from a 4-core CPU with the lab running alone. Both modes load the shared checkpoints (`base_nano.pt`, `base_small.pt`, `sft_add_student.pt`, `sft_add_teacher.pt`, `sft_add_nano1000.pt`); if one is missing, `get_add_sft` trains it first (about two minutes for a nano recipe, four and a half for the teacher). A second `--full` run with every checkpoint in place took about 100 s (101.5 s and 107.5 s in two runs), almost all of it the evaluations and the agent's 60 episodes. The lab prints two tables: the **stage table** (what each stage did, what it reused, how long it took) and the **checkpoint comparison table** (the same evaluation applied to every checkpoint, so stages can be compared rather than admired).

### The first five stages

The curation report is Chapter 8's table; in quick mode, 1,500 clean documents plus planted noise:

```
stage                           kept  dropped  planted problems caught
language_filter                 1824      114  non_english:45, spam:69
heuristic_filter                1773       51  spam:6, too_short:45
pii_scrub (rewrites)            1773        0  pii:45
exact_dedup                     1615      158  exact_dup:79, pii:1
minhash_dedup                   1518       97  exact_dup:1, near_dup:32, pii:19
quality_classifier              1514        4  pii:4
decontaminate                   1511        3  contaminated:3
   1,938 raw docs -> 1,511 curated
```

The tokenizer stage prints the reason this course writes arithmetic digit by digit:

```
   vocab 871 (9 specials), 4.04 bytes/token on the curated sample
   a held-out sum: '10 + 46 = 56' is 7 tokens (one per number); '1 0 + 4 6 = 5 6' is 13 (one per digit, the format SFT trains on)
```

The course tokenizer gives 190 of the 199 numbers from 0 to 198 their own token, so in the plain format addition is a 10,000-entry lookup table that a small model can only memorise; one digit per token exposes the columns and the carry (Lab 15: 7 % versus 25 % held-out after the same training). Then the two base models load (`base_nano.pt`: 295,584 non-embedding parameters, perplexity 2.91; `base_small.pt`: 2,361,792, perplexity 1.97), mid-training anneals a copy of the nano base on a 1:4 stories-to-math mix (`held-out MATH loss 1.771 -> 1.576` in 120 steps), and the SFT stage loads the shared checkpoints:

```
   reused sft_add_student.pt: nano model, 500 labelled sums, 2000 steps
   reused sft_add_teacher.pt: small model, 4000 labelled sums, 1200 steps
```

The student's 500 labels are deliberately few. The course's measurements (Chapters 15 and 19) put nano's held-out accuracy at 48 % after 2,000 steps on them, and *more* SFT on the same labels makes it worse (36.5 % after 3,500 steps): the model starts memorising its 500 sums. That plateau is where a pipeline has run out of labels and the later stages earn their place.

### Full mode: the stage table

```
| stage | what happened | seconds |
|---|---|---:|
| 0. corpus and curation report (Chapter 8) | 7,743 raw -> 6,045 docs | 2.9 |
| 1. tokenizer (Chapter 2) | vocab 871, 4.04 bytes/token | 0.0 |
| 2. base models: pretrain or load (Chapter 10) | base_nano ppl 2.91, base_small ppl 1.97 | 1.1 |
| 3. mid-training anneal on a math-heavy mix (Chapter 13) | 120 anneal steps on stories:math = 1:4, math loss 1.771 -> 1.576 | 7.1 |
| 4. SFT on digit-by-digit sums with replay (Chapter 15) | reused sft_add_student.pt (nano, 500 labels) and sft_add_teacher.pt (small, 4,000 labels) | 0.1 |
| 5. DPO on verifier-built pairs (Chapter 17) [--full only] | 354 pairs, 300 steps, final pair accuracy 0.88 | 54.3 |
| 6. GRPO on unlabelled prompts with a verifier (Chapter 19) | 300 steps × 8 prompts × 16, reward 0.50 -> 0.63, 50% groups skipped | 148.9 |
| 7. on-policy distillation from the small teacher (Chapter 20) | 400 steps × 16 prompts × 4, rKL 0.29 -> 0.09 | 281.5 |
| 8. evaluate every checkpoint on the same held-out sums (Chapter 23) | 8 checkpoints × 200 held-out sums | 65.6 |
| 9. a small-model agent calls a calculator and copies its result (Chapters 21, 24) | tool-SFT 1500 traces, 1000 steps, loss 12.62 -> 0.01; tool called 60/60, correct 50/60 | 222.4 |
```

GRPO's per-step reward jumps around (`reward 0.233 | acc 0.13 | ... | skipped 0.88` at step 100, `0.842` at step 200), because each step sees only 8 prompts; the mean over the first and last 30 steps (0.50 → 0.63) is the trend. Half of all groups were skipped: all 16 samples were right, or all were wrong, so the group-relative advantage was zero and the group carried no signal (Chapter 19).

### Full mode: every checkpoint on the same held-out sums

```
| stage | checkpoint | model | greedy | 95% CI | sampled | pass@8 | perplexity |
|---|---|---|---:|---|---:|---:|---:|
| base | base_nano.pt | nano | 0.010 | [0.00, 0.03] | 0.001 | 0.01 | 2.91 |
| mid | capstone_mid_full.pt | nano | 0.005 | [0.00, 0.01] | 0.001 | 0.01 | 2.86 |
| sft | sft_add_student.pt | nano | 0.480 | [0.41, 0.55] | 0.476 | 0.65 | 2.71 |
| dpo | capstone_dpo_full.pt | nano | 0.495 | [0.43, 0.56] | 0.487 | 0.66 | 2.71 |
| grpo | capstone_grpo_full.pt | nano | 0.635 | [0.56, 0.70] | 0.603 | 0.69 | 2.72 |
| opd | capstone_opd_full.pt | nano | 0.575 | [0.51, 0.65] | 0.557 | 0.75 | 2.73 |
| teacher | sft_add_teacher.pt | small | 0.835 | [0.79, 0.89] | 0.620 | 0.93 | 1.90 |
| nano1000 | sft_add_nano1000.pt | nano | 0.940 | [0.91, 0.97] | 0.841 | 0.95 | 2.71 |

   one held-out sum through every checkpoint: 'What is 6 2 + 3 5?' (answer 97)
      base     -> '+ 78 = 78'
      mid      -> '+ 3 = 3'
      sft      -> '6 2 + 3 5 = 9 9'
      dpo      -> '6 2 + 3 5 = 9 7'
      grpo     -> '6 2 + 3 5 = 9 7'
      opd      -> '6 2 + 3 5 = 9 7'
      teacher  -> '6 2 + 3 5 = 9 8'
      nano1000 -> '6 2 + 3 5 = 9 7'
```

"Greedy" is the accuracy of the single most likely answer on all 200 sums, with a bootstrap 95 % interval (Chapter 23); "sampled" is the average accuracy of 8 answers drawn at temperature 1 on the first 100 sums, and pass@8 (Chapter 19's pass@N) the fraction of those 100 where at least one of the 8 is right. A rise in greedy accuracy with little change in pass@8 means the model already *could* produce the answer and now prefers it (sharpening); a rise in pass@8 means it can now reach answers it could not reach before (expansion). Read the table one row at a time.

**Base and mid** continue the question as a Storyland document. Mid-training did its own job (math-text loss 1.771 → 1.576), but annealing on text with numbers does not teach the question-answer format; that is SFT's job, so mid-training is a measured side branch here.

**SFT** takes held-out accuracy from 1 % to 48 % and *lowers* Storyland perplexity from 2.91 to 2.71. Replay is why: every SFT step also trains on a few windows of pretraining text, so the model keeps what it knew while it learns the new task. Without replay, a nano SFT run on 4,000 labels in Chapter 15 sent perplexity from 2.94 to 767.5. A perplexity that rises through post-training is catastrophic forgetting, not an inevitable cost of post-training, and replay removes it.

**DPO** moves accuracy from 48 % to 49.5 %, well inside the interval. Its verifier-built pairs (one correct and one incorrect sample per prompt) came from only 354 of 1,500 prompts; on 461 all four samples were right and on 685 all were wrong. The policy learns to separate its own pairs (pair accuracy 0.88) without that transferring to new sums. When a checker exists, online RL uses it better; DPO's niche is preference data no program can grade (Chapter 17).

**GRPO** lifts held-out accuracy from 48 % to 63.5 %, and the two intervals do not overlap. It used no labels: 2,000 unlabelled training-split prompts and `strict_verify` as the reward. Most of the gain is sharpening (greedy +15.5 points, sampled +12.7, pass@8 +4): the student could often reach the right sum among its samples, and RL taught it to prefer that answer. GRPO works from this start because the student is right about half the time, so half the groups contain both right and wrong samples. Two controls from Chapter 19 bound the claim: from a 300-label student that is right 22 % of the time, the same run reaches only 25.5 % (69 % of groups skipped as all-wrong), and from an SFT model that was merely under-trained, 300 more SFT steps beat 300 GRPO steps (58.5–73 % versus 56 %). RL wins here because this SFT run has used up what its labels can teach.

**OPD** lifts the student from 48 % to 57.5 % by sampling its own answers and asking the small teacher (83.5 %) for a per-token opinion; the reverse KL fell from 0.29 to 0.09. It used 25,600 samples to GRPO's 38,400 and has the largest pass@8 of the post-trained rows (0.65 → 0.75): the teacher's per-token signal also taught answers the student could not reach before. Chapter 20 has the fair comparison: at about 5,000 samples each OPD and GRPO gained about the same (54.5 % and 53.5 %), and from the 22 % student, where GRPO's reward is mostly zero, OPD won clearly (32.5 % against 25.5 %).

**The reference rows** put the gains in proportion. The teacher is a larger model given 4,000 labels. `nano1000` is the *same* nano model given 1,000 labels instead of 500, and it reaches 94 %, more than any post-training stage added. When labels are available they are the cheapest signal there is; GRPO and OPD are what you do when they are not. On `6 2 + 3 5` the SFT student writes `9 9`, four later checkpoints the correct `9 7`, and the teacher `9 8`: a teacher right 83.5 % of the time is still wrong on some sums, and a distilled student can inherit those errors.

Every post-trained nano row keeps its perplexity between 2.71 and 2.73: GRPO and OPD, which have no replay of their own, cost no measurable fluency in 300–400 steps.

### Quick mode

Quick mode runs GRPO for 120 steps and OPD for 100 (instead of 300 and 400), tool-SFT for 400 steps on 600 traces (instead of 1,000 on 1,500), skips DPO and the sampled metrics, and asks the agent 30 questions instead of 60:

```
| 6. GRPO on unlabelled prompts with a verifier (Chapter 19) | 120 steps × 8 prompts × 16, reward 0.54 -> 0.59, 52% groups skipped | 55.6 |
| 7. on-policy distillation from the small teacher (Chapter 20) | 100 steps × 16 prompts × 4, rKL 0.29 -> 0.24 | 65.3 |
| 9. a small-model agent calls a calculator and copies its result (Chapters 21, 24) | tool-SFT 600 traces, 400 steps, loss 12.62 -> 0.02; tool called 30/30, correct 19/30 | 73.8 |

| stage | checkpoint | model | greedy | 95% CI | sampled | pass@8 | perplexity |
|---|---|---|---:|---|---:|---:|---:|
| sft | sft_add_student.pt | nano | 0.480 | [0.41, 0.55] | - | - | 2.71 |
| grpo | capstone_grpo_quick.pt | nano | 0.530 | [0.47, 0.59] | - | - | 2.71 |
| opd | capstone_opd_quick.pt | nano | 0.505 | [0.44, 0.57] | - | - | 2.72 |

12/12 checks passed in 227.7s
```

The shortened stages move in the right direction (53 % for GRPO and 50.5 % for OPD, from 48 %; the agent answers 19 of 30), but their intervals overlap the start: quick mode shows the pipeline working, the full run shows the size of each effect. Chapter 23's rule applies to your own work too: a difference smaller than the interval is not a result yet.

### The agent

The finale is the small model, tool-SFT'd on 1,500 mixed `+ - *` traces for 1,000 steps (loss 12.62 → 0.01), driving the agent loop of Chapter 24 on 60 held-out additions that appear in no trace:

```
   tool-SFT: 1500 mixed + - * traces of ~189 tokens, 1000 steps, loss 12.618 -> 0.008
   TinyLM transcript (a held-out sum):
      USER: What is 52 + 86?
      ASSISTANT:
        -> call calc({"expression": "52 + 86"})
        <- result: 138
      ASSISTANT: 52 + 86 = 138
      [done after 2 turns, 1 tool calls]
   one it got wrong:
      USER: What is 65 + 96?
      ASSISTANT:
        -> call calc({"expression": "65 + 96"})
        <- result: 161
      ASSISTANT: 65 + 96 = 163
      [done after 2 turns, 1 tool calls]
   tool calls with the question's exact expression: 60/60
   on 60 held-out sums the agent called the tool 60/60 times, copied the tool result 50/60 times and answered correctly 50/60 times (28s)
```

The trained model now produces the shape of the scripted reference transcript on its own. It emits a well-formed tool call with the question's operands, the harness parses it and runs `safe_eval("52 + 86")` in its sandbox, `138` comes back as a `tool_result` turn, and the model's second turn copies it. The model never adds: the number in its answer is the number the tool returned. It called the tool on every question and was right on 50 of 60 (83 %), and every correct answer is the copied tool result. All ten failures look like the second transcript: the call was right and the right number was in the context, and the final turn wrote a different one (163 for 161). Copying is learned, but not perfectly; in quick mode, after 400 steps on 600 traces, the same question got `65 + 96 = 119`, a number of the model's own.

Two controls explain the design of this stage. With traces of small additions only (numbers up to 40, where the answer can be computed from the question), the same small model, asked additions with operands from 41 to 99, answered *none* of them correctly. Lab 21 finds the cause: such a policy calls the tool on 98 % of questions and copies its result (a calculator that lies by +10 fools it 92 % of the time), but it sends the wrong expression; trained on additions with operands 0–99 instead, it gets 93 % right. And the nano model cannot run this stage at all: a trace is about 190 tokens and nano was pretrained with a 128-token context; extending its RoPE tables to 512 positions (Chapter 13) and then tool-SFT'ing it left it calling the tool with wrong operands and never answering correctly. One more measured detail: starting tool-SFT from the add-SFT teacher instead of the small base model was *worse* at 400 steps (27 of 60 correct against 40 of 60), possibly because its training on spelled digits (`5 2 + 8 6`) competes with the tool format's plain numbers (an untested guess; 60 questions give intervals of about ±12 points). Tool-SFT teaches the protocol and, with the right data, the habit of reading the tool; agentic RL (Chapter 21) would then reward the outcome directly. Throughout, the harness of Chapter 27 kept the loop bounded, the call validated and the execution sandboxed, and recorded a transcript so that a verifier, not the model, has the last word.

The report is saved to `runs/capstone_report_{quick,full}.md` and the figure to `figures/generated/lab29_capstone.png` (greedy accuracy with intervals per checkpoint on the left, seconds per stage on the right).

## The scale-up map

Everything in the lab has a counterpart in a frontier run. The figure `29_scale_map.svg` is the table; this section walks its columns.

### What nanochat's $100 run does differently

**nanochat** (Karpathy, October 2025) is the closest public relative of this course: one repository that trains a tokenizer, pretrains a Transformer, mid-trains, SFTs, optionally runs a little RL, evaluates, and serves a chat UI, in about four hours on 8×H100 for roughly $100. Set against Lab 29, the differences are instructive because they are *not* differences of kind:

- **Data volume.** TinyLM's whole corpus is about 0.4 million Storyland tokens, which the small base model passes over roughly eight times (700 steps × 32 × 128 tokens); nanochat streams about eleven billion FineWeb-Edu tokens (Chapter 9) from disk shards through the same kind of packed-window loader, with the tokens-per-parameter ratio chosen from a scaling rule (Chapter 9).
- **Tokenizer.** Its own byte-level BPE with 2¹⁶ = 65,536 entries; ours saturates at 871 because Storyland has 401 distinct chunks.
- **Model and optimizer.** ~560M parameters in a decoder block of the same family as the one you built (pre-norm, RoPE; the attention and MLP details differ, and the repository's `gpt.py` is the place to see how), Muon for the matrices and AdamW for the rest, in bfloat16; its speedrun lineage (modded-nanogpt) reached a GPT-2-grade result in a reported ~1.35 minutes on 8×H100 by April 2026 with Muon, FlashAttention-3, an FP8 head and multi-token prediction.
- **Parallelism.** Data parallelism across eight GPUs with an all-reduce per step (Lab 11 did this across two CPU processes).
- **Evals.** A fixed suite (a CORE-style aggregate, ARC, GSM8K, HumanEval, MMLU) on every checkpoint: the capstone's table with better questions.
- **Post-training.** SFT and a little RL on GSM8K; no preference stage, no distillation, no safety training. A $100 model is a research artefact, not a product.

nanochat is Lab 29 with some 10⁴ times the data, about 200 times the parameters, real benchmarks and a GPU. Every function name maps.

### What changes at 1B, 10B and 100B+

**Data volume and curation infrastructure.** At 1B parameters a compute-optimal run wants tens of billions of tokens and an over-trained one (Chapter 9) hundreds of billions; deduplication and quality classification become a cluster job over a shard store, with MinHash (Chapter 8) at petabyte scale. At 10B+ the mix is engineered: tuned source weights, a curriculum, decontamination against every eval you will report, synthetic rephrasing (Nemotron-CC, FineInstructions). At the 10T+-token horizon the 2026 evidence is that diversity beats aggressive filtering and that curation pipelines are themselves being evolved by models.

**Tokenizer size.** 32k–128k vocabularies at 1–10B, 128k–256k at the frontier, trained on a sample of the actual pretraining mix, with digit chunking and code-whitespace merges deliberately designed. The rule from Chapter 2 holds: the tokenizer and the mix are designed together.

**Precision, optimizer and architecture.** FP8 training is the 2026 default at scale; NVFP4 recipes are reported validated on multi-trillion-token runs to ~120B, MXFP4 pretraining is under study, and Hadamard rotations keep FP4 stable. Muon is mainstream (Kimi K2, GLM-4.5/5 and DeepSeek-V4 report using it), with the commonly cited ≈2× compute-efficiency over AdamW and a July 2026 study reporting it matches or beats AdamW on hybrid Mamba-attention MoE models. At 100B+ the model is a mixture of experts: DeepSeek-V4 (~1.6T parameters) keeps DeepSeekMoE and MTP, adds compressed sparse attention for million-token context and replaces plain residuals with manifold-constrained hyper-connections. Chapter 12 built the MoE block; what changes is that expert placement becomes a networking problem.

**4-D parallelism.** Chapter 11's taxonomy becomes the daily job: tensor parallelism inside a node, pipeline across nodes, expert parallelism for the MoE layers, data parallelism over everything, context parallelism for long sequences; 40 % MFU is a good large-run number and 50 % exceptional (Chapter 9), and fault tolerance is a feature. The loop of Chapter 10 is unchanged in shape.

**Evaluation infrastructure.** From a table on every checkpoint to a service: held-out internal evals, contamination checks on every source, agentic benchmarks (SWE-bench Verified, Terminal-Bench) in containers, and, after the 2026 audits (flawed tests in a majority of hard SWE-bench Verified tasks; BenchJack's benchmark exploits), a standing effort to audit the benchmarks themselves.

**RL infrastructure with async rollouts.** Chapter 19's `grpo_step` samples, scores and updates in one process. At scale the sampler is a separate inference fleet with paged KV caches running **async rollouts** (generation runs continuously on its own workers and the trainer consumes finished trajectories as they arrive), with a small policy lag (corrected by the clipped ratio you implemented), and agentic environments (Chapter 21) are containers started per episode; AgentRL, SkyRL-Agent, verl and rollout-as-a-service are the 2026 frameworks. The algorithmic fixes (DAPO, Dr. GRPO, GSPO, adaptive rollouts) address the problems the capstone's GRPO log already shows at toy scale: groups whose samples all score the same carry no signal (half of them, in Lab 29), and the policy's entropy falls as it sharpens. On-policy distillation from a large teacher (Chapter 20) is reported 10–30× cheaper than RL for comparable gains; the capstone's own measurement is more modest (about equal per sample when the student is right half the time, clearly better when it is mostly wrong), which is the shape of the published argument: OPD's advantage grows as RL's reward gets sparser.

**Safety.** Absent from the lab and from nanochat, mandatory in a product: a model spec (Chapter 22), RLAIF, refusal training, red-teaming, agentic-autonomy evals, interpretability as audit. The harness of Chapter 27 is the last line, not the first.

### What does not change

The next-token loss, byte-level BPE, the pre-norm block with RoPE, GQA and SwiGLU, the KV cache, loss-masked SFT, a KL-anchored preference loss, group-relative advantages, a verifier as the reward. Every function you called in Lab 29 has a name in a frontier codebase; what scales is the data, the infrastructure around each function, and the number of people whose whole job is one row of the map.

## A reading plan for staying current

The field moves monthly and most of what moves is engineering, so a **reading plan** is a habit, not a list. The one that works for practitioners in 2026:

1. **Primary sources first.** Read each major open-weight tech report in full (DeepSeek-V4, Kimi K3, GLM-5.x, Qwen3.x, gpt-oss, Gemma 4, Llama 4) and map its sections onto this course's chapters; a section with no chapter is what to learn next.
2. **One reference per stage**, replaced when a better one appears: FineWeb/DCLM/Nemotron-CC for data; Muon for optimisation; DeepSeekMoE, NSA/DSA and the hybrid SSM papers for architecture; DPO and rubric rewards for preferences; GRPO, DAPO, Dr. GRPO, GSPO for RL; the Thinking Machines blog for OPD; the SWE-bench Verified audit for evals; the Anthropic harness posts and the context-rot papers for agents.
3. **Aggregators as pointers** (Turing Post, Cameron Wolfe's surveys, the open-weight comparison pages, InfoQ): use them to find primary sources, and say "reported" when you repeat something you only read there.
4. **Reproduce one claim a month at toy scale.** Does clip-higher raise entropy? Does OPD beat rejection-sampling SFT at equal budget? Does a longer context hurt the agent? The library is built for this; it is the only reading method that produces understanding rather than familiarity.
5. **Read the code.** nanochat and modded-nanogpt for training; verl and SkyRL for RL infrastructure; the MCP and A2A specifications for agents; compare each with the file in `llm/`.

## What you can now do

A checklist to tick honestly.

- [ ] Compute a perplexity by hand from a bigram table (Ch. 1); train a byte-level BPE tokenizer and measure bytes/token (Ch. 2).
- [ ] Draw a Transformer block from memory, count its parameters, implement GQA attention with RoPE that matches PyTorch (Ch. 5–6); generate with a KV cache and explain every sampling knob (Ch. 7).
- [ ] Run a curation pipeline with dedup, a quality classifier and decontamination, and read its report (Ch. 8); size a model and its data for a budget and read a loss curve (Ch. 9).
- [ ] Pretrain with AdamW or Muon, with warmup, a schedule, clipping, checkpointing and resume (Ch. 10); explain the parallelisms (Ch. 11); build an MoE layer (Ch. 12); anneal and extend context (Ch. 13).
- [ ] Turn a base model into an assistant with loss-masked SFT or LoRA (Ch. 15); design a labeling task and measure agreement (Ch. 16).
- [ ] Train a reward model and run DPO (Ch. 17); derive the policy gradient and PPO's clip (Ch. 18); implement GRPO with a verifiable reward and its 2026 fixes (Ch. 19).
- [ ] Distil on-policy and say when it fails (Ch. 20); train a policy over multi-turn tool use (Ch. 21); run RLAIF against a written constitution (Ch. 22).
- [ ] Build an eval harness with confidence intervals, a contamination check and a position-bias check (Ch. 23).
- [ ] Write an agent loop with tools, a permission gate and hooks; manage a context budget; write an MCP server and client (Ch. 24–26).
- [ ] Build a harness whose sessions resume from files and whose "done" is decided by tests (Ch. 27); choose, measure or decline a multi-agent pattern (Ch. 28).
- [ ] Run the whole pipeline in one script, read the table of every checkpoint on held-out questions (intervals included), say which stage did what and which control bounds each claim, and read a 2026 model card knowing which chapter built each term and what changes at scale.

## Try it yourself ✍️

1. **Reverse the answer.** Writing the answer's digits in reverse (`2 3 + 4 5 = 8 6`) raised held-out accuracy from 25 % to 81 % at equal training in Lab 15 (though Chapter 15 shows that which digit format wins depends on details such as the system prompt). Build a 500-label student in that format (copy the `"student"` recipe of `pipeline.get_add_sft`, reverse the answers, adapt the grader) and re-run stages 6–8. Does GRPO still add 15 points, or does a better start leave less to sharpen?
2. **A start that is mostly wrong.** Train a 300-label student (`ADD_SFT_RECIPES` takes a new entry) and run GRPO and OPD from it. Watch the `skipped` column: Chapter 19 measured 69 % of groups skipped and a gain of 3.5 points for GRPO, and Chapter 20 10.5 points for OPD. Do you reproduce the gap?
3. **Equal budgets, then a chain.** Give OPD 600 steps (38,400 samples, GRPO's budget) and compare again. Then run OPD from the GRPO checkpoint: does the second stage add anything? (The course has not measured this.)
4. **Teach the shortcut.** Replace the mixed `+ - *` traces of stage 9 with additions of numbers up to 40, retrain, and count tool calls, correct expressions, copied results and correct answers on the held-out additions. Then add back 10 % of traces with operands from 41 to 99. How much coverage does it take before the calls are right?
5. **Reuse across labs.** After Labs 19–21, run the capstone with `--reuse-labs`: it then takes Lab 19's GRPO, Lab 20's OPD and Lab 21's tool-SFT checkpoints when their recorded parent (or tool listing) matches, and prints that lineage. Which rows of the table change, and are the changes larger than their intervals? Why does the lab check a parent's name *and* modification time for its own files but only the name for other labs' files?
6. **Your own scale-up row.** Pick a 2026 open-weight tech report and fill in one column of the scale-up map with the numbers it states; mark every number you could not find.

## Check yourself ✅

<details><summary>1. Why does the capstone reuse checkpoints, and what could go wrong if it reused them blindly?</summary>

Reuse makes the pipeline cheap to re-run and resumable after a failure. Blind reuse breaks the lineage: a GRPO checkpoint trained from one SFT model would be reported as an improvement over a different one. Every `capstone_*` file records its parent (name plus modification time), and the script reuses it only when that parent is the checkpoint the current run is using; otherwise it retrains.
</details>

<details><summary>2. Storyland perplexity is 2.91 for the base model and 2.71–2.73 for every post-trained nano checkpoint. What keeps it there, and what would you expect without it?</summary>

Replay: the shared SFT checkpoints were trained with pretraining text mixed into every step (`replay_weight=0.5`), so fine-tuning on sums did not overwrite what the model knew about stories. Without replay, Chapter 15 measured a nano SFT run (4,000 labels, 1,200 steps) sending perplexity from 2.94 to 767.5, which is catastrophic forgetting.
</details>

<details><summary>3. GRPO took the student from 48 % to 63.5 % with no labels. Why does it work from this start, and why would 500 more labels still be the better buy?</summary>

The student is right about half the time, so half the groups of 16 samples mix right and wrong answers and have a non-zero group-relative advantage; GRPO raises the probability of the accepted answers, mostly sharpening what the model could already sample (pass@8 only 0.65 → 0.69). From a student right 22 % of the time most groups are all wrong and GRPO gains little (25.5 %). The same nano model given 1,000 labels reaches 94 %: a label carries the full answer, a verifier about one bit per sample, so RL is for when labels have run out, not a substitute for them.
</details>

<details><summary>4. Trained on tool traces for small additions (operands up to 40), the small model called the calculator and still got all 60 test additions (operands 41–99) wrong. Trained on mixed + - * traces with operands up to 99, it answered 83 % right. Why?</summary>

Shortcut learning, through missing coverage. The 0–40 policy does read the tool (Lab 21's lying calculator fools it 92 % of the time), but it had never copied an operand above 40 into a call, so it learned to write a familiar-looking expression: asked 57 + 68 it sends `calc("22 + 18")` and copies that wrong result. Traces whose operands span 0–99 make copying the question's numbers the only rule that fits the data; Lab 21's addition-only 0–99 control gets 93 %, so the range of operands, not the mix of operations, is what mattered.
</details>

<details><summary>5. Name three things nanochat does differently from Lab 29, and the stage that changes most in <em>kind</em> rather than size at 100B+.</summary>

nanochat streams ~10⁴× more data from FineWeb-Edu shards, uses a 65,536-entry tokenizer, and trains a ~560M-parameter model with Muon in bfloat16 across eight GPUs, evaluated on real benchmarks (with no preference stage, distillation or safety training). At 100B+ RL infrastructure changes in kind: the sampler becomes a separate inference fleet with async rollouts, the trainer tolerates a policy lag corrected by the clipped ratio, and environments are containers started per episode.
</details>

## Key takeaways

- The whole pipeline fits in one script because every stage loads a checkpoint and saves one; checkpoint reuse and the lineage rule make it re-runnable without mixing up which model descends from which.
- The table of every checkpoint on the same held-out questions, with intervals, is the deliverable; a stage's own training log is a diagnostic.
- On held-out digit-by-digit sums each stage does its job: SFT 1 % → 48 % with perplexity kept by replay, GRPO 48 % → 63.5 % with no labels, OPD from a stronger teacher 48 % → 57.5 %, DPO on verifier-built pairs within noise.
- Controls bound every claim: more SFT on the same labels overfits (36.5 %), GRPO from a mostly-wrong start gains little, and 1,000 labels (94 %) still beat every post-training stage.
- A tool-using agent needs a context that holds the trace and data that cannot be answered without the tool: tool-SFT on mixed `+ - *` traces gives 60/60 tool calls and 50/60 correct copied answers; addition-only data gives no correct answers.
- What changes at 1B → 100B+ is data volume, tokenizer size, FP8/FP4 and Muon, MoE, 4-D parallelism, eval infrastructure, async RL and safety; the loss, the block, the mask, the KL anchor, the group baseline and the verifier stay.

## Going deeper

- 🆕 Karpathy, A. *nanochat* (October 2025), https://github.com/karpathy/nanochat ; Jordan, K. *modded-nanogpt* (2024–2026), https://github.com/KellerJordan/modded-nanogpt . The $100 pipeline and the speedrun lineage; read them file by file against `llm/`.
- Lee, N. et al. "Teaching Arithmetic to Small Transformers" (2023), https://arxiv.org/abs/2307.03381 . Why the digit format and reversed answers decide what a small model can learn about addition.
- 🆕 "SOAP, Muon, and Beyond: Pushing LLM Pretraining Scales" (July 2026), https://arxiv.org/abs/2607.20548 ; PyTorch blog on Muon with DeepSpeed, https://pytorch.org/blog/using-muon-optimizer-with-deepspeed/
- 🆕 DeepSeek-AI, *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence* (2026), https://arxiv.org/abs/2606.19348 ; discussion at https://www.lmsys.org/blog/2026-04-25-deepseek-v4/
- 🆕 MXFP4 pretraining on native FP4 hardware (2026), https://arxiv.org/abs/2605.09825
- 🆕 Data at the 10T+ horizon: FineInstructions (2026), https://arxiv.org/abs/2601.22146 ; DataEvolve (2026), https://arxiv.org/abs/2603.14420
- 🆕 RL infrastructure: AgentRL (2025), https://arxiv.org/abs/2510.04206 ; verl agentic RL docs, https://verl.readthedocs.io/en/latest/start/agentic_rl.html ; Turing Post, "Reasoning RL in 2026", https://www.turingpost.com/p/reasoning-rl-in-2026
- 🆕 Thinking Machines, "On-policy distillation" (October 2025), https://thinkingmachines.ai/blog/on-policy-distillation/ ; "Rethinking On-Policy Distillation" (2026), https://arxiv.org/abs/2604.13016

---

← [Chapter 28](28-multi-agent-systems.md) · [Course home](../README.md) · [Appendix A](A-math-refresher.md) →
