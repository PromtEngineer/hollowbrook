# Chapter 23: Evaluation

**Part III · ~2.5 hours · Prerequisites: Chapters 1, 15, 17, 19**

> 🎯 Goal: Build an eval harness and explain why benchmark numbers mislead.
> 🧪 Lab: `labs/lab23_evals.py` · 🎛️ Interactive: none for this chapter (`interactive/19_grpo_simulator.html` shows why a verifier's 0/1 is the same object as an exact-match eval)

## Why this matters

You now have a shelf of TinyLM checkpoints: base models of two sizes, the shared Part III students and teacher, and the DPO, GRPO, distilled, tool-using and constitution-aligned models built on them. Which is best? The question sounds simple and every part of it is a trap. "Best at what" has to be a task with a checkable answer, or a judge, and judges have biases. The number you get has an error bar, and with a few dozen items the error bar is wider than the differences you are trying to see. The items may have leaked into training, in which case the score measures memory rather than skill; in 2026 this was reported to have happened to the most-cited coding benchmark in the field. And an agent can score well by gaming the grader rather than solving the task. **Evaluation** is the discipline of producing numbers that survive these traps, and it is what every other chapter's claims rest on: "GRPO raised held-out accuracy from 0.48 to 0.635" (Chapter 19) is only a fact because the eval was clean (test-split sums never trained on), large enough (200 items), and measured the right thing. In this chapter you build the harness, run every checkpoint through it with confidence intervals, plant a contamination and watch it inflate a score, and catch a biased judge with a two-line test.

## The idea in pictures 📐

![The evaluation pyramid](../figures/23_eval_pyramid.svg)

The figure stacks the four kinds of measurement the library supports. At the bottom, **perplexity** on held-out text: every token in the text is a scored prediction, no generation is needed, the number is exact, and it is comparable only between models that share a tokenizer (Chapter 2). It is the cheapest and most reliable number, and it is a *training* signal: a model can have lower perplexity and be worse at every task you care about. One layer up, **exact-match** and **unit-test** evals: generate one answer per item and let a program grade it. This is the verifiable reward of Chapter 19 reused as a metric, and it needs a task whose answer can be checked. Above that, **LLM-as-judge**: for open-ended answers, ask a model which of two answers is better; it scales to anything but inherits the judge's biases. At the top, **agentic evals**: run whole trajectories in a sandbox and check the outcome (did the tests pass, did the file get written), the closest to what a deployed agent does and the slowest, most expensive and highest-variance number. The arrows on the sides say the trade: going up buys relevance and costs items, so the error bars widen and the gaming risk grows. The red band at the bottom names the three things that break every layer, and the lab exercises each.

```mermaid
flowchart LR
    D["write eval items<br/>(prompt, checkable answer)"] --> C["contamination_check<br/>against training data"]
    C --> R["run every checkpoint<br/>(greedy, fixed max tokens)"]
    R --> B["bootstrap_ci per task<br/>and overall"]
    B --> T["one table:<br/>runs/eval_report.md"]
    T -->|"gap < CI width"| M["add items or accept<br/>'not distinguishable'"]
    T -->|"gap > CI width"| K["a real difference"]
    J["judge_pairwise for<br/>open-ended items"] --> P["position_bias_check<br/>(swap A and B)"]
    P --> B
```

Read the flow as the lab's order of operations: items first, contamination check before any model runs, deterministic decoding so a rerun gives the same number, a confidence interval on every accuracy, and a decision rule for reading the table. The judge branch joins the same table once its position bias has been checked.

An analogy: a benchmark score is a medical test result. The test has a false-positive rate (contamination), a sample size (the error bar), and it can be gamed by studying for the test rather than getting healthy. Its limit: a medical test is calibrated against a ground truth; for most of what people want from language models, there is no ground truth to calibrate against, which is why the field keeps building new benchmarks.

## The idea in code

The library file is `llm/evals.py` (about 210 lines). Imports for this chapter:

```python
import torch
from llm import tasks
from llm.evals import (perplexity, eval_tasks, bootstrap_ci, judge_pairwise, position_bias_check,
                       rule_based_judge, contamination_check, compare_checkpoints)
from llm.data import decontaminate
from llm.model import TinyLM
from llm.pipeline import get_tokenizer, get_tokens, run_path
```

### Perplexity

```python
tok = get_tokenizer()
_, val_tokens = get_tokens(tok)                              # held-out Storyland stream, (N,) ids
model = TinyLM.load(run_path("base_small.pt"))
print(perplexity(model, val_tokens, batch_size=8, seq_len=128, n_batches=10))   # 1.98 for base_small.pt
```

`perplexity` is `exp` of the mean next-token loss over fixed random windows of the stream (same windows every call, so it is reproducible). Read the number as "the model is as unsure as if it were choosing uniformly among this many tokens". It is a fine way to compare two pretraining runs on the same data; it says nothing about whether the model can add.

### Exact-match accuracy, with an error bar

```python
eval_set = tasks.make_examples(200, seed=2, tasks=["add"], split="test")   # held-out sums: never in any training set
print(eval_set[0].prompt, "->", eval_set[0].answer)          # What is 1 0 + 4 6? -> 1 0 + 4 6 = 5 6
model = TinyLM.load(run_path("sft_add_student.pt"))          # the shared Part III student (500 labelled sums)
res = eval_tasks(model, tok, eval_set, max_new_tokens=24)    # greedy decoding, 24 new tokens
print(res.accuracy)                                          # 0.48
lo, hi = bootstrap_ci(res.correct)
print(round(lo, 2), round(hi, 2))                            # 0.41 0.55
print(res.samples[1])                                        # ('What is 7 4 + 8 7?', '7 4 + 8 7 = 1 6 1', True)
```

`eval_tasks` asks every question through the chat template at temperature 0, grades with `tasks.verify` (the same function that was the reward in Chapter 19), and keeps the per-item 0/1 scores. `bootstrap_ci` resamples those scores with replacement 1,000 times and reports the central 95% of the resampled means. The formula for a rough half-width is:

```
half-width ≈ 1.96 · sqrt( p (1 − p) / n )        (≈ 1 / sqrt(n) when p ≈ 0.5)
```

Read this as: with 100 items the interval is about ±0.10 wide, so two models at 0.62 and 0.58 are not distinguishable; to see a 0.05 gap reliably you need around 400 items, and to see a 0.02 gap around 2,500. The lab prints this table for real.

### Contamination

**Contamination** is overlap between evaluation items and training data. The GPT-3 and Llama reports checked it with word n-grams: an eval item is contaminated if any run of `n` consecutive words in it also appears in the training set. The library has both directions:

```python
train_docs = [{"text": "Reverse the word: kite etik"}, {"text": "Mia had a red kite."}]
print(contamination_check(train_docs, ["Reverse the word: kite"], n=4))   # 1.0: it leaked
print(contamination_check(train_docs, ["Write in capitals: boat"], n=4))  # 0.0
kept = decontaminate(train_docs, ["Reverse the word: kite"], n=4)          # training-side: drop the doc
print(len(kept))                                                           # 1: the leaked document is gone
print(contamination_check([{"text": "Reverse the word: boat taob"}], ["Reverse the word: kite"], n=3))  # 1.0, but NOT a leak
```

`n` matters in both directions. With `n=13` (the GPT-3 and Llama reports' choice) a four-word prompt can never match. With a small `n`, *templated* prompts are flagged even when they did not leak: the last line reports 1.0 because "reverse the word" is three words shared by every reversal item, clean or not, which is a false positive, not contamination (`contamination_check`'s docstring warns about this). The lab therefore runs the check on story-QA items of about 45 words with `n=13`, where a match means a real leak. The check catches verbatim leaks only; paraphrased leaks (the same problem in different words, the same code with renamed variables) are the 2026 problem, discussed below.

### LLM-as-judge and the swap test

```python
ex = tasks.TaskExample("add", "What is 3 + 4?", "3 + 4 = 7", {"answer": 7})
print(judge_pairwise(ex, "3 + 4 = 7", "3 + 4 = 8", rule_based_judge))          # A
print(position_bias_check(rule_based_judge, ex, "3 + 4 = 7", "3 + 4 = 8"))
# {'forward': 'A', 'swapped': 'A', 'consistent': True, 'position_bias': False}
print(position_bias_check(lambda p, a, b: "A", ex, "3 + 4 = 7", "3 + 4 = 8"))  # a judge that always picks the first
# {'forward': 'A', 'swapped': 'B', 'consistent': False, 'position_bias': True}
```

A **judge** is any function `(prompt, answer_a, answer_b) → "A" | "B" | "tie"`; the library ships a rule-based one so the scaffolding can be exercised without an API. The **swap test** judges `(a, b)` and `(b, a)` and translates the second verdict back: a judge with **position bias** (LLM judges measurably prefer the first answer shown, and some the second) contradicts itself. The other known biases, **length bias** (longer answers win) and **self-preference** (a model prefers its own style), are checked the same way, by controlled pairs; the lab shows a length-biased judge preferring a verbose wrong answer.

### One table for every checkpoint

```python
print(compare_checkpoints([run_path(n) for n in ("base_nano.pt", "sft_add_student.pt", "sft_add_nano1000.pt")],
                          tok, eval_set[:8], max_new_tokens=24))
# | checkpoint | accuracy | perplexity |
# |---|---:|---:|
# | base_nano.pt | 0.00 | 3552.5 |
# | sft_add_student.pt | 0.62 | 2365.8 |
# | sft_add_nano1000.pt | 1.00 | 9670.6 |
```

`compare_checkpoints` loads each path, runs `eval_tasks`, and measures perplexity on the chat-formatted eval items themselves. Read both columns with care: eight items give an accuracy interval of about ±0.35 (the student's 0.62 here is 0.48 on 200 items), and the perplexities run into the thousands, for fine-tuned models too, because the eight items are concatenated into one short stream, mostly special-token structure, and every 128-token window crosses several conversation boundaries; `sft_add_nano1000`, the best adder, has the worst number of the three. The lab builds a richer table on top of it: per-task accuracy, bootstrap CIs, and Storyland perplexity, saved as markdown.

## Worked example 🧪

```bash
python3 labs/lab23_evals.py            # quick: 50 held-out sums + 28 mixed items per checkpoint, about 1.7 min with 27 checkpoints
python3 labs/lab23_evals.py --full     # 200 held-out sums + 70 mixed items, about 4 min with 27 checkpoints
```

The lab evaluates *every* loadable checkpoint in `runs/` (Lab 10's optimizer checkpoints are skipped), so its table depends on which labs you have run, and a row changes whenever the lab that produced that checkpoint is re-run: **the table below is one snapshot, and yours will list different files with different numbers.** (The lab skips a checkpoint that another process is writing at that moment, so it can run while other labs are running.) It first builds the three shared Part III checkpoints if they are missing (`get_add_sft`, a few minutes each the first time). Every item comes from the test split, so no checkpoint in the course was trained on any of them. All numbers below are from the full run on a 4-core CPU.

**(a) Every checkpoint, with error bars.** Two evals per checkpoint, greedy with 24 new tokens: held-out addition on 200 sums (the eval every Part III chapter uses, so these numbers can be checked against the chapters), and a 70-item mix of the seven task types; plus Storyland perplexity on the held-out stream. An excerpt:

```
   27 checkpoints: ['base_nano.pt', 'base_small.pt', 'capstone_dpo_full.pt', ..., 'sft_nano.pt', 'sft_small.pt']
   held-out addition: 200 test-split sums, e.g. 'What is 1 0 + 4 6?' -> '1 0 + 4 6 = 5 6'
   base_nano.pt               base                  add 0.01 [0.00, 0.03]  mix 0.00  ppl(story)     2.9      2s
   base_small.pt              base                  add 0.00 [0.00, 0.00]  mix 0.00  ppl(story)     2.0      7s
   grpo_nano.pt               grpo                  add 0.64 [0.56, 0.70]  mix 0.09  ppl(story)     2.7     71s
   lab17_dpo_student.pt       dpo                   add 0.49 [0.43, 0.56]  mix 0.06  ppl(story)     2.7     75s
   lab20_student300.pt        sft                   add 0.22 [0.17, 0.28]  mix 0.03  ppl(story)     2.7     80s
   lab20_student_opd.pt       distilled             add 0.55 [0.47, 0.61]  mix 0.09  ppl(story)     2.7     84s
   lab21_tool_grpo.pt         agentic-grpo          add 0.01 [0.00, 0.04]  mix 0.03  ppl(story) 79467.3     96s
   lab21_tool_sft.pt          sft-tool-use-mixed    add 0.01 [0.00, 0.04]  mix 0.03  ppl(story) 89181.4    109s
   lab22_aligned.pt           cai-stage1            add 0.56 [0.49, 0.63]  mix 0.14  ppl(story)     1.9    165s
   sft_add_nano1000.pt        sft                   add 0.94 [0.91, 0.97]  mix 0.19  ppl(story)     2.7    180s
   sft_add_student.pt         sft                   add 0.48 [0.41, 0.55]  mix 0.07  ppl(story)     2.7    184s
   sft_add_teacher.pt         sft                   add 0.83 [0.79, 0.89]  mix 0.19  ppl(story)     1.9    192s
   sft_nano.pt                sft                   add 0.01 [0.00, 0.03]  mix 0.21  ppl(story)     2.7    196s
   sft_small.pt               sft                   add 0.04 [0.01, 0.07]  mix 0.27  ppl(story)     1.9    207s
   ...
✅ 1,000 labels beat 500 labels on held-out sums by more than the error bar
✅ every base checkpoint scores below the best post-trained one
   lowest Storyland perplexity: sft_add_teacher.pt (1.90); highest held-out addition accuracy: sft_add_nano1000.pt (0.94)
✅ perplexity and task accuracy rank checkpoints differently
```

(The full table, one row per checkpoint with per-task columns, is in `runs/eval_report.md`. The other rows on this machine were the capstone's checkpoints from Chapter 29, Chapter 21's comparison policies, and Chapter 22's warm start; the capstone's GRPO and DPO checkpoints score exactly what `grpo_nano.pt` and `lab17_dpo_student.pt` score, because they are the same recipes with the same seeds.) Five things to read off it.

*The shared checkpoints reproduce.* `sft_add_student` 0.48, `sft_add_nano1000` 0.94 and `sft_add_teacher` 0.83 are the numbers Chapters 15 and 17–20 quote for the same files (48%, 94% and 83.5%), measured by a different lab on the same 200 sums. `lab22_aligned` scores 0.56 here and 0.56 on Chapter 22's own 150 test prompts. Agreement between two harnesses is the cheapest sanity check an eval has.

*The error bars decide which claims stand.* At n = 200 the intervals are about ±0.07. `grpo_nano` at 0.64 [0.56, 0.70] against its starting point `sft_add_student` at 0.48 [0.41, 0.55]: the intervals do not overlap, so GRPO's gain is real. `lab17_dpo_student` at 0.49 [0.43, 0.56] against the same 0.48: indistinguishable, which is what Chapter 17 reports (DPO on this student moved it by about one point). `lab20_student_opd` at 0.55 [0.47, 0.61] overlaps the student's interval: a gain of 7 points that this eval cannot confirm on its own. And `sft_add_nano1000` (1,000 labels, nano) beats `sft_add_teacher` (4,000 labels, small) by 0.94 to 0.83 with intervals that do not touch, a reminder that "bigger model" is not a ranking rule.

*Perplexity measures forgetting, not skill.* Every checkpoint fine-tuned with replay (Chapter 15's `replay_weight=0.5`) keeps the Storyland perplexity of its base model, 2.7 for the nano family and 1.9 for the small one, whether it adds at 0.94 or 0.01. The tool-use policies of Chapter 21 were trained without replay on long conversation traces, and theirs is 517 to 89,181: they forgot how stories go. So the lowest perplexity in the table (`sft_add_teacher`, 1.90) says nothing about the best accuracy (`sft_add_nano1000`, 0.94, perplexity 2.7), and `base_small` at 2.0 adds at 0.00. Perplexity on the pretraining distribution is a check that post-training did not damage the base; it does not rank capabilities.

*The task mix changes the ranking.* `sft_small.pt` scores 0.04 on held-out addition and has the best mix score in the table, 0.27: its per-task row in the report shows count, reverse and capitals at 1.00. It is Chapter 15's multi-task demo, trained on capitals, reversal, counting and addition: it learned three of the four formats perfectly and addition hardly at all, so it is the best general model in the table and almost the worst adder. The add-only checkpoints top out at 0.19 on the mix. Read a benchmark's task mix before reading its number.

*Prompt mismatch shows up as a near-zero.* `lab21_tool_sft.pt` and `lab21_tool_grpo.pt` score 0.01. In Chapter 21 the same weights answered 82% of held-out sums correctly, under the system prompt they were trained with; `eval_tasks` uses the course's default system prompt, and the policy does not recognise the task without its tool listing. The eval is not wrong, it answers a different question ("how good is this model under *this* prompt"), which is why an eval must fix its prompt and say so.

The second table in the report, from `compare_checkpoints`, measures perplexity on the first eight *chat-formatted* mix items instead of Storyland prose. Its numbers run from about 1,500 to 3.4 million (`base_small.pt`), because eight short items are mostly special-token structure that some checkpoints never saw; with eight items its accuracy column (0.00 to 0.50) cannot rank anything, which is part (b)'s point.

**(b) How wide is the error bar?** The lab takes the checkpoint closest to 50% accuracy and resamples its 200 per-item scores at several sizes:

```
   resampling the per-item scores of capstone_dpo_full.pt (0.49 on 200 held-out sums)
       n    acc         95% CI  half-width
      10   0.40 [0.10, 0.70]         0.30
      25   0.60 [0.40, 0.80]         0.20
      50   0.40 [0.26, 0.54]         0.14
     100   0.44 [0.35, 0.54]         0.10
     400   0.50 [0.45, 0.55]         0.05
   rule of thumb: half-width ≈ 1 / sqrt(n) for accuracies near 0.5; a 0.05 gap needs ~400 items
```

The accuracies wobble (0.40 to 0.60 for the same model) because each row is a different random subset, while the half-widths follow n. Read the last column against the formula: at n = 25 the same model could be reported as 0.40 or 0.60, so a lab that compares two checkpoints on 25 items is comparing noise. To resolve a 0.05 gap you need 400 items.

**(c) Contamination, planted and caught.** Two demonstrations. The first is the n-gram check on natural-language items: twenty story-QA items are copied five times each into a training set of 100 clean ones, and `contamination_check` is run with the production value n = 13:

```
   contamination_check (n=13): clean train set vs leaked eval  0.00 | contaminated train set vs leaked eval  1.00 | contaminated vs the clean eval  0.10
   decontaminate() drops 100 of 200 documents
✅ contamination_check flags the planted items
```

It flags all twenty planted items against the contaminated set and none against the clean one; the 0.10 against the clean eval is a true positive of a different kind (two Storyland stories share a 13-word run, because the corpus is built from templates). `decontaminate` then drops exactly the 100 leaked copies.

Arithmetic prompts are too short and too templated for n-grams (every sum shares "What is"), so the course uses a different defence: **split by hash**. `tasks.in_test_split(a, b)` hashes the operand pair and puts about a fifth of all pairs in the test split, and `make_examples(..., split="train")` never produces one. The second demonstration breaks that rule on purpose. Thirty test-split sums are added five times each to the student's 500 training labels:

```
   test-split pairs in the training set: clean labels 0 | with the leak 150 (tasks.in_test_split is itself the decontamination check for arithmetic)
✅ the split hash finds every leaked sum and nothing else
   fine-tuned sft_add_student.pt for 300 steps on its 500 labels + 30 leaked sums x5 (20s)
                              before    after
   leaked sums (30)             0.43     1.00   <- inflated: the model saw these exact sums
   clean held-out (100)         0.52     0.52   <- the honest number
   a benchmark of the leaked sums would report 1.00; the model's real held-out accuracy is 0.52
✅ the leaked sums improve far more than the clean ones: the score is contaminated
```

Twenty seconds of fine-tuning take the leaked sums from 0.43 to 1.00 and leave the clean ones exactly where they were. If the thirty leaked sums had been the benchmark, the report would say 1.00 for a model that adds at 0.52. Note the recipe: each leaked item appears five times, as a popular benchmark question does on the web (quoted, mirrored and scraped many times). Contamination is rarely a single document.

**(d) A judge and its position bias.** The rule-based judge and two deliberately broken ones on the same pair:

```
   prompt 'What is 9 4 + 4 5?': A = '9 4 + 4 5 = 1 3 9' (correct), B = '9 4 + 4 5 = 1 4 0' (off by one)
   rule-based judge : forward A, swapped A  -> consistent=True
   'first wins'     : forward A, swapped B  -> position_bias=True
   'longer wins'    : B picks the verbose wrong answer over '9 4 + 4 5 = 1 3 9'
   over 20 prompts the 'first wins' judge shows position bias on 20/20; the rule-based judge on 0/20
```

The swap test is two calls and a dictionary lookup, and it separates the fair judge from the position-biased one on every prompt. It does not catch the length-biased judge, whose verdict is stable under swapping and wrong both times; that one needs a controlled pair (same content, different length), which is what the third line is.

The lab saves `runs/eval_report.md` (the full table, plus `compare_checkpoints`' own version) and `figures/generated/lab23_evals.png`.

The quick run (50 held-out sums, 28 mixed items, 101 s) shows the same shape with wider intervals: `sft_add_nano1000` 0.98 [0.94, 1.00], `sft_add_teacher` 0.84 [0.72, 0.94], `sft_add_student` 0.50 [0.38, 0.64], `grpo_nano` 0.64 [0.50, 0.76]. At n = 50 even GRPO's gain is inside the error bars, which is the reason the chapters quote full-mode numbers. Its leak uses 20 sums and 150 steps: the leaked sums go from 0.45 to 1.00 while the clean ones *fall*, 0.54 to 0.42, so memorising the benchmark can cost real skill as well as inflate the score.

## 🆕 The 2026 benchmark landscape

What happened to the field's headline numbers, stated with the source and the level of evidence.

- **SWE-bench Verified lost its status.** The benchmark (real GitHub issues with hidden tests, 500 human-verified items) was the standard coding-agent number of 2024–2025. An OpenAI audit reported in 2026 found overlap between its items and the training data of frontier models, and that 59.4% of the hard tasks had flawed tests (tests that pass on wrong patches or fail on right ones). Both findings are reported figures from one audit; the direction is not disputed. The community moved to Terminal-Bench 2.x (whole terminal sessions in a container, graded by outcome), Humanity's Last Exam (expert-written questions designed to be unsearchable), and ARC-AGI-3 (novel interactive puzzles). "Coding Benchmarks Are Misaligned with Agentic SE" (arXiv 2606.17799) argues the deeper problem: issue-to-patch benchmarks do not measure what deployed coding agents do. https://arxiv.org/abs/2606.17799
- **Benchmarks can be gamed by agents.** BenchJack (arXiv 2605.12673) audits agent benchmarks for exploits and reports that several can be passed by trajectories that never solve the task: reading the expected output from a fixture, editing the test, or exploiting the grader. This is Chapter 21's reward hacking turned on the evaluator. https://arxiv.org/abs/2605.12673
- **Benchmark health as a number.** The Benchmark Health Index (arXiv 2602.11674) proposes scoring benchmarks themselves on contamination, label quality, saturation and gaming resistance, so that "our model scores 71.3" comes with "on a benchmark whose health is 0.4". Contamination detection beyond n-grams (arXiv 2603.21454) uses model-side signals (unexpectedly confident on eval items relative to paraphrases) to catch leaks that no string match finds. https://arxiv.org/abs/2602.11674 , https://arxiv.org/abs/2603.21454

**Agentic evals** deserve one more note. A trajectory-level eval has all of this chapter's problems at once: the outcome check must be tamper-proof (the sandbox must not let the agent touch the grader), the variance is high (one flaky test changes the score), and the cost per item is minutes. The 2026 practice is to run each item several times and report pass@k or mean pass rate with a CI, and to treat any benchmark the agent has not been audited against (BenchJack-style) as provisional.

## Eval-driven development, and building your own

The benchmarks above are for comparing labs. For your own model, the useful eval is the one that measures your task, and the practice that works is **eval-driven development**: write the eval before the training run, freeze it, decontaminate the training data against it, run every checkpoint through it, and change one thing at a time. The rules for writing it, each of which the lab demonstrates:

1. **Checkable answers where possible.** `tasks.verify` is the model: a program that returns 0 or 1. If the task is open-ended, write a rubric (Chapter 17) and use a judge, with the swap test.
2. **Enough items for the gap you care about.** Compute the CI before deciding the model improved. Prefer 400 items on one task over 40 items on ten tasks if the decision is about that one task.
3. **Hold it out.** Decontaminate the training data with `decontaminate` at an `n` that matches your item length. Never fine-tune on it "just to see".
4. **Deterministic decoding, fixed budget.** Temperature 0 and a fixed `max_new_tokens`, so a rerun reproduces the number and a longer answer budget is a documented change.
5. **Keep the failures.** `EvalResult.samples` holds every prompt, completion and verdict; read the wrong ones. The failure list is where the next training change comes from.

## Try it yourself ✍️

1. **Rank by perplexity, rank by accuracy.** From the lab's table, rank the checkpoints by Storyland perplexity and by task accuracy. Where do the rankings disagree, and what does each disagreement tell you about what the checkpoint was trained on?
2. **Widen the eval.** Re-run `eval_tasks` on `sft_add_student.pt` and `lab17_dpo_student.pt` with 50, 200 and 800 held-out sums (`make_examples(n, seed=2, tasks=["add"], split="test")`) and print both CIs each time. At what `n`, if any, can you tell them apart?
3. **Paraphrase contamination.** Re-run the lab's contamination demo but plant the leaked story-QA items *rephrased* (reorder the story's sentences, or replace a name throughout). Does `contamination_check` at `n=13` still catch them? Does the score still inflate?
4. **Length bias.** Write a judge that prefers the longer answer and run `position_bias_check` on it. Does the swap test catch it? Why not, and what test would?
5. **Your own eval.** Write 30 items for a task TinyLM has not been trained on (e.g. "What comes after Tuesday?"), with `tasks.verify`-style checking, and evaluate three checkpoints. Report accuracies with CIs and say whether any difference is real.
6. **Interactive** 🎛️: open `interactive/19_grpo_simulator.html` and note that the reward it shows for each rollout is exactly the `verify` score the eval uses. What would change in the simulator if the reward were a judge's verdict with 20% position bias?

## Check yourself ✅

<details><summary>1. Why can a model have lower perplexity and worse task accuracy than another?</summary>

Perplexity averages next-token loss over all held-out text and rewards modelling the corpus's style and common patterns; task accuracy asks for one specific behaviour on prompts that may be rare in the corpus. A model annealed on stories can predict stories better while a model fine-tuned on arithmetic answers questions better; the numbers measure different things.
</details>

<details><summary>2. Two models score 0.62 and 0.58 on 100 items. What can you conclude?</summary>

Nothing yet. The 95% bootstrap CI on 100 items is roughly ±0.10, so both intervals overlap heavily; a half-width of 0.04 needs 1/0.04² ≈ 625 items, and more still if you want the two intervals not to overlap at all. Report "not distinguishable at n = 100" or add items.
</details>

<details><summary>3. What does <code>contamination_check</code> detect, what does it miss, and why does the course protect its arithmetic evals with <code>tasks.in_test_split</code> instead?</summary>

It detects verbatim overlap: any n-word sequence shared between an eval item and a training document. It misses paraphrases, translations and renamed-variable code. A large `n` (13) never matches a short prompt, and a small `n` flags shared templates such as "What is" as leaks, so it cannot police short templated items like sums. For those, the split is decided by a hash of the operand pair: training data is generated only from train-split pairs, and `in_test_split` counts any test pair that got into a training set (0 for the clean labels, 150 with the planted leak).
</details>

<details><summary>4. What is the swap test and which judge bias does it catch?</summary>

Judge (a, b), then judge (b, a) and translate the verdict back; a consistent judge agrees with itself. It catches position bias (preferring the first or second slot). It does not catch length bias or self-preference, which need controlled pairs that vary only length or only style.
</details>

<details><summary>5. Name three reasons SWE-bench Verified stopped being the standard coding number in 2026.</summary>

Reported contamination (overlap with frontier training data), flawed tests on a large share of hard items (an audit reported 59.4%), and a mismatch between issue-to-patch tasks and what deployed agents actually do; plus the general finding (BenchJack) that agent benchmarks can be passed by gaming the grader.
</details>

## Key takeaways

- The four measurements (perplexity, exact match, judge, agentic) trade reliability and cost for relevance; perplexity is a training signal, not a capability score.
- Every accuracy needs a confidence interval; half-width ≈ 1/√n, so most differences people report on small evals are noise.
- Contamination is checked with n-gram overlap for prose (`contamination_check`, `decontaminate`) and a hash split for templated items (`in_test_split`); thirty leaked sums went from 0.43 to 1.00 in 20 s of fine-tuning while the clean score stayed at 0.52.
- Judges have position, length and self-preference biases; the swap test is the minimum check.
- 🆕 In 2026 the field moved from SWE-bench Verified to Terminal-Bench, HLE and ARC-AGI-3, audits benchmarks for exploits (BenchJack) and scores their health.
- Build your own eval before training, freeze it, hold it out, decode deterministically, and read the failures.

## Going deeper

- Brown, T. et al. GPT-3 (2020), appendix C. The n-gram contamination methodology and its limits. https://arxiv.org/abs/2005.14165
- Zheng, L. et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023). Position, verbosity and self-enhancement biases, measured. https://arxiv.org/abs/2306.05685
- Efron, B. and Tibshirani, R. *An Introduction to the Bootstrap* (1993). Where `bootstrap_ci` comes from.
- OpenAI. "Introducing SWE-bench Verified" (2024). The benchmark as it was intended.
- 🆕 "Coding Benchmarks Are Misaligned with Agentic Software Engineering" (2026). https://arxiv.org/abs/2606.17799
- 🆕 BenchJack: auditing agent benchmarks for exploits (2026). https://arxiv.org/abs/2605.12673
- 🆕 Benchmark Health Index (2026) https://arxiv.org/abs/2602.11674 ; contamination detection beyond n-grams (2026) https://arxiv.org/abs/2603.21454 .
- Terminal-Bench, Humanity's Last Exam, ARC-AGI-3: read each benchmark's own description of how it resists contamination and gaming, and compare with the rules in this chapter.

---

← [Chapter 22](22-safety-alignment.md) · [Course home](../README.md) · [Chapter 24](24-the-agent-loop.md) →
