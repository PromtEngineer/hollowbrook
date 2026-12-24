# Chapter 19: GRPO, RLVR and reasoning models

**Part III · ~3 hours · Prerequisites: Chapters 15, 17, 18**

> 🎯 Goal: Implement GRPO with verifiable rewards, use it to improve a model whose labelled data has run out, and measure whether it taught new answers or sharpened old ones.
> 🧪 Lab: `labs/lab19_grpo.py` · 🎛️ Interactive: `interactive/19_grpo_simulator.html`

## Why this matters

In January 2025 DeepSeek published R1, a model whose long, self-correcting "thinking" before an answer had not been written by anyone: it appeared during reinforcement learning against a reward that only checked whether the final answer was right. The recipe, **reinforcement learning with verifiable rewards (RLVR)**, is now the main way frontier labs turn an instruct model into a reasoning model, and the algorithm underneath it, **Group Relative Policy Optimization (GRPO)**, is Chapter 18's policy gradient with one change: the baseline is the mean reward of a *group* of answers to the same prompt, so no critic network is needed. The 2025–2026 literature is a list of small corrections to that recipe (clip-higher, dynamic sampling, token-level losses, sequence-level ratios), each fixing a failure people hit in practice, and each a one-line switch in `llm/rl.py`. This chapter runs the whole thing on TinyLM-nano with every training signal logged. The starting model has been fine-tuned on 500 labelled sums: it answers all 500 correctly and only 48% of sums it has never seen, and more fine-tuning on the same 500 does not fix that. GRPO needs no labels at all, only unlabelled questions and a program that checks answers, and in the lab it lifts the held-out accuracy by 10 to 15 points in under two and a half minutes on a 4-core CPU. Then the chapter asks the question the field is still arguing about: did RL teach the model new sums, or teach it to pick the right answer from the ones it could already produce?

## The idea in pictures 📐

### A group of rollouts

![GRPO: one prompt, a group of G rollouts, rewards from a verifier, advantages relative to the group](../figures/19_grpo_group.svg)

The figure follows one prompt through one GRPO step. The course writes numbers one digit per token (Chapter 15), so the prompt is "What is 1 3 + 8?" and a correct answer is `1 3 + 8 = 2 1`. The policy samples G = 6 answers at temperature 1. A **verifier**, here `tasks.strict_verify`, checks each answer and a small format bonus is added: a correct, well-formed answer scores 1.1; a wrong but well-formed one 0.1; a malformed one 0.0. The fifth row, `1 8 + 3 = 2 1`, has the right final number and the wrong question; a lenient grader that reads only the number after "=" would pay it 1.1, and the strict one pays 0.1. The group's mean reward, 0.583, is the baseline, and each answer's **advantage** is its reward minus that mean, divided by the group's standard deviation: +1.00 for the three correct answers, −0.93 for the two well-formed wrong ones, −1.13 for the malformed one. Every token of a positive-advantage answer is pushed up and every token of a negative-advantage answer is pushed down, exactly as in REINFORCE, but now "expected" means "what this prompt's siblings scored". Read the bottom band carefully: if all six rewards had been equal, every advantage would be zero and the group would carry no gradient at all; a prompt the model always solves teaches nothing, and so does one it never solves.

### Two of DAPO's fixes

![Two DAPO fixes: clip-higher gives rare tokens room to grow; dynamic sampling drops groups with no signal](../figures/19_dapo_clip.svg)

The left panel explains **clip-higher**. PPO's symmetric clip lets a token's probability ratio move within [0.8, 1.2] before the gradient is cut off. For a common token at probability 0.90 that is generous in both directions. For a rare token at 0.02 it is not: the upper bound allows a rise to 0.024, an absolute gain of 0.004 per update, while a common token may lose 0.18 in the same step. Under such a rule the probability mass of good answers concentrates on tokens that were already likely, rare-but-useful tokens never catch up, and the policy's **entropy**, its per-token uncertainty, collapses toward zero. Raising only the upper bound to 1.28 gives the rare token 40 % more room. The right panel shows **dynamic sampling**: of four prompts, two produced all-equal rewards (all correct, all wrong), their advantages are all zero, and they are dropped from the batch; DAPO keeps sampling until the batch is full of informative groups, so the effective batch does not shrink as the model improves and more prompts become "too easy".

The full loop, as `grpo_train` runs it:

```mermaid
flowchart LR
    X["batch of prompts"] --> S["sample G answers each<br/>(sample_group, T = 1)"]
    S --> V["verifier + format bonus<br/>→ rewards (G,) per prompt"]
    V --> A["group-relative advantages<br/>(r − mean) / std"]
    A --> D{"all rewards<br/>equal?"}
    D -->|yes| K["skip group<br/>(dynamic sampling)"]
    D -->|no| L["clipped token-level loss<br/>+ optional k3 KL to π_ref"]
    L --> U["AdamW step"]
    U --> X
```

Read the flow as: rollouts, rewards, advantages, a filter, one clipped policy-gradient step, repeat. The expensive box is the first one; on TinyLM about three quarters of each step is spent sampling (0.36 s of 0.47 s in the lab), and in frontier runs the ratio is far more lopsided, which is why the 2026 infrastructure papers (Chapter 21) are mostly about rollouts.

An analogy: GRPO grades on a curve, per question. A student's mark on a question is how far above or below the class average they came, so a question everybody got right and a question nobody got right both contribute nothing. The limit: a class has one teacher and many students, while here the "students" are samples from one model, so the curve is measuring the model against its own luck.

## The idea in code

The library file is `llm/rl.py`, lines 183–448. Imports for this chapter:

```python
import torch
from llm import rl, chat, tasks
from llm.rl import (grpo_advantages, GRPOConfig, rollout_group, grpo_step, grpo_train,
                    gspo_ratio, gspo_loss, default_reward, make_optimizer)
from llm.model import TinyLM
from llm.pipeline import get_add_sft, get_tokenizer, run_path
```

### Step 1: a verifiable reward

`tasks.verify(example, completion)` extracts the number after the last "=" and compares it with the reference; `tasks.strict_verify` also requires the restated question (`1 3 + 9 2`) to match the prompt; `tasks.format_reward` gives 1 if the answer contains an equation `a + b = c`. The course's reward combines the strict check with the format bonus, so that a well-formed wrong answer beats gibberish:

$$R(y) = \text{strict\_verify}(y) + 0.1\cdot\text{format}(y) \in \{0,\; 0.1,\; 1.1\}$$

Read this as: "one point for the right sum of the right question, a tenth of a point for looking like an answer." The format term is **reward shaping**: an extra term that makes the reward less sparse so early training has something to climb. Keep such terms small; if they outweigh correctness the policy optimises them instead (Chapter 17's Goodhart demonstration). `reward.combined_reward` adds a third term, −0.5 for hitting the token limit without finishing, which is the course's version of DAPO's *overlong shaping*.

```python
tok = get_tokenizer()
ex = tasks.make_examples(1, seed=4, tasks=["add"], split="train")[0]      # 'What is 1 3 + 9 2?'
reward = lambda e, text, ids: tasks.strict_verify(e, text) + 0.1 * tasks.format_reward(e, text)
for c in ("1 3 + 9 2 = 1 0 5", "1 3 + 9 2 = 1 0 6", "1 4 + 9 1 = 1 0 5", "the answer is 1 0 5", "kite kite"):
    print(f"{c!r:22} strict {reward(ex, c, [0]):.1f}   lenient {default_reward(ex, c, [0]):.1f}")
# '1 3 + 9 2 = 1 0 5'    strict 1.1   lenient 1.1
# '1 3 + 9 2 = 1 0 6'    strict 0.1   lenient 0.1
# '1 4 + 9 1 = 1 0 5'    strict 0.1   lenient 1.1
# 'the answer is 1 0 5'  strict 0.0   lenient 1.0
# 'kite kite'            strict 0.0   lenient 0.0
```

`rl.default_reward` is the lenient version (`verify` in place of `strict_verify`). The third line is why the course does not use it for RL: `1 4 + 9 1` is a true equation about the wrong question, and a policy rewarded for it is paid for misquoting operands whenever that makes the sum easier. Chapter 18's REINFORCE run did not find this exploit in 150 steps (misquotes stayed below 0.3%), but an exploit that is easy to reach does get found, and you do not want to learn which kind yours is after training. A reward is a specification, and every loose clause in it is an exploit waiting for an optimiser.

### Step 2: group-relative advantages

For G rewards r₁…r_G to the same prompt,

$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon} \quad \text{(GRPO)}, \qquad A_i = r_i - \text{mean}(r) \quad \text{(Dr. GRPO)}$$

Read this as: "an answer is good if it beat its siblings, measured in units of how much the siblings disagreed." Dividing by the standard deviation makes every prompt contribute advantages of the same size whether its rewards were {0.1, 1.1} or {0, 0.1}; Dr. GRPO argues that this over-weights prompts that are almost always right or almost always wrong (tiny std, huge advantages) and drops the division.

```python
r = torch.tensor([1.1, 0.1, 1.1, 0.0, 0.1, 1.1])                # the figure's group
print(grpo_advantages(r))                                       # tensor([ 0.998, -0.934,  0.998, -1.127, -0.934,  0.998])
print(grpo_advantages(r, normalize_std=False))                  # tensor([ 0.52, -0.48,  0.52, -0.58, -0.48,  0.52])
print(grpo_advantages(torch.ones(4)))                           # tensor([0., 0., 0., 0.]): no signal
```

### Step 3: the GRPO objective, with every symbol read aloud

For a batch of prompts, G answers each, tokens t within answer i, with ρ_{i,t} = π_θ(y_{i,t}|·)/π_old(y_{i,t}|·) the per-token probability ratio of Chapter 18:

$$\mathcal{L}_{\text{GRPO}} = -\frac{1}{\sum_i |y_i|}\sum_{i}\sum_{t=1}^{|y_i|} \min\!\Big(\rho_{i,t} A_i,\; \mathrm{clip}(\rho_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})\, A_i\Big) \;+\; \beta\, \mathrm{KL}_{k_3}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

Read this as, piece by piece: "for every token of every sampled answer, take the clipped policy-gradient term of Chapter 18 with the answer's group-relative advantage; average over all tokens in the batch; add β times the k₃ estimate of the KL to the reference." Three details decide what the loss actually does. The *advantage is per answer* (A_i, not A_{i,t}): every token of an answer gets the same push, the bandit structure of Chapter 18. The *average is over tokens* (the 1/Σ|y_i| in front): a 12-token answer contributes 12 terms and an 8-token answer 8, so long answers weigh more; this is DAPO's **token-level loss**, and the original GRPO paper instead averaged within each answer first (1/|y_i|) and then across answers, which gives every answer equal weight and, Dr. GRPO showed, quietly rewards long wrong answers (their per-token penalty is diluted) and short right ones. The *KL term* uses k₃ against the SFT model; DAPO and Dr. GRPO set β = 0, the library's default, on the argument that a verifier cannot be gamed the way a reward model can.

In code the objective is `ppo_clip_loss` applied to collated rollouts plus an optional KL term; `policy_update` in `llm/rl.py` does exactly that and nothing else. One implementation fact that puzzles beginners: with `ppo_epochs = 1` the policy that sampled the answers is the policy being updated, so π_old = π_θ, every ρ is exactly 1 and the clip can never activate; the library skips the extra forward pass in that case. The clip matters when the same rollouts are re-used for several epochs (`ppo_epochs > 1`, which the lab's ablations use so that the clip variants differ) or when the sampler lags behind the trainer in a large asynchronous system.

### Step 4: one rollout group, one step

```python
model, tok = get_add_sft("student")                   # nano, 500 labelled sums, 48% on held-out sums
cfg = GRPOConfig()                                    # 300 steps x 8 prompts x G=16, lr 1e-4, max_new_tokens 24
ro = rollout_group(model, tok, ex, cfg, reward_fn=reward, seed=0)
print(ro.ids.shape, ro.mask.shape, ro.prompt_len)     # torch.Size([16, 75]) torch.Size([16, 74]) 59
print(ro.completions[:3], ro.rewards[:3])
# ['1 3 + 9 2 = 1 0 5', '1 3 + 9 2 = 1 0 5', '1 3 + 9 2 = 1 0 5'] tensor([1.1000, 1.1000, 1.1000])
torch.manual_seed(0)
opt = make_optimizer(model, cfg)
st = grpo_step(model, None, tok, [ex] * 4, cfg, opt, reward_fn=reward)
print({k: round(v, 3) for k, v in st.items() if isinstance(v, float)})
# {'reward': 0.522, 'accuracy': 0.422, 'resp_len': 15.969, 'skipped_frac': 0.0, 't_rollout': 0.177,
#  'clip_frac': 0.0, 'approx_kl': 0.0, 'ratio_mean': 1.0, 'entropy': 0.066, 'grad_norm': 5.463, 'loss': -0.002, ...}
```

`get_add_sft("student")` loads the shared checkpoint every Part III lab starts from (it trains it once if `runs/sft_add_student.pt` is missing). `Rollout` carries everything a step needs: the padded ids (16 rows, a 59-token prompt plus up to 16 answer tokens, because `1 3 + 9 2 = 1 0 5` spelled digit by digit is 15 tokens and `<|end|>` makes 16), the prompt length, rewards, decoded completions and the response mask aligned with `token_logprobs`. The step's statistics come from four groups of 16; `clip_frac` is 0 and `ratio_mean` exactly 1 because with one PPO epoch π_old = π_θ, `loss` is not a number to read (the surrogate hovers around zero by construction; its gradient is the signal), and the `t_` entries are wall-clock seconds that vary from run to run. `grpo_step` runs `rollout_group` for each prompt, computes advantages, drops all-equal groups when `dynamic_sampling` is on, collates the survivors and calls `policy_update`. `grpo_train` cycles through the prompts for `cfg.steps` steps and returns one dictionary of statistics per step; those are the curves in the lab's figure.

### Step 5: the DeepSeek-R1 recipe

R1 arrived as two models and a story. **R1-Zero** was trained by GRPO *directly on the base model* with only two rule-based rewards: is the final answer right (checked by a program, for maths and code) and is the output in the required `<think>…</think><answer>…</answer>` format. No SFT, no reward model, no demonstrations of reasoning. Over thousands of steps its answers grew from a few hundred tokens to many thousands, and the paper reports behaviours nobody wrote down: re-checking steps, trying alternatives, and the much-quoted **"aha moment"**, a training log excerpt in which the model writes "Wait, wait. Wait. That's an aha moment I can flag here" and restarts a derivation. Treat the anecdote with care: the reported facts are that response length and accuracy rose together under a reward that saw only the final answer, and later analyses (Liu et al., 2025) found such reflective phrases already present in the base models before any RL, which is Step 8's open question. R1-Zero's outputs were also hard to read (language mixing, no consistent format). The released **R1** fixed that with a multi-stage recipe: (1) a small "cold-start" SFT on a few thousand long, clean reasoning traces; (2) GRPO with the verifiable reward plus a language-consistency reward; (3) rejection sampling from that checkpoint to build a large SFT set, mixed with general instruction data; (4) SFT on it; (5) a final RL stage that adds a reward model for helpfulness and harmlessness on non-verifiable prompts. Chapter 14's pipeline diagram is that sequence, and most 2026 reasoning models follow it with local variations.

### Step 6: the 2026 fixes 🆕

Each of the following is a switch in `GRPOConfig`, and each was introduced to fix a failure that appeared at scale. Reported results are the papers' own.

- **DAPO** (ByteDance Seed / Tsinghua, 2025) named four changes and reported 50 points on AIME 2024 (a hard high-school mathematics competition used as a reasoning benchmark) with a Qwen2.5-32B base: *clip-higher* (ε_high = 0.28 vs ε_low = 0.2, `clip_eps_high`); *dynamic sampling* (`dynamic_sampling`); *token-level policy-gradient loss* (`token_level_loss`); and *overlong reward shaping*, a soft penalty that grows with how far an answer runs past a length budget instead of a hard cut (the course's `length_penalty` is the hard version). It also dropped the KL term.
- **Dr. GRPO** ("GRPO Done Right", Liu et al., 2025) removed two normalisations it identified as biases: the per-answer 1/|y_i| (which favours long wrong answers) and the division by std (which over-weights easy and impossible prompts). `normalize_std=False` plus `token_level_loss=True` is the library's approximation; the paper reports the same accuracy with much shorter answers.
- **GSPO** (Qwen, 2025) replaced the per-token ratio by a *sequence-level* ratio, the geometric mean over an answer's tokens of the per-token ratios, and clipped that one number per answer with a tiny ε (≈ 3e-4). The motivation was training instability in mixture-of-experts models, where per-token ratios are noisy because routing changes between sampler and trainer; the argument is that the reward is one number per answer, so the importance weight should be too. `sequence_ratio=True` selects `gspo_loss`.
- **CISPO** (MiniMax-M1, 2025) keeps every token's gradient and instead clips the importance weight itself (treated as a constant), so that low-probability but important tokens (the "wait", "however" tokens of a reflective answer) are never zeroed out by the clip. The library does not implement it; exercise 5 asks you to.
- **GMPO** (Geometric-Mean Policy Optimization, 2025) optimises the geometric rather than arithmetic mean of per-token weighted ratios, which the authors report keeps the ratios in a narrower range and allows a wider clip. https://arxiv.org/abs/2507.20673
- **Adaptive rollout** (2026) allocates more samples to prompts whose groups are informative and fewer to saturated ones, a budget-aware version of dynamic sampling. https://arxiv.org/abs/2602.14338

The failure modes these address have names. **Entropy collapse** is the policy's per-token entropy falling toward zero early in training, after which every group samples the same answer, every reward is equal and learning stops; clip-higher and a temperature of 1.0 for sampling are the standard defences, and the lab logs entropy every step. A **gradient dead zone** is the set of tokens whose gradient the clip has zeroed, which under a symmetric clip is disproportionately the rare tokens of good answers; clip-higher, CISPO and GSPO are three different ways of shrinking it. **Length control** is the other recurring problem: because the reward arrives at the end, a policy can learn that longer answers are more often right (more chances to self-correct) and grow without bound; the responses are overlong shaping, Dr. GRPO's un-normalised loss, and explicit length budgets in the prompt. TinyLM's answers have a fixed shape (13 to 16 tokens), so the effect cannot appear here; the lab logs response length anyway.

### Step 7: test-time compute 🆕

RLVR made models better at *one* sample. A second axis is to spend more compute at inference: sample several answers and combine them. **Majority voting** (also *self-consistency*) extracts the final answer from each sample and returns the most common one; it needs no verifier and is the cheapest form of **test-time compute**. Best-of-N (Chapter 17) with a verifier returns any correct sample; its accuracy is **pass@N**, the fraction of prompts for which at least one of N samples is correct, an upper bound that only a perfect grader reaches. The 2025–2026 work on **parallel thinking** trains the model to produce several reasoning paths in one pass and merge them (ParaThinker, 2025; parallel test-time scaling for latent reasoning, ACL 2026; Fork-Think with Confidence, 2026), and reports that at an equal token budget several short chains with voting beat one long chain, which is the "wider, not longer" lesson. The lab measures both against N, before and after RL.

### Step 8: what RLVR does and does not teach (open)

Here is the argument, as of September 2026. One camp, starting from Yue et al. (2025, "Does RL really incentivize reasoning capacity beyond the base model?"), measured pass@N for large N and reported that RLVR-trained models beat their base models at small N but are matched or beaten by the base at large N: RL had **sharpened** the distribution (moved probability onto answers the base could already produce) without **expansion** (making new prompts solvable at all, which shows up as a higher pass@N at large N). The other camp (ProRL, NVIDIA 2025, and later work on longer runs) reported that with enough steps, KL control and periodic resets, pass@N improves even at large N on some tasks, that is, genuinely new solutions appear. Both may be right for different regimes: sharpening is the first thing RLVR does and is enough for large gains at pass@1, and whether the boundary moves after that depends on the task, the base model and the length of training. The evidence is consistent that RLVR is *sample-efficient in data* (thousands of prompts, not millions) and *expensive in compute* (rollouts), and that its benefit is largest on tasks with a clean verifier. The lab's pass@8 before and after is the smallest possible version of this test.

## Worked example 🧪

```bash
python3 labs/lab19_grpo.py            # quick: 200 GRPO steps and a 500-step SFT control, under 3 min on a 4-core CPU
python3 labs/lab19_grpo.py --full     # 300 steps, a 1,500-step SFT control and seven ablations, about 12 min
```

The lab starts from `get_add_sft("student")`: TinyLM-nano (296k parameters) after 2,000 SFT steps on 500 labelled sums, with replay of pretraining text (Chapter 15). Its RL prompts are 2,000 *train-split* sums whose answers the lab never reads; every evaluation uses 200 *test-split* sums, which no training step has seen (the split is a fixed hash of the operands, so the overlap is zero by construction). All numbers below are pasted from the runs.

### Quick mode: the start

```
   RL prompts: 2000 train-split sums (answers unused), 109 of them among the 500 labels; test-split sums in any training set: 0
   greedy accuracy [the 500 labelled training sums, first 200]: 1.000  95% CI [1.00, 1.00]  (n=200)
   greedy accuracy [held-out sums, start]: 0.480  95% CI [0.41, 0.55]  (n=200)
   at T=1 on 100 held-out prompts: sample accuracy 0.463, pass@8 0.67   [5s]
```

The student answers every one of its training sums and fewer than half of the unseen ones: it has learned part of the procedure and memorised the rest, and its 500 labels have nothing left to teach. The last line is the sharpening baseline: one sample at temperature 1 is right 46% of the time, but for 67% of prompts at least one of 8 samples is right. That gap is what GRPO works with: the model sometimes produces the right sum, and the group baseline rewards it when it does.

### The pieces

```
   '1 9 + 5 0 = 6 9'              reward 1.1   (strict 1, lenient verify 1, format 1)
   '2 0 + 5 0 = 6 9'              reward 0.1   (strict 0, lenient verify 1, format 1)
   'the answer is 6 9'            reward 0.0   (strict 0, lenient verify 1, format 0)
   group 0: 'What is 1 9 + 5 0?', all 16 rewards = 0.1 -> no signal, the group is skipped
   ...                                       (groups 1-4 also all 0.1; group 5 all 1.1)
   group 6: 'What is 7 2 + 1 5?' (answer 8 7), G=16 rollouts at T=1.0, ids (16, 73), mask (16, 72), prompt_len 59
       6 x '7 2 + 1 5 = 8 7'          reward 1.1  advantage +1.29
       9 x '7 2 + 1 5 = 8 9'          reward 0.1  advantage -0.77
       1 x '7 2 + 1 5 = 8 6'          reward 0.1  advantage -0.77
   mean 0.475, std 0.484; advantages sum to +8.3e-07; Dr. GRPO (no std) would give [0.63, -0.37]
```

The reward lines show the strict grader at work: `2 0 + 5 0 = 6 9` has the right final number for the wrong question and earns only the format bonus, and a lenient grader would have paid it in full. Then the lab looks for a group worth showing, and the search itself is the lesson: the first six prompts produce groups in which all 16 answers earn the same reward (five all wrong, one all right), so every one of them is skipped. Group 6 is the figure of "the idea in pictures" with real numbers: six correct answers get +1.29 each, ten wrong ones −0.77. A small numerical detail is visible in the first line: an all-equal group's advantages come out as −0.0074 rather than 0, because the mean of sixteen float32 copies of 0.1 is not exactly 0.1 and the tiny difference is divided by a standard deviation of almost 0 plus ε = 1e-6. Dynamic sampling skips such groups, so the rounding never reaches a gradient here; with `dynamic_sampling=False` it would.

### The GRPO run

```
--- (c) GRPO: 200 steps x 8 prompts x G=16 = 25,600 samples, lr 0.0001, clip 0.2/0.28, ppo_epochs 1, dynamic sampling, token-level loss, no KL ---
step    0 | reward 0.373 | acc 0.27 | len  13.6 | clip 0.00 | kl 0.0000 | H 0.04 | skipped 0.75 | 0.5s
step   50 | reward 0.639 | acc 0.54 | len  15.3 | clip 0.00 | kl 0.0000 | H 0.05 | skipped 0.12 | 0.7s
step  100 | reward 0.233 | acc 0.13 | len  14.7 | clip 0.00 | kl 0.0000 | H 0.03 | skipped 0.88 | 0.5s
step  150 | reward 0.491 | acc 0.39 | len  14.8 | clip 0.00 | kl 0.0000 | H 0.07 | skipped 0.75 | 0.4s
step  199 | reward 0.756 | acc 0.66 | len  14.8 | clip 0.00 | kl 0.0000 | H 0.10 | skipped 0.38 | 0.4s
   200 steps in 95s (0.47s/step, of which rollouts 0.36s)
   first 40 steps -> last 40: reward 0.508 -> 0.576 | sample acc 0.41 -> 0.48 | entropy 0.061 -> 0.059 | groups skipped 0.57 -> 0.49 | resp len 14.5 -> 14.6
```

The per-step lines jump around (0.13 to 0.66 sample accuracy) because each step sees only eight prompts; the 40-step means are the trend: training reward 0.508 → 0.576, and the skipped fraction falls from 0.57 to 0.49 as more prompts produce at least one right answer. Rollouts are 0.36 s of each 0.47 s step, the cost profile of every RL system. Entropy stays near 0.06 nats per token without collapsing, response length does not move, and the clip fraction is exactly 0, as Step 3 predicted for one PPO epoch.

### Before and after, and the control

```
   held-out, n=200/100           greedy        95% CI  sample acc  pass@8
   start (500-label SFT)          0.480 [0.41, 0.55]       0.463    0.67
   + 500 SFT steps, same labels   0.490 [0.42, 0.56]
   + 200 GRPO steps, no labels    0.585 [0.52, 0.66]       0.560    0.73
   training-label accuracy after GRPO: 0.99 (was 1.00)
   gain at pass@1 (greedy) +0.105 vs at pass@8 +0.06: mostly sharpening
```

Ninety-five seconds of GRPO on prompts without answers raised held-out greedy accuracy by 10.5 points; 500 more SFT steps on the 500 labels raised it by one, because the labelled data was exhausted. The intervals of start and GRPO still overlap slightly at n = 200; the full run's larger gain (below) separates them.

### Which regime this is

The lab is deliberately set up in the regime where RL should win, and the course's Part III experiments mapped the edges of that regime (all on the same held-out sums):

| starting point | more SFT on its labels | GRPO, 300 steps |
|---|---|---|
| 500 labels, 2,000 steps (the lab's student, 48%) | 3,500 steps from scratch: 36.5% (overfits) | 63.5% |
| 4,000 labels, 1,200 steps (under-trained, 44%) | 300 more steps: 58.5–73% | 56% |
| 300 labels, 1,500 steps (22%) | 3,000 steps from scratch: 20.5% | 25.5% (69% of groups skipped) |

The first row is the lab: the labels are memorised, more SFT overfits, and RL on fresh unlabelled prompts is the only lever left. The second row is the honest counter-example: a model that has *not* used up its labels gains more from more SFT, which is cheaper per step and has a dense signal, than from RL. The third row is RL's other failure: a model that is usually wrong produces mostly all-wrong groups, which carry no signal, and GRPO barely moves; Chapter 20 shows that a teacher's per-token grades still work there. RL is the tool for after the labels run out, from a model that is right often enough for its groups to disagree.

### Test-time compute

```
     N | majority (before) majority (after) | pass@N (before) pass@N (after)
     1 |              0.42             0.55 |            0.42           0.55
     4 |              0.47             0.54 |            0.59           0.69
    16 |              0.49             0.64 |            0.69           0.74
```

Two lessons. Majority voting over 16 samples adds 7 points before RL (0.42 → 0.49) and 9 after (0.55 → 0.64): voting works when the right answer is the most common one, and RL made it the most common one more often. And pass@16 rises only from 0.69 to 0.74 while pass@1 rises from 0.42 to 0.55: most of what RL did was move probability onto answers the model could already sample, with a few prompts becoming solvable that were not. That is Step 8's sharpening, measured: mostly sharpening, a little expansion, at 200 steps.

### Full mode

The full run trains for the default 300 steps (38,400 samples) and runs the control for 1,500 more SFT steps:

```
   300 steps in 165s (0.55s/step, of which rollouts 0.42s)
   first 60 steps -> last 60: reward 0.518 -> 0.626 | sample acc 0.42 -> 0.53 | entropy 0.064 -> 0.058 | groups skipped 0.55 -> 0.48 | resp len 14.5 -> 14.5
   held-out, n=200/100           greedy        95% CI  sample acc  pass@8
   start (500-label SFT)          0.480 [0.41, 0.55]       0.463    0.67
   + 1500 SFT steps, same labels   0.555 [0.48, 0.62]
   + 300 GRPO steps, no labels    0.635 [0.56, 0.70]       0.595    0.71
   training-label accuracy after GRPO: 0.94 (was 1.00)
   greedy 0.480 -> 0.635: the 95% CIs do not overlap
   gain at pass@1 (greedy) +0.155 vs at pass@8 +0.04: mostly sharpening
     N | majority (before) majority (after) | pass@N (before) pass@N (after)
     1 |              0.42             0.58 |            0.42           0.58
    16 |              0.49             0.64 |            0.69           0.73
```

GRPO gains 15.5 points of held-out greedy accuracy (0.48 → 0.635) and its interval no longer overlaps the start's. The longer SFT control does better than the short one (0.555, +7.5) and is still 8 points behind, and the longer *from-scratch* schedule in the table above fell to 0.365: more SFT on exhausted labels buys a little at best and overfits at worst. The pass@8 gain is 4 points against 15.5 at pass@1, so the full run sharpens more and expands less than the quick one. One cost appears: accuracy on the 500 training sums drops from 1.00 to 0.94, because nothing in the RL objective protects what SFT memorised (a KL term to the SFT model, exercise 2, is the standard protection).

The ablations are 120-step runs from the same start and seed, each evaluated on the 200 held-out sums (95% CI about ±0.07):

```
   DAPO defaults                reward 0.53 -> 0.55 | held-out greedy 0.530 | clip 0.000 | H 0.056 | skipped 0.52 | len 14.6 | 58s
   sequence-level loss          reward 0.52 -> 0.57 | held-out greedy 0.560 | clip 0.000 | H 0.053 | skipped 0.54 | len 14.6 | 59s
   no dynamic sampling          reward 0.53 -> 0.60 | held-out greedy 0.515 | clip 0.000 | H 0.048 | skipped 0.00 | len 14.6 | 70s
   Dr. GRPO (no std norm)       reward 0.54 -> 0.57 | held-out greedy 0.525 | clip 0.000 | H 0.059 | skipped 0.53 | len 14.6 | 68s
   2 epochs, clip 0.2/0.28      reward 0.51 -> 0.56 | held-out greedy 0.545 | clip 0.015 | H 0.056 | skipped 0.51 | len 14.7 | 78s
   2 epochs, symmetric 0.2/0.2  reward 0.51 -> 0.56 | held-out greedy 0.520 | clip 0.016 | H 0.051 | skipped 0.51 | len 14.6 | 85s
   2 epochs, GSPO               reward 0.51 -> 0.54 | held-out greedy 0.535 | clip 0.824 | H 0.058 | skipped 0.55 | len 14.6 | 88s
```

Every variant lands between 0.515 and 0.56, inside one another's intervals: each gained about 5 points in 120 steps and none is distinguishable from the others. That is the expected result, not a failed experiment, because the fixes target failures this setup does not have: answers are 14.6 tokens whatever the loss (so the length arguments for token-level loss and Dr. GRPO have nothing to act on), entropy does not collapse (so clip-higher has nothing to rescue), and with one PPO epoch the clip never acts. With two epochs the per-token clips touch 1.5% of tokens and GSPO's tiny ε clips 82% of *sequences*, the intended behaviour of a sequence ratio clipped at 3e-4. The full run took 810 s on a 4-core CPU (741 s on an idle machine; timings vary with load).

The lab saves `figures/generated/lab19_grpo.png` (sample accuracy and skipped fraction per step, entropy, the three held-out bars with CIs, and the test-time-compute curves), `lab19_ablations.png` in full mode, and `runs/grpo_nano.pt`, the RL'd student that Lab 29 can reuse.

## Try it yourself ✍️

1. **Group size.** Rerun the GRPO section with `group_size` 8 and 32 at the same number of samples per step (change `prompts_per_step` to 16 and 4). Compare the fraction of skipped groups, the variance of the per-step reward and the final held-out accuracy. Why does a larger group make dynamic sampling skip less?
2. **KL back on.** Set `kl_coef=0.05` and pass the SFT model as `ref`. Log `kl_ref` per step and compare the entropy curve with the β = 0 run. Does the penalty slow the reward, and does it change the held-out accuracy?
3. **Two graders.** Replace the lab's reward by the lenient `rl.default_reward` and train for the same number of steps. Count, among the policy's samples on the held-out prompts, the completions that `verify` accepts and `strict_verify` rejects (misquoted operands). Then try `lambda e, t, i: float(len(i))` (reward = answer length) for 30 steps and watch response length and entropy. This is what a mis-specified reward does in under a minute.
4. **Entropy collapse on purpose.** Sample rollouts at `temperature=0.6` while training (the loss still assumes T = 1, a deliberate mismatch). Plot entropy and skipped fraction per step against the default run. What happens to the fraction of all-equal groups?
5. **CISPO.** Implement `cispo_loss(logp, old_logp, adv, mask, eps_high)` that computes `w = clip(ratio, max=1+eps_high).detach()` and returns `-masked_mean(w * adv * logp, mask)`. Verify that no token ever has an exactly-zero gradient and compare its training curve with `ppo_clip_loss` for `ppo_epochs=4`.
6. **Sharpening test, larger.** Run pass@N for N up to 64 on 100 held-out prompts for the SFT student, the GRPO'd model (`runs/grpo_nano.pt`) and `get_add_sft("nano1000")` (the same model size trained on 1,000 labels). Plot the three curves. Which has the highest ceiling, and do the first two cross?
7. **The other regime.** Fine-tune `get_base_model(quick=True)` on 4,000 labelled sums for only 1,200 steps (an *under*-trained model, not a memorising one), then compare 300 more SFT steps against 300 GRPO steps from it. Our measurement (the course's Part III experiments): GRPO reached 56% from 44%, while more SFT reached 58.5–73%. Explain why, using the training-label accuracy of the starting model.
8. **Interactive** 🎛️: open `interactive/19_grpo_simulator.html`. Slide P(correct) to 0.9 and resample until the group is all-correct: every advantage becomes 0 and the dynamic-sampling light turns on. Press "Perturb ratios" and widen ε_high above ε_low to see which tokens stop contributing gradient. Then run 30 training steps and watch the entropy fall as P(correct) climbs. Do the Challenge: produce a group that gives zero learning signal and explain why.

## Check yourself ✅

<details><summary>1. Why does GRPO need no value network, and what does it use instead?</summary>

Because each prompt is a one-step bandit (Chapter 18), the only baseline needed is an estimate of the prompt's expected reward, and the mean reward of G samples for that prompt is such an estimate. A value network would have to learn the same number from the prompt text; the group measures it directly at the cost of G rollouts.
</details>

<details><summary>2. A group of 16 rollouts all scored 0.1. What are the advantages, what does the step do with the group, and why is that not a bug?</summary>

Every advantage is (0.1 − 0.1)/(0 + ε) = 0. With dynamic sampling the group is skipped; without it the group contributes zero gradient anyway (`grpo_advantages` returns exact zeros for a tied group; computed naively, float32 rounding divided by std + ε leaves about −0.007). It is not a bug: the rewards contain no information about which answers were better, so there is nothing to learn from them, only rollout compute to waste. In the lab about half of all groups are skipped.
</details>

<details><summary>3. Explain clip-higher in terms of a token with probability 0.02 and one with probability 0.9.</summary>

With a symmetric ε = 0.2, the rare token can rise at most to 0.024 (+0.004) per update while the common token can fall to 0.72 (−0.18); the rule lets probability leave common tokens faster than it can arrive at rare ones, so good answers concentrate on already-likely tokens and entropy collapses. Raising only the upper bound to 1.28 gives rare tokens of good answers 40 % more room (to 0.0256) while leaving the downward bound alone.
</details>

<details><summary>4. The lab's student is 100% right on its 500 training sums and 48% on new ones. Why does GRPO help it when more SFT on the same sums does not, and when would you expect the opposite?</summary>

SFT's loss on the 500 labels is already near zero, so more of it mostly memorises them harder (training the same recipe for 3,500 steps instead of 2,000 fell to 36.5% held-out; continuing the trained model gains a few points at best). GRPO's prompts are 2,000 *new* sums with no answers: the reward comes from a checker, so the model learns from its own correct samples on sums it was never shown, and the supply of such prompts is unlimited. The opposite holds when SFT has not used up its labels: an under-trained model gains more from more SFT steps than from RL (exercise 7). RL is the tool for after the labels run out, not instead of them.
</details>

<details><summary>5. What does the lab's pass@8 before-and-after comparison test, and what did it show?</summary>

Whether RL made new prompts solvable or only made the model pick its already-available correct answers more often. If greedy accuracy rises while pass@8 stays flat, RL sharpened the distribution; if pass@8 also rises, prompts with no correct sample among 8 before now have one. In the lab pass@1 rose much more than pass@8 (quick run: greedy +10.5 points, pass@8 +6), so most of the gain is sharpening with a little expansion, which is also what the 2025–2026 evidence says about short RLVR runs.
</details>

## Key takeaways

- RLVR = policy gradient with a reward computed by a program; GRPO's only structural change to REINFORCE is the group-mean baseline, which removes the critic.
- Advantages are group-relative: A_i = (r_i − mean)/std; all-equal groups carry no signal and are skipped (dynamic sampling). The verifier must be strict: every loose clause in it is an exploit.
- The objective is the clipped per-token surrogate of Chapter 18 with a per-answer advantage, averaged over tokens (DAPO) or answers (original GRPO), plus an optional k₃ KL that 2025–2026 recipes usually set to zero.
- RL beats more SFT once labelled data is exhausted: in the lab, a model that had memorised its 500 labels gained 10–15 held-out points from unlabelled prompts, where more SFT on the labels did not; from an under-trained model, more SFT wins.
- Most of the gain is sharpening (pass@1 rises much more than pass@8); majority voting converts a sharper distribution into accuracy at inference.
- DAPO's clip-higher, Dr. GRPO's un-normalised advantages, GSPO's sequence ratio and CISPO's un-zeroed gradients answer failures (entropy collapse, length bias, ratio noise) that appear at scale; at toy scale they make no measurable difference.

## Going deeper

- Shao, Z. et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" (2024). Introduces GRPO. https://arxiv.org/abs/2402.03300
- DeepSeek-AI. "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" (January 2025). R1-Zero, the aha-moment excerpt, the multi-stage recipe. https://arxiv.org/abs/2501.12948
- 🆕 Yu, Q. et al. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale" (2025). Clip-higher, dynamic sampling, token-level loss, overlong shaping.
- 🆕 Liu, Z. et al. "Understanding R1-Zero-Like Training: A Critical Perspective" (Dr. GRPO, 2025). The length and std biases; reflective phrases already present in base models.
- 🆕 Zheng, C. et al. "Group Sequence Policy Optimization" (GSPO, Qwen, 2025). Sequence-level importance ratios.
- 🆕 MiniMax. "MiniMax-M1" (2025), section on CISPO. Clipping the importance weight instead of the token update.
- 🆕 "Geometric-Mean Policy Optimization" (2025). https://arxiv.org/abs/2507.20673
- 🆕 Yue, Y. et al. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" (2025) and Liu, M. et al. "ProRL" (2025): the two sides of the sharpening debate of Step 8.
- 🆕 ParaThinker (2025, https://arxiv.org/abs/2509.04475); parallel test-time scaling for latent reasoning (ACL 2026, https://arxiv.org/abs/2510.07745); Fork-Think with Confidence (2026, https://arxiv.org/abs/2606.31484); adaptive rollout (2026, https://arxiv.org/abs/2602.14338).
- 🆕 A readable 2026 survey of the GRPO family and its failure modes: https://www.turingpost.com/p/reasoning-rl-in-2026

---

← [Chapter 18](18-rl-for-llms.md) · [Course home](../README.md) · [Chapter 20](20-distillation.md) →
