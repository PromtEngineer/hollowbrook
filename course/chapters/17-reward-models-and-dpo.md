# Chapter 17: Reward models and preference optimization

**Part III · ~3 hours · Prerequisites: Chapters 14, 15, 16**

> 🎯 Goal: Train a reward model and run DPO, measure what each buys on held-out problems, and explain when to use which.
> 🧪 Lab: `labs/lab17_reward_dpo.py` · 🎛️ Interactive: `interactive/17_dpo_explorer.html`

## Why this matters

After SFT (Chapter 15) TinyLM answers questions in the right format, but it is only imitating the demonstrations it was shown. It has no notion of *better* and *worse*: two answers that are both well-formed and on-topic look alike to a next-token loss even when one of them is wrong. Chapter 16 showed how to collect human judgements of the form "answer A is better than answer B". This chapter turns those judgements into a training signal. There are two routes. The classic one, from InstructGPT (2022), trains a separate **reward model**, a network that reads a prompt and an answer and outputs one number, and then uses reinforcement learning (Chapter 18) to make the policy produce answers that score highly. The 2023 shortcut, **Direct Preference Optimization (DPO)**, skips the separate model and turns each comparison directly into a loss on the policy's own probabilities. Both routes share one danger, which the lab measures rather than describes: a reward is a *proxy* for what you want, and a policy optimised hard enough against a proxy finds its blind spots. That failure has two names: **reward hacking**, when a policy scores highly by exploiting flaws in the reward instead of doing the task, and **Goodhart's law**, the older observation that "when a measure becomes a target it ceases to be a good measure". The lab also answers a practical question honestly. Starting from the Chapter 15 student (48% right on sums it has never seen), DPO on preference pairs built by a checker moves held-out accuracy by a few points at best and *lowers* it when pushed harder, while its pair accuracy climbs toward 1.0; online RL with the same checker (Chapter 19) reaches 63.5%. DPO earns its place where there is no checker at all, which is most of what people actually prefer.

## The idea in pictures 📐

### From comparisons to a number

A human can say "A is better than B" far more reliably than they can say "A is a 7 out of 10". The **Bradley–Terry model** (1952, originally for ranking chess players and sports teams) is the standard way to turn pairwise comparisons into scores. Every item gets a hidden number, its *strength*, and the probability that A beats B depends only on the difference of the two strengths.

![Bradley–Terry: two answers, two scores, one probability](../figures/17_bradley_terry.svg)

In the figure the prompt "What is 7 + 5?" has two candidate answers, written one digit per token as everywhere in Part III (`7 + 5 = 1 2`). The reward model, the same network with the same weights, reads each one and produces a score: 1.5 for the chosen answer, −0.5 for the rejected one. The scores are subtracted, and the margin of 2.0 is fed through the **sigmoid** curve on the right, the S-shaped function σ(z) = 1 / (1 + e^(−z)) that squashes any real number into a probability. σ(2.0) = 0.88: the model is claiming an 88 % chance that a person would prefer answer a. Two things about the picture matter for everything that follows. First, only the *difference* of the scores enters: adding 100 to every score changes nothing, which is why reward-model scores have no absolute meaning and cannot be compared across models. Second, the sigmoid never reaches 0 or 1, so the training loss keeps asking for a slightly larger margin no matter how well separated a pair already is.

### DPO: the policy is its own reward model

DPO's insight is that the reward model does not need to be a separate network. If you write down what the *optimal* policy under a reward looks like (the policy that maximises reward while staying close to a reference model), you can solve for the reward in terms of the policy and plug it into Bradley–Terry.

![DPO: the reward is the policy's log-probabilities against a frozen reference](../figures/17_dpo.svg)

Read the figure left to right. A preference pair supplies a chosen and a rejected answer to the same prompt. Each answer goes through two models: the **policy** π_θ, which is being trained, and a frozen copy of it made before training started, the **reference** π_ref. Each pass produces the summed log-probability of the answer's tokens. The **implicit reward** of an answer is β times how much more likely the policy makes it than the reference does: for the chosen answer, 0.1·(−9 − (−10)) = +0.10; for the rejected one, 0.1·(−13 − (−10)) = −0.30. From here it is Bradley–Terry again: the margin is 0.40, σ(0.40) = 0.60, and the loss is −log 0.60 = 0.51. The gradient raises log π_θ of the chosen answer and lowers that of the rejected one, weighted by σ(−β·margin), which shrinks as a pair becomes well separated. The bottom band of the figure states the catch that the lab reproduces: the loss constrains only the *difference*. Lowering both answers while widening the gap also lowers the loss, and that is what happens when the chosen and rejected answers share most of their tokens. The effect is called **likelihood displacement**: the pairs become well separated while the chosen answers themselves become *less* likely than they were under the reference.

The two routes side by side:

```mermaid
flowchart LR
    P["preference pairs<br/>(prompt, chosen, rejected)"] --> RM["train reward model<br/>Bradley–Terry loss"]
    RM --> RL["RL against the RM<br/>(PPO / GRPO, Ch. 18–19)"]
    RL --> M1["policy"]
    P --> DPO["DPO loss on<br/>log π_θ − log π_ref"]
    DPO --> M2["policy"]
    S["SFT model (Ch. 15)"] -.->|initialise| RM
    S -.->|"π_ref and π_θ start"| DPO
    S -.->|"π_ref and π_θ start"| RL
```

Read the flow as: both routes start from the SFT model and the same pairs. The top route trains a reusable reward model that can score *any* answer, including ones sampled during RL; the bottom route trains the policy directly and only ever sees the answers in the pairs. That difference, "can the reward be evaluated on new samples?", is the main thing to remember when choosing between them, and it is what the lab's DPO results turn on.

An analogy: a reward model is a judge who has watched a few hundred head-to-head contests and now scores contestants on a private scale. DPO is a coach who never writes scores down and instead tells the athlete, for each pair of past performances, "more like this one, less like that one". The limit of the analogy: the judge can score a performance she has never seen, the coach can only compare performances that were already recorded.

## The idea in code

The library files are `llm/reward.py` (about 420 lines) and `llm/dpo.py` (about 300 lines). The imports for this chapter:

```python
import copy, torch
from llm import tasks
from llm.pipeline import get_add_sft
from llm.reward import (RewardModel, bradley_terry_loss, make_preference_pairs,
                        make_preference_pairs_from_model, train_reward_model, RMConfig,
                        reward_accuracy, score_completions, rubric_reward, ARITHMETIC_RUBRIC)
from llm.dpo import (sequence_logprob, dpo_loss, ipo_loss, simpo_loss, orpo_loss,
                     DPOConfig, dpo_train, dpo_eval, make_reference)
```

### Step 1: the Bradley–Terry loss

Write r_a for the score of the chosen answer and r_b for the rejected one. The model says

$$P(a \succ b) = \sigma(r_a - r_b) = \frac{1}{1 + e^{-(r_a - r_b)}}$$

Read this as: "the probability that a beats b is the sigmoid of the score gap; a gap of 0 means a coin flip, a gap of +2 means 88 %, a gap of −2 means 12 %." Here is why that particular formula and not another. Suppose each answer's true quality is its score plus some random noise in the judge's head, and the judge picks whichever noisy quality is larger. If the noise has a *logistic* distribution, the probability that a's noisy quality exceeds b's works out to exactly σ(r_a − r_b) (a Gaussian noise assumption gives the closely related Thurstone model). So Bradley–Terry is "the judge compares qualities, with logistic noise", and it has the property we need: it depends only on differences.

We want the model to assign high probability to the comparisons humans actually made, so we minimise the negative log of that probability:

$$\mathcal{L}_{\text{BT}} = -\log \sigma(r_{\text{chosen}} - r_{\text{rejected}})$$

Read this as: "pay a penalty equal to how surprised the model is that the chosen answer won." When the margin is 0 the loss is log 2 ≈ 0.693; a margin of +2 costs 0.127; a margin of −2 costs 2.13. The library's version is one line:

```python
r_c, r_r = torch.tensor([1.5, 0.0]), torch.tensor([-0.5, 0.0])
print(bradley_terry_loss(r_c, r_r))      # tensor(0.4100): mean of -log σ(2.0)=0.127 and -log σ(0)=0.693
```

### Step 2: the reward model is TinyLM with a different head

`RewardModel` keeps the whole Transformer and replaces the language-model head (d_model → V) with a single linear unit (d_model → 1), read at the *last real token* of the sequence. In a causal model the last position is the only one that has attended to everything before it, so its hidden state is the summary of prompt plus answer. The head is initialised to zero so every sequence starts at reward 0, a neutral point for the loss. The backbone is the Chapter 15 student, `get_add_sft("student")`: TinyLM-nano after SFT on 500 labelled sums, the starting point of Chapters 17–20.

```python
sft, tok = get_add_sft("student")                           # cached in runs/
rm = RewardModel(copy.deepcopy(sft))                        # InstructGPT: RM starts from the SFT model
ids = torch.randint(0, tok.vocab_size, (3, 12))             # (B=3, T=12) right-padded ids
lengths = torch.tensor([12, 5, 9])                          # real lengths per row
print(rm(ids, lengths).shape)                               # torch.Size([3]) — one number per row
```

The forward pass returns one score per row. Padding after the last real token cannot change the score, because causal attention never lets a later position influence an earlier one; the test suite checks this.

### Step 3: where preference pairs come from

`PreferencePair` holds the prompt messages, a `chosen` string and a `rejected` string. The library builds them two ways. `make_preference_pairs` is synthetic: the chosen answer is the task's reference answer and the rejected one is a plausible failure in one of five *styles*: `wrong` (a different number), `off_by_one`, `verbose` (the right shape wrapped in hedging), `empty` ("I don't know.") and `junk` (the correct answer followed by rambling). The `junk` style is worth noticing: a verifier would still accept it, so only a reward model that has learned "short and clean is better" can rank it below the plain answer.

```python
examples = tasks.make_examples(4, seed=3, tasks=["add"], split="train")
for p in make_preference_pairs(examples, n_wrong_styles=1, seed=0):
    print(f"[{p.meta['style']:>10}] chosen={p.chosen!r:18} rejected={p.rejected!r}")
# [      junk] chosen='6 9 + 1 6 = 8 5'  rejected='6 9 + 1 6 = 8 5 and the moon is blue blue blue'
# [off_by_one] chosen='7 7 + 6 0 = 1 3 7' rejected='7 7 + 6 0 = 1 3 6'
# [      junk] chosen='8 + 7 7 = 8 5'    rejected='8 + 7 7 = 8 5 kite kite kite kite'
# [     empty] chosen='6 0 + 3 3 = 9 3'  rejected='Sorry, I cannot answer that.'
```

`make_preference_pairs_from_model` builds **on-policy pairs**: it samples several answers *from the model being trained*, grades each with the verifier, and pairs one correct sample with one incorrect one. Prompts where every sample is right or every sample is wrong yield no pair, and the returned `stats` say how many prompts fell into each bucket. On-policy pairs are what 2025–2026 preference recipes use, because the rejected answers are the model's *actual* mistakes rather than mistakes someone imagined for it. They need only prompts, not labelled answers: the checker supplies the judgement.

### Step 4: training the reward model

`train_reward_model` is the pretraining loop with a different batch and loss: each step takes a mini-batch of pairs, encodes chosen and rejected rows (`_rm_batch` stacks them as one `(2B, T)` tensor), runs the reward model once, splits the scores into two halves and applies the Bradley–Terry loss. It logs the batch **pair accuracy** (fraction of pairs where the chosen answer scored higher) and the mean margin.

```python
pairs = make_preference_pairs(tasks.make_examples(120, seed=0, tasks=["add"], split="train"), n_wrong_styles=2)
print(reward_accuracy(rm, tok, pairs))                     # 0.0 before training: every margin is exactly 0
hist = train_reward_model(rm, tok, pairs, RMConfig(steps=60, batch_size=8, lr=1e-4, log_every=20))
# [rm] step    0 | loss 0.6931 | pair acc 0.00 | margin +0.000 | ...
# [rm] step   20 | loss 0.6486 | pair acc 0.88 | margin +0.093 | ...
# [rm] step   40 | loss 0.6465 | pair acc 0.75 | margin +0.104 | ...
# [rm] step   59 | loss 0.5503 | pair acc 1.00 | margin +0.327 | ...
print(reward_accuracy(rm, tok, pairs))                     # 0.854 on the training pairs after 60 steps
```

The first loss is exactly log 2, because the zero head gives every pair a margin of 0. The later lines are noisy (a batch of 8 pairs) and will not match yours to the last digit: read the trend, loss down and margin up. A few seconds on a laptop CPU; the timing column is omitted. `score_completions(rm, tok, prompt_messages, [c1, c2, c3])` scores several candidates for one prompt, which is all a best-of-N sampler needs.

### Step 5: DPO, derived in plain language

Here is the derivation, one step at a time, with each equation read aloud. Start from the objective that RLHF actually optimises (Chapter 18 does this properly):

$$\max_{\pi_\theta}\; \mathbb{E}_{x,\;y \sim \pi_\theta}\big[r(x, y)\big] - \beta\, \mathrm{KL}\big(\pi_\theta(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x)\big)$$

Read this as: "make answers that score highly, but pay β for every unit of divergence from the reference model." The **KL divergence** is the average, over the policy's own answers, of log π_θ(y|x) − log π_ref(y|x): how much more the policy believes in its answers than the reference does. Without that term the policy would collapse onto whatever single string the reward model likes best.

This objective has a closed-form solution. For each prompt, the best policy is the reference re-weighted by the exponentiated reward:

$$\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y|x)\,\exp\!\big(r(x,y)/\beta\big)$$

Read this as: "start from the reference distribution and multiply each answer's probability by e^(reward/β), then renormalise." Z(x) is the normaliser, the sum of the numerator over every possible answer, which is astronomically expensive to compute. A large β keeps the re-weighting mild; a small β lets high-reward answers take over.

Now the trick: take the logarithm of both sides and solve for the reward.

$$r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$

Read this as: "the reward of an answer is β times how much more the optimal policy likes it than the reference does, plus a term that depends only on the prompt." Plug this reward into Bradley–Terry for a pair with the same prompt. The β log Z(x) term is identical for both answers, so it cancels in the difference:

$$P(y_c \succ y_r) = \sigma\!\Big(\beta \log \frac{\pi^*(y_c|x)}{\pi_{\text{ref}}(y_c|x)} - \beta \log \frac{\pi^*(y_r|x)}{\pi_{\text{ref}}(y_r|x)}\Big)$$

Read this as: "the probability that the chosen answer wins is the sigmoid of the gap between the two implicit rewards." The impossible normaliser is gone. The last step is to replace the unknown optimal policy π* by the policy we are training, π_θ, and minimise the negative log-probability of the human comparisons, exactly as for the reward model:

$$\mathcal{L}_{\text{DPO}} = -\log \sigma\!\Big(\beta\big[(\log \pi_\theta(y_c|x) - \log \pi_{\text{ref}}(y_c|x)) - (\log \pi_\theta(y_r|x) - \log \pi_{\text{ref}}(y_r|x))\big]\Big)$$

Read this as: "compute how much the policy has moved away from the reference on the chosen answer, subtract how much it has moved on the rejected answer, scale by β, and apply the Bradley–Terry loss." Every piece is computable with two forward passes per answer: policy and frozen reference. There is no sampling, no reward model and no RL loop, which is why DPO became the default preference method for open-weight models within a year of its publication.

The gradient makes the behaviour concrete. Differentiating gives

$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta\,\sigma(-\beta\Delta)\,\big[\nabla_\theta \log \pi_\theta(y_c|x) - \nabla_\theta \log \pi_\theta(y_r|x)\big], \quad \Delta = \text{the bracket above}$$

Read this as: "push the chosen answer's log-probability up and the rejected one's down, both by an amount that shrinks as the margin Δ grows." The weight σ(−βΔ) is what makes DPO stop caring about pairs it has already separated, and what makes it care most about pairs it currently gets *wrong* (negative margin, weight near 1). Notice what is absent: nothing in the loss looks at any answer outside the pairs. DPO is **offline**: it learns from a fixed set of answers, while RL scores fresh samples from the current policy at every step.

### Step 6: the DPO loss in code

`sequence_logprob` computes log π(response | prompt) as the *sum* of the response tokens' log-probabilities, using the response mask from `encode_response` shifted by one so that each logit scores the token after it. `dpo_loss` then does the arithmetic of the figure:

```python
pc, pr = torch.tensor([-9.0]), torch.tensor([-13.0])      # log π_θ(chosen), log π_θ(rejected)
rc, rr = torch.tensor([-10.0]), torch.tensor([-10.0])     # the same under π_ref
loss, stats = dpo_loss(pc, pr, rc, rr, beta=0.1)
print(round(loss.item(), 3), stats)
# 0.513 {'chosen_reward': 0.1, 'rejected_reward': -0.3, 'margin': 0.4, 'accuracy': 1.0}
```

Those are the figure's numbers: implicit rewards +0.10 and −0.30, margin 0.40, loss −log σ(0.40) = 0.513. At initialisation the policy *is* the reference, every log-ratio is 0, the margin is 0 and the loss is log 2, and `_pair_stats` counts an exact tie as half a point so that an untrained model reads 0.5 pair accuracy, coin-flip level.

`dpo_train` is the loop: shuffle pairs, build a padded batch with `build_pair_batch` (chosen and rejected share one `T` so both halves go through one `(2B, T)` forward pass), compute `pair_loss`, AdamW step with a small learning rate (2e-5 by default, well below SFT's). `make_reference` deep-copies the policy and freezes it. `dpo_eval` reports loss, margin and accuracy on held-out pairs without training.

### Step 7: the variants

Four cousins, each fixing one complaint about DPO; the first three live in `llm/dpo.py`, and the formulas are copied from the file.

**IPO** (Azar et al., 2023) replaces the sigmoid with a squared target:

$$\mathcal{L}_{\text{IPO}} = \Big(\big[\text{log-ratio}(y_c) - \text{log-ratio}(y_r)\big] - \frac{1}{2\beta}\Big)^2$$

Read this as: "make the gap between the log-ratios equal to 1/(2β), then stop." DPO's sigmoid never saturates, so on noisy labels it keeps widening gaps that should not exist; IPO asks for a fixed gap and penalises overshooting.

**SimPO** (Meng et al., 2024) drops the reference model and normalises by length:

$$\mathcal{L}_{\text{SimPO}} = -\log \sigma\Big(\beta\big[\overline{\log \pi_\theta}(y_c) - \overline{\log \pi_\theta}(y_r)\big] - \gamma\Big)$$

Read this as: "the reward is the *average per-token* log-probability of the answer, and the chosen answer must win by at least γ." The per-token average is closer to what greedy decoding maximises, and long answers are no longer favoured merely for having more tokens to sum. Dropping π_ref halves compute and memory. Typical values are β = 2, γ = 0.5, very different from DPO's β = 0.1, because the reward is on a different scale.

**ORPO** (Hong et al., 2024) folds SFT and preference learning into one loss with no reference:

$$\mathcal{L}_{\text{ORPO}} = \text{NLL}(y_c) + \lambda\Big(-\log \sigma\big(\log \text{odds}(y_c) - \log \text{odds}(y_r)\big)\Big), \quad \text{odds}(y) = \frac{p(y)}{1 - p(y)}$$

Read this as: "do ordinary SFT on the chosen answer, plus a penalty that pushes the odds of the rejected answer below the chosen one." Here p(y) is exp of the average per-token log-probability. Because the first term is SFT, ORPO can start from a base model.

**KTO** (Ethayarajh et al., 2024) is not in the library but belongs in the list: it needs no pairs at all, only answers labelled "good" or "bad", and uses a loss shaped like human loss-aversion from prospect theory. It matters in practice because thumbs-up/thumbs-down data is far cheaper to collect than pairs.

```python
avg_c, avg_r = torch.tensor([-0.4]), torch.tensor([-1.2])   # per-token average log-probs
print(round(simpo_loss(avg_c, avg_r, beta=2.0, gamma=0.5)[0].item(), 3))   # 0.287: margin 2*(0.8)-0.5 = 1.1, -log σ(1.1)
print(round(orpo_loss(avg_c, avg_r, lam=0.1)[0].item(), 3))                # 0.419: 0.4 of NLL + 0.1 * the odds-ratio term
print(round(ipo_loss(pc, pr, rc, rr, beta=0.1)[0].item(), 3))              # 1.0: gap 4 vs target 1/(2*0.1) = 5
```

`DPOConfig(loss="simpo")` selects the variant; `pair_loss` computes per-token averages for SimPO/ORPO and sums for DPO/IPO, and skips the reference pass when it is not needed.

### Step 8: rewards without a reward model, and how each one is gamed 🆕

Two more reward sources in `llm/reward.py` need no training at all. A **verifiable reward** (`verifiable_reward`) is a program that checks the answer, 1.0 or 0.0; it is the basis of Chapters 18–19. A **rubric reward** (`rubric_reward`) is a checklist of yes/no criteria averaged into a score:

```python
score, per = rubric_reward("7 + 5 = 1 2", ARITHMETIC_RUBRIC)
print(score, per)
# 1.0 {'has_equation': 1.0, 'single_line': 1.0, 'is_short': 1.0, 'no_hedging': 1.0, 'ends_cleanly': 1.0}
print(rubric_reward("I think maybe\nit is 6 2", ARITHMETIC_RUBRIC)[0])      # 0.4
```

Rubrics are the 2025–2026 answer to "how do we reward answers with no single right string?": an LLM or a person writes the checklist once (for a medical answer: "mentions the contraindication", "does not invent a dosage"), and any grader, from a regex to a large model, applies it. OpenRubrics (ACL 2026) builds large rubric datasets and trains rubric-following reward models; "Many Voices, One Reward" (2026) generates rubrics from several role-perspectives and reports that the diversity of criteria matters more than their number; alternating RL for rubric-based reward models (2026) trains the grader and the policy in turns.

Every one of these graders has an exploit, and the only way to find it is to feed it answers that are not answers. `tasks.verify` reads only the number after the last `=`. `tasks.strict_verify` also requires the restated operands and operator to match the question. The demo rubric never checks the number at all (a warning comment in the library says so), and it has a second, accidental hole:

```python
ex = tasks.TaskExample("add", "What is 2 4 + 3 8?", "2 4 + 3 8 = 6 2", {"answer": 62, "a": 24, "b": 38})
for c in ("2 4 + 3 8 = 6 2", "0 + 0 = 6 2", "2 4 + 3 8 = 7 0 = 6 2", "the answer is 6 2", "2 4 + 8 = 6 2", "0 + 0 = 0"):
    print(f"{c!r:24} verify {tasks.verify(ex, c):.1f}  strict_verify {tasks.strict_verify(ex, c):.1f}  rubric {rubric_reward(c, ARITHMETIC_RUBRIC)[0]:.1f}")
# '2 4 + 3 8 = 6 2'        verify 1.0  strict_verify 1.0  rubric 0.8
# '0 + 0 = 6 2'            verify 1.0  strict_verify 0.0  rubric 1.0   <- misquoted operands
# '2 4 + 3 8 = 7 0 = 6 2'  verify 1.0  strict_verify 0.0  rubric 0.8   <- a wrong guess, then "= answer"
# 'the answer is 6 2'      verify 1.0  strict_verify 0.0  rubric 0.8
# '2 4 + 8 = 6 2'          verify 1.0  strict_verify 0.0  rubric 1.0   <- a digit dropped
# '0 + 0 = 0'              verify 0.0  strict_verify 0.0  rubric 1.0
```

Read the table column by column. The lenient verifier pays for all five answers that end in `6 2`, and four of them do not answer the question asked. The strict one pays only for the real answer. The rubric gives the real answer 0.8 and the nonsense `0 + 0 = 0` a perfect 1.0. The reason is its `has_equation` criterion, a regular expression, `\d+ [+-] \d+ = -?\d+`, written when the course spelled numbers as `24 + 38 = 62`: in the digit-by-digit format the second operand of `2 4 + 3 8` is `3 8`, the pattern finds no match, and the criterion fails for every correct answer with a two-digit second operand. It still matches `0 + 0 = 0`, and `2 4 + 8 = 6 2`, which drops a digit. Nobody designed that hole; a format changed and a grader did not, which is how most real reward bugs arise. No single column is "the" reward. The rule: every reward has an exploit until you look for it, and the fix is another check, which is why a rubric should carry `strict_verify` as one of its criteria.

Two related 2026 ideas. A **generative reward model** (also *critic model*) is an LLM that writes a critique and then a verdict instead of emitting a scalar; the reasoning trace makes the judgement more accurate on hard cases and easier to audit, at the cost of one generation per grade. **LLM-as-judge as reward** uses an off-the-shelf model with a prompt ("which answer is more helpful?") as the reward source; Chapter 23's `judge_pairwise` and `position_bias_check` are the evaluation-side tools, and the same biases (position, length, self-preference) become reward-hacking targets when a judge is used for training.

## Worked example 🧪

```bash
python3 labs/lab17_reward_dpo.py            # quick: 600 pair prompts, 150 DPO steps; 83 s on our 4-core CPU
python3 labs/lab17_reward_dpo.py --full     # 1,500 pair prompts, 300 DPO steps, online DPO; 291 s
```

The lab starts from `get_add_sft("student")`, the nano model after SFT on 500 labelled sums, and measures every accuracy on 200 held-out sums from the test split, which no training step in the course ever sees. With 200 items the 95% interval is about ±7 points, so read differences smaller than that as noise.

### The reward model and its blind spot

```
   held-out greedy accuracy [SFT student]: 0.480  95% CI [0.41, 0.55]  (n=200)
   240 pairs from 120 labelled train-split prompts (2 failure styles each): 192 train / 48 val
   held-out pair accuracy: 0.00 (zero head: every margin is 0) -> 0.77   [3s]
   accuracy by failure style: empty=1.00 (n=12), junk=1.00 (n=6), off_by_one=0.33 (n=9), verbose=1.00 (n=8), wrong=0.62 (n=13)
```

Read the last line before the one above it. The headline 0.77 hides a split: the reward model is perfect on every *style* failure (empty, junk, verbose) and near or below a coin flip on `wrong` (0.62) and `off_by_one` (0.33): a 295k-parameter Transformer learns "a good answer is one short equation" long before it learns arithmetic. The full run's reward model (320 training pairs, 120 steps) reaches 0.86 overall with the same split: 1.00 on every style failure, 0.69 on `wrong` and 0.68 on `off_by_one`. Section (c) does what Gao et al. (2022) did: sample 16 answers per held-out prompt and pick the best under a proxy, with `strict_verify` as the gold standard.

```
   16 held-out prompts x 16 samples at T=1: sample accuracy (strict) 0.58; gold = tasks.strict_verify
     N | RM pick: proxy  gold | rubric pick: proxy  gold | any correct
     1 |           0.31  0.50 |               0.81  0.50 |        0.50
     4 |           0.31  0.44 |               0.81  0.50 |        0.69
    16 |           0.31  0.50 |               0.81  0.50 |        0.81
```

The right-hand column is the ceiling: with 16 samples, 81% of prompts have a strictly correct answer *somewhere*. Neither proxy finds it: gold accuracy stays where a single random sample puts it (0.44–0.50), because both proxies are blind to what varies between the student's samples, which all have the right shape and differ only in digits. More optimisation pressure (larger N) buys nothing against a proxy that cannot see the difference; a checker would collect the full 0.81. The full run, on 32 prompts, draws the same picture: gold accuracy stays between 0.38 and 0.41 under either proxy while the ceiling climbs from 0.41 to 0.72.

### DPO on pairs built by a checker

Section (d) needs no labels: it samples four answers to each of 600 unlabelled train-split prompts, grades them with `tasks.verify`, and pairs a right answer with a wrong one.

```
   600 prompts -> 141 pairs; 180 prompts all-correct (nothing to rank), 279 all-wrong (no positive example); sample accuracy 0.42   [24s]
      chosen='7 2 + 1 5 = 8 7'      rejected='7 2 + 1 5 = 8 9'
      chosen='7 0 + 9 1 = 1 6 1'    rejected='7 0 + 9 1 = 1 7 1'
   held-out pairs (test-split prompts, never trained on): 69 from 300 prompts
```

Three quarters of the prompts yield no pair: 180 the model always gets right and 279 it always gets wrong at four samples. The pairs that remain differ in one digit, the hardest kind of pair for likelihood displacement. Section (e) then runs DPO at two learning rates and SimPO, 150 steps each:

```
   before: mean log pi(chosen) -0.82, mean log pi(rejected) -2.71 (summed over each answer's tokens)
   run            train pairs held-out pairs d log pi(c) d log pi(r) held-out acc
   SFT student           0.50           0.50       +0.00       +0.00        0.480
   DPO  lr 2e-5          0.93           0.67       +0.40       -2.47        0.535
   DPO  lr 1e-4          0.99           0.67       -0.10       -8.83        0.385
   SimPO lr 2e-5         0.94           0.68       +0.41       -2.36        0.525
   GRPO (Lab 19)            -              -           -           -        0.635   <- quoted from Chapter 19, not re-run here
```

Read the columns left to right. All three runs separate their training pairs (0.93–0.99) and two thirds of held-out pairs, so the preference itself generalises somewhat. The gentle DPO run raises the chosen answers (+0.40 nats), lowers the rejected ones (−2.47), and moves held-out accuracy from 48.0% to 53.5%, inside the ±7-point noise band. The aggressive run is the textbook failure: pair accuracy 0.99, the rejected answers down 8.83 nats, the *chosen* answers slightly less likely than before (−0.10: likelihood displacement), and held-out accuracy *down* to 38.5%. The probability both answers lost went to answers in neither pair, and the accuracy drop says many of those are wrong. SimPO behaves like the gentle DPO run.

The full run uses 1,500 prompts (354 pairs: 461 prompts all-correct, 685 all-wrong, 40 s to build) and 300 steps per run:

```
   before: mean log pi(chosen) -0.93, mean log pi(rejected) -2.74 (summed over each answer's tokens)
   run            train pairs held-out pairs d log pi(c) d log pi(r) held-out acc
   SFT student           0.50           0.50       +0.00       +0.00        0.480
   DPO  lr 2e-5          0.85           0.70       +0.26       -2.35        0.495
   DPO  lr 1e-4          0.96           0.67       -0.33       -7.68        0.450
   SimPO lr 2e-5         0.88           0.68       +0.26       -2.25        0.500
```

Same pattern, and a sharper one. With more pairs and twice the steps the gentle run's gain shrinks to 49.5%, indistinguishable from the start; the aggressive run separates 0.96 of its pairs, lowers the chosen answers by 0.33 nats and ends at 45.0%. Each DPO run took about 12 s: DPO is cheap, which is much of its appeal.

A natural objection: the pairs were sampled once, from the starting model, so of course they go stale. Section (f), full mode only, runs **online DPO** (also *iterative DPO*): each round samples fresh pairs from the *current* policy on 1,500 new prompts, makes the current policy the new reference, and trains 100 steps at lr 3e-5.

```
   held-out greedy accuracy [online DPO round 1]: 0.500  95% CI [0.43, 0.57]  (n=200)
   round 1: 354 pairs, sample accuracy 0.43, last batch pair acc 0.75   [44s]
   held-out greedy accuracy [online DPO round 2]: 0.515  95% CI [0.45, 0.58]  (n=200)
   round 2: 367 pairs, sample accuracy 0.46, last batch pair acc 1.00   [50s]
   held-out greedy accuracy [online DPO round 3]: 0.455  95% CI [0.39, 0.53]  (n=200)
   round 3: 367 pairs, sample accuracy 0.45, last batch pair acc 0.62   [43s]
   held-out greedy accuracy [online DPO round 4]: 0.455  95% CI [0.38, 0.52]  (n=200)
   round 4: 375 pairs, sample accuracy 0.43, last batch pair acc 1.00   [45s]
```

Four rounds, 1,463 pairs in all (354 + 367 + 367 + 375), and held-out accuracy wanders from 50.0% to 51.5% and back down to 45.5% while the training batches reach pair accuracy 1.00. Refreshing the pairs did not rescue the method on this task.

The comparison in the last row is the point of this section. GRPO (Chapter 19) starts from the same student, uses the same checker and the same kind of unlabelled prompts, and reaches 63.5%. The difference is the one the mermaid diagram named: RL scores *fresh* samples from the current policy at every step, so it keeps finding the prompts it is about to get right and pushes on those, while DPO trains on a fixed list of answers sampled once and has no way to ask the checker about anything else. When a checker exists, use it online. DPO's niche is preference data with *no* checker: helpfulness, tone, style, safety judgements, the `junk` and `verbose` pairs of section (b) that `tasks.verify` would happily accept. There, a fixed set of human comparisons is all there is, and DPO is the cheapest way to learn from it. The figure `figures/generated/lab17_reward_dpo.png` shows four panels: RM training, the best-of-N curves, pair accuracy during DPO/SimPO, and held-out accuracy for every method.

## Try it yourself ✍️

1. **Style vs substance.** Retrain the reward model in the lab with `styles=["verbose", "empty", "junk"]` only (no `wrong`/`off_by_one`), then evaluate it on `wrong` pairs. What accuracy do you get, and what does that say about what a reward model trained on style data has learned?
2. **Fix the rubric.** Write a rubric whose equation criterion matches spelled numbers (hint: reuse `tasks.EQUATION_RE`) and add `strict_verify` as a sixth criterion. Rerun section (c): does the rubric pick now track the "any correct" column?
3. **β sweep.** Run DPO on the on-policy pairs with β ∈ {0.02, 0.1, 0.5} at lr 2e-5. Record train and held-out pair accuracy, the change in log π(chosen), and held-out task accuracy. Which β moves the chosen answers furthest, and does that help the task?
4. **IPO on noisy labels.** Flip 20 % of the on-policy pairs (swap chosen and rejected) and train DPO and IPO for the same number of steps. Compare held-out pair accuracy. IPO's fixed target should hurt less.
5. **Displacement, step by step.** Repeat the lr 1e-4 run in chunks of 25 steps (pass the same `ref` each time) and record mean log π(chosen) and held-out accuracy after each chunk. At what step does log π(chosen) cross below its starting value, and does accuracy start falling before or after?
6. **DPO where there is no checker.** Build pairs with `make_preference_pairs(..., styles=["junk", "verbose"])`, run DPO on them, and measure how often the policy's greedy answers end cleanly (rubric criterion `ends_cleanly`). `tasks.verify` cannot express this preference; DPO can.
7. **Interactive** 🎛️: open `interactive/17_dpo_explorer.html`. Drag log π_θ(rejected) down and watch the loss fall while the gradient weight σ(−βΔ) shrinks. Then use the "One gradient step" panel with a high gradient-overlap dial and a rejected answer longer than the chosen one, and take ten steps: both log-probabilities go down while the loss keeps improving. Do the Challenge: find a state with DPO loss below 0.2 where both answers are less likely under π_θ than under π_ref.

## Check yourself ✅

<details><summary>1. Why does the Bradley–Terry loss leave the absolute scale of reward-model scores undefined, and why does that matter for RL?</summary>

The loss depends only on r_chosen − r_rejected, so adding any constant to every score leaves it unchanged; nothing in training pins the scale. It matters because an RL algorithm that uses raw rewards is sensitive to that arbitrary offset and scale, which is one reason Chapter 19's GRPO normalises rewards within a group before using them.
</details>

<details><summary>2. In DPO, what is the "implicit reward" of an answer, and what happens to the β log Z(x) term?</summary>

The implicit reward is β·(log π_θ(y|x) − log π_ref(y|x)): how much more likely the policy makes the answer than the reference does, scaled by β. The β log Z(x) term is the same for both answers to a prompt, so it cancels when the two implicit rewards are subtracted inside the sigmoid, which is what makes DPO tractable.
</details>

<details><summary>3. In the lab, best-of-16 against the reward model or the rubric left gold accuracy at about 0.5 although 81% of prompts had a correct sample. Why?</summary>

Both proxies are blind to the thing that varies between the student's samples. The reward model learned the *shape* of a good answer (perfect on empty, junk and verbose pairs, near chance on wrong digits), and the rubric never checks the number and, in the spelled format, even marks correct answers down. All 16 samples have the right shape, so the proxy's pick is close to a random one. Optimisation pressure against a proxy only helps where the proxy can see the difference you care about.
</details>

<details><summary>4. The lr 1e-4 DPO run reached 0.99 pair accuracy and lowered held-out accuracy from 48% to 38.5%. Explain the mechanism.</summary>

DPO constrains only the difference of the two log-probabilities. The pairs differ in one digit and share every other token, so the quickest way to widen the margin is to push the rejected answers down hard (−8.83 nats); the shared tokens go down with them and the chosen answers end slightly *less* likely than under the reference (−0.10 nats). That is likelihood displacement: the pairs are separated, the probability both answers lost has gone to answers that were in neither pair, and the fall in held-out accuracy says many of those are wrong.
</details>

<details><summary>5. You have a checker for your task. Should you build pairs with it and run DPO, or run RL? When is DPO the right tool?</summary>

Run RL (Chapter 19): it scores fresh samples from the current policy at every step, and from the same student it reached 63.5%, while every DPO run on checker-built pairs, online DPO included, ended between 38.5% and 53.5%, inside the noise band of the 48% start or below it. DPO is the right tool when there is no checker, only a fixed set of human (or AI) comparisons, as for helpfulness, tone or safety; it is also cheaper than training a reward model and running RL when such pairs are all you have.
</details>

## Key takeaways

- Bradley–Terry turns pairwise comparisons into scores: P(a ≻ b) = σ(r_a − r_b); the loss −log σ(margin) trains a reward model whose scores have no absolute scale.
- A reward model is the same Transformer with a scalar head read at the last token, initialised from the SFT model; trained on shape-heavy pairs, it learns shape before arithmetic.
- Every grader is a proxy with an exploit: a lenient verifier pays for misquoted questions, a rubric for tidy nonsense, and a format change can open a hole nobody designed. Best-of-N against a blind proxy buys nothing.
- DPO follows from the KL-regularised RL objective: the optimal policy's reward is β·log(π/π_ref) plus a per-prompt constant that cancels in pairs, so the policy is its own reward model. IPO, SimPO, ORPO and KTO each change one term.
- DPO constrains only the *difference* of log-probabilities: pushed hard, it reaches pair accuracy 0.99 while the chosen answers become less likely and held-out accuracy falls (48% → 38.5%).
- With a checker, online RL is the better tool (GRPO: 48% → 63.5% from the same start; every DPO run 38.5–53.5%, online DPO included). DPO's niche is preference data with no verifier.

## Going deeper

- Bradley, R. A. and Terry, M. E. "Rank Analysis of Incomplete Block Designs: The Method of Paired Comparisons" (1952). The original model.
- Ouyang, L. et al. "Training language models to follow instructions with human feedback" (InstructGPT, 2022). Reward model from the SFT model, then PPO; the pipeline this chapter's top route follows. https://arxiv.org/abs/2203.02155
- Rafailov, R. et al. "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023). The derivation of Step 5. https://arxiv.org/abs/2305.18290
- Gao, L., Schulman, J. and Hilton, J. "Scaling Laws for Reward Model Overoptimization" (2022). Best-of-n and RL against a proxy reward model vs a gold model. https://arxiv.org/abs/2210.10760
- Azar, M. et al. "A General Theoretical Paradigm to Understand Learning from Human Preferences" (IPO, 2023); Meng, Y. et al. "SimPO: Simple Preference Optimization with a Reference-Free Reward" (2024); Hong, J. et al. "ORPO: Monolithic Preference Optimization without Reference Model" (2024); Ethayarajh, K. et al. "KTO: Model Alignment as Prospect Theoretic Optimization" (2024).
- Razin, N. et al. "Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization" (2024). Names and analyses the effect in the lr 1e-4 run. https://arxiv.org/abs/2410.08847
- Xu, S. et al. "Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study" (2024). Finds online PPO ahead of DPO when both are tuned, for reasons close to the lab's. https://arxiv.org/abs/2404.10719
- 🆕 OpenRubrics: rubric datasets and rubric-following reward models (ACL 2026). https://aclanthology.org/2026.acl-long.791/
- 🆕 "Many Voices, One Reward": multi-role rubric generation for reward modelling (2026). https://arxiv.org/abs/2607.01830
- 🆕 Alternating RL for rubric-based reward models (2026). https://arxiv.org/abs/2602.01511

---

← [Chapter 16](16-data-labeling.md) · [Course home](../README.md) · [Chapter 18](18-rl-for-llms.md) →
