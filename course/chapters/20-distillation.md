# Chapter 20: Distillation and on-policy distillation

**Part III · ~2.5 hours · Prerequisites: Chapters 15, 18, 19**

> 🎯 Goal: Explain teacher–student training and implement on-policy distillation.
> 🧪 Lab: `labs/lab20_opd.py` · 🎛️ Interactive: none for this chapter (the GRPO simulator `interactive/19_grpo_simulator.html` shows the sampling half of the loop)

## Why this matters

Every frontier lab in 2026 trains one very large model and then ships a family of smaller ones, and the small ones are not trained from scratch on the same recipe: they are **distilled**, meaning trained to imitate the big one. **Distillation** is any procedure in which a **student** model learns from the outputs of a **teacher** model rather than (or in addition to) from a dataset. The reason is cost. Reinforcement learning with verifiable rewards (Chapter 19) is expensive because the only signal is one number per sampled answer; a teacher that already knows the answer can say, for every token the student writes, "that token was fine" or "that token was the mistake", and a dense signal teaches faster than a sparse one. The Thinking Machines write-up of October 2025 reported that this **on-policy distillation** reached the same reasoning-benchmark score as RL for a small fraction of the compute (they report figures in the range of 10–30× cheaper) and it has since become the cheapest stage of the post-training pipeline. In this chapter you build the three classic recipes, in order of age, run them from a `small` TinyLM teacher (83.5% on held-out sums) into a `nano` student on the addition task, and race them against Chapter 19's GRPO at the same number of samples. The result has two halves. When the student is already right about half the time, every method gains a few points and none is clearly ahead. When the student is mostly wrong, most of GRPO's samples earn nothing, two thirds of its groups carry no signal, and it does not move, while on-policy distillation, which grades every token whether the answer was right or not, gains ten points.

## The idea in pictures 📐

There are three ways to learn from a teacher, and they differ in one question: *whose text is the student trained on?*

```mermaid
flowchart LR
    subgraph A["1. logit distillation (2015)"]
        A1["dataset text"] --> A2["teacher logits<br/>(V-way distribution per token)"]
        A1 --> A3["student logits"]
        A2 --> A4["KL(teacher ‖ student)<br/>per position"]
        A3 --> A4
    end
    subgraph B["2. sequence-level / rejection-sampling SFT"]
        B1["teacher samples answers"] --> B2["verifier keeps<br/>the correct ones"]
        B2 --> B3["SFT the student<br/>on teacher text"]
    end
    subgraph C["3. on-policy distillation (2023–2026)"]
        C1["student samples answers"] --> C2["teacher scores<br/>each student token"]
        C2 --> C3["push up tokens the<br/>teacher liked, push down<br/>the ones it did not"]
    end
```

Recipe 1 trains the student on *dataset* text and asks it to copy the teacher's whole probability distribution at every position, not only the correct token. Recipe 2 trains the student on *teacher* text: sample from the teacher, keep what a verifier accepts, fine-tune. Recipe 3 trains the student on *its own* text: the student writes, the teacher grades what it wrote. Recipes 1 and 2 are **off-policy** (the training text was not produced by the policy being trained); recipe 3 is **on-policy** (it was). The distinction matters because of a failure mode called **exposure bias**: a model trained only on good text never sees the states it reaches after making a mistake, so when it does make one at generation time it has no idea how to recover, and errors compound. On-policy training removes exposure bias by construction: the student is corrected in exactly the states it actually visits.

![On-policy distillation: student samples, teacher token log-probs, per-token advantage](../figures/20_opd.svg)

The figure follows one on-policy distillation step on the prompt "What is 7 + 5?". The course writes numbers one digit per token (Chapter 15), so the right answer is `7 + 5 = 1 2`. In box 1 the student samples an answer at temperature 1 and writes `7 + 5 = 1 3`, a wrong sum. In box 2 the *same* token sequence is run through the student (with gradients) and the teacher (frozen), which gives two log-probabilities for every generated token. The table in box 3 subtracts them (the space tokens between digits are left out; both models are certain of them): the **per-token advantage** `A_t = log π_t(y_t) − log π_s(y_t)` is small and positive on `7`, `+`, `5`, `=` and on the first answer digit `1`, which is right, and large and negative on `3`, the one token where the student went wrong and the teacher would have written something else. Box 4 is the update: a REINFORCE step with `A_t` in place of the reward, so `3` is pushed down hard and the rest are nudged up. Compare this with GRPO on the same answer: the verifier would return a single 0 and every token of the answer, including the correct `7 + 5 = 1`, would be pushed down equally. Note that the teacher never generates anything: it only reads.

An analogy: recipe 2 is learning chess by studying grandmaster games; recipe 3 is playing your own games with a grandmaster who comments on every move. The limit of the analogy: a chess coach can explain *why*, whereas the teacher model only supplies a number per token, and if the teacher is wrong the student copies the error with equal confidence.

## The idea in code

The library file is `llm/distill.py` (about 200 lines). Imports for this chapter:

```python
import torch
from llm import tasks, chat
from llm.distill import kd_logit_loss, offline_distill, OPDConfig, on_policy_distill_step, opd_train
from llm.model import TinyLM
from llm.pipeline import get_add_sft, get_tokenizer, run_path
from llm.rl import token_logprobs, response_mask, masked_mean
from llm.generate import sample_group
```

### Recipe 1: logit distillation

**Logit distillation** (Hinton, Vinyals and Dean, 2015) trains the student to match the teacher's full next-token distribution on a fixed text. The loss is the **forward KL divergence** from teacher to student, averaged over the positions the mask selects:

```
L = (1 / Σ mask) · Σ_t mask_t · τ² · Σ_v p_t(v) · [ log p_t(v) − log p_s(v) ]
```

Read this as: at every position, for every vocabulary entry `v`, weight the log-ratio of teacher to student probability by how much the *teacher* believes in `v`, and add it up. The loss is zero only when the two distributions are identical. The **temperature** τ divides both sets of logits before the softmax; τ > 1 flattens the distributions so the student also learns which wrong tokens are nearly right (Hinton's "dark knowledge"), and the τ² factor keeps the gradient scale independent of τ.

```python
tok = get_tokenizer()
teacher = TinyLM.load(run_path("base_small.pt"))
student = TinyLM.load(run_path("base_nano.pt"))
ex = tasks.make_examples(1, seed=0, tasks=["add"], split="test")[0]          # '6 8 + 9 0 = 1 5 8'
ids = torch.tensor([tok.encode(chat.render(ex.messages(), add_generation_prompt=False))])  # (1, T)
with torch.no_grad():
    t_logits, _ = teacher(ids[:, :-1])                       # (1, T-1, V)
s_logits, _ = student(ids[:, :-1])                           # (1, T-1, V), with gradient
mask = torch.ones(1, ids.shape[1] - 1)                       # (1, T-1): every position counts
print(kd_logit_loss(s_logits, t_logits, mask).item())        # 2.88 nats/token (two base models)
print(kd_logit_loss(t_logits, t_logits, mask).item())        # 0.0: identical distributions
```

The catch is the one the figure made: the text came from a dataset, and the student is never asked what *it* would have written.

### Recipe 2: sequence-level distillation, or rejection-sampling SFT

**Sequence-level distillation** (Kim and Rush, 2016) replaces the dataset with teacher samples. Its modern form adds a verifier and is called **rejection-sampling SFT**: sample several answers per prompt from the teacher, keep those the verifier marks correct, fine-tune the student on the survivors with the ordinary masked SFT loss of Chapter 15. This is how the DeepSeek-R1-Distill models of January 2025 were made (about 800k reasoning traces sampled from R1, filtered, then SFT into Qwen and Llama models of 1.5–70B parameters).

```python
teacher, _ = get_add_sft("teacher")                   # small, 4,000 labelled sums: 83.5% on held-out sums
student, _ = get_add_sft("student")                   # nano, 500 labelled sums: 48%
examples = tasks.make_examples(16, seed=7, tasks=["add"], split="train")    # prompts only
torch.manual_seed(0)
out = offline_distill(student, teacher, tok, examples, n_samples=4, sft_steps_n=50)
print(out["keep_rate"], len(out["sft_losses"]))       # 0.484375 (31 of 64 teacher samples were correct), 50
```

`get_add_sft` loads the shared Part III checkpoints (training them once if they are missing). `offline_distill` does the three steps in ten lines: `sample_group` from the teacher, `tasks.verify` to reject, then `sft_steps` (a compact copy of `sft_train`, with the same warmup-then-cosine learning-rate schedule from `llm.optim.lr_at`) on the kept conversations. Two things to notice. The teacher samples at temperature 1, so even an 83.5%-accurate teacher has only about half to two thirds of its samples kept (31 of 64 on these 16 prompts, 66% on the lab's 300); the rest of the sampling budget is wasted. And the student never trains on its own mistakes.

### Recipe 3: on-policy distillation

**On-policy distillation (OPD)** was introduced as "generalized knowledge distillation" by Agarwal et al. (2023), and the Thinking Machines blog (October 2025) made the version below standard. The quantity minimised is the **reverse KL**, the divergence from student to teacher measured on samples from the *student*:

```
KL(π_s ‖ π_t) = E_{y ~ π_s} Σ_t [ log π_s(y_t | y_<t) − log π_t(y_t | y_<t) ]
```

Read this as: on the answers the student actually writes, how much more likely does the student find its own tokens than the teacher does? Reverse KL is **mode-seeking**: it is minimised by a student that places its probability mass only where the teacher's is high, and it does not punish the student for ignoring parts of the teacher's distribution it never samples. Forward KL (recipe 1) is **mode-covering** and forces a small student to spread probability over everything a large teacher might say, including modes it has no capacity to reproduce well.

The gradient is the step the figure drew. Because `E_{y~π_s}[∇ log π_s(y)] = 0`, differentiating the sampled sum directly gives pure noise; the correct gradient is the policy-gradient identity of Chapter 18 with the per-token advantage in place of the reward:

```
A_t = log π_t(y_t) − log π_s(y_t)            (detached)
L   = − (1 / Σ mask) · Σ_t mask_t · A_t · log π_s(y_t)
```

Read this as: every sampled token is a small REINFORCE episode whose reward is the teacher's opinion of that token relative to the student's own. The library function is twenty lines of tensor code:

```python
# the core of on_policy_distill_step (llm/distill.py), on 4 student samples for one prompt
cfg = OPDConfig()
pad_id, end_id = tok.special_tokens["<|pad|>"], tok.special_tokens["<|end|>"]
prompt_ids = chat.encode_chat(tok, examples[0].messages(with_answer=False))
ids = sample_group(student, prompt_ids, 4, cfg.max_new_tokens, stop_ids=[end_id], pad_id=pad_id, seed=0)  # (N, T)
mask = response_mask(ids, len(prompt_ids), pad_id, end_id)                     # (N, T-1)
with torch.no_grad():
    logp_t = token_logprobs(teacher, ids)        # (N, T-1) the teacher grades
logp_s = token_logprobs(student, ids)            # (N, T-1) the student, with gradient
raw_adv = (logp_t - logp_s).detach()             # (N, T-1) per-token advantage
adv = raw_adv.clamp(-cfg.adv_clip, cfg.adv_clip) # OPDConfig.adv_clip = 5.0 nats (see below)
loss = -masked_mean(adv * logp_s, mask)          # scalar
reverse_kl = masked_mean(-raw_adv, mask)         # what the run reports: the unclipped per-token mean
print(round(reverse_kl.item(), 3), round(loss.item(), 3))   # 0.046 -0.0 (a loss near 0 is normal; its gradient is the signal)
```

The `clamp` is a practical detail with a lesson in it. A confident teacher can assign a wrong token a log-probability of −13 while the student gave it −5, an advantage of −8 nats; one such token then outweighs the dozens of small positive advantages in the batch, and the update becomes a noisy lurch driven by a handful of tokens. `OPDConfig.adv_clip = 5.0` caps every per-token advantage at ±5 nats before it multiplies the gradient. This is the same reasoning as PPO's clip in Chapter 18, applied to the advantage rather than the ratio. The clip changes only the update: the `reverse_kl` the step reports is computed from the unclipped advantages, so it is the true per-token divergence on the student's samples.

Three properties follow directly from this code. *Dense signal*: `adv` has one entry per generated token, against one entry per *answer* in GRPO. *No verifier*: nothing in the step checks whether the answer is right; the teacher's log-probabilities are the only supervision, so OPD works on tasks with no checkable answer. *Cheap teacher*: the teacher does one forward pass over text the student already produced, never a decode loop, so a teacher ten times the student's size costs roughly one student-sized training step of extra compute per batch rather than ten decode passes. The price is the one property GRPO does not have: the student can only become as good as the teacher, and it will copy the teacher's mistakes.

Running it is one call:

```python
student, _ = get_add_sft("student")                   # a fresh copy
cfg = OPDConfig(steps=40, prompts_per_step=8, log_every=10)    # group_size 4, lr 1e-4, max_new_tokens 24
history = opd_train(student, teacher, tok, tasks.make_examples(2000, seed=7, tasks=["add"], split="train"), cfg)
# opd step    0 | reverse KL 0.2961 | acc 0.28 | len  13.5 | 0.3s
# opd step   10 | reverse KL 0.1089 | acc 0.50 | len  14.8 | 3.5s
# opd step   20 | reverse KL 0.1006 | acc 0.62 | len  14.5 | 6.9s
# opd step   30 | reverse KL 0.2089 | acc 0.44 | len  14.0 | 10.0s
# opd step   39 | reverse KL 0.1104 | acc 0.56 | len  15.0 | 13.4s
```

Each step samples `group_size × prompts_per_step` answers from the student, grades them with the teacher, and takes one AdamW step. `history[i]["reverse_kl"]` is the curve to watch: it should fall, and accuracy should rise with it if the teacher is competent. With 32 samples per step both curves are noisy (`acc` is the accuracy of the student's own samples on that step's eight prompts), which is why the lab judges every method on 200 held-out sums instead. The `OPDConfig` defaults (400 steps × 16 prompts × 4 samples, lr 1e-4) are the ones tuned for this student and teacher.

## Worked example 🧪

```bash
python3 labs/lab20_opd.py            # quick: ~3 min, plus ~2 min the first time to train the 300-label student
python3 labs/lab20_opd.py --full     # adds offline distillation at 4,800 teacher samples and the sparse-reward race, ~11 min
```

Every model in the lab comes from the shared Part III checkpoints (Chapter 15): the teacher is `get_add_sft("teacher")`, a `small` TinyLM fine-tuned on 4,000 labelled sums; the student is `get_add_sft("student")`, a `nano` TinyLM fine-tuned on 500. The lab also trains, once, a weaker nano student on 300 labels and caches it as `runs/lab20_student300.pt`. The two students set up the chapter's two regimes. A reward is **dense** for a policy when its samples are right often enough that a good share of its groups mix right and wrong answers and so carry a signal (43% of GRPO's groups from the 500-label student), and **sparse** when most samples earn nothing and the few informative groups are not enough to learn from (31% of groups from the 300-label student, whose samples are right about one time in seven). Training prompts are 2,000 train-split sums whose answers no method looks at (offline distillation gets its answers from the teacher, OPD from nobody), and every accuracy is greedy on 200 held-out test-split sums, with pass@8 on 100 of them at temperature 1. All numbers below are pasted from the runs.

**The three models.**

```
   teacher (small, 4,000 labels)                held-out greedy 0.835 [0.79, 0.89]   pass@8 0.93
   student (nano, 500 labels)                   held-out greedy 0.480 [0.41, 0.55]   pass@8 0.63
   weak student (nano, 300 labels)              held-out greedy 0.220 [0.17, 0.28]   pass@8 0.27
```

The two students write the format perfectly; what they get wrong is the sum. That is the "shared thinking patterns" precondition of the 2026 paper discussed below: teacher and students agree on *how* to answer and differ on *what*.

**(a) Logit distillation on one batch.** Eight held-out conversations are rendered through the chat template and both models score every position; `kd_logit_loss` averages the forward KL over the assistant tokens:

```
   tau = 1: KL(teacher || student) on assistant tokens = 0.143 nats/token
   tau = 2: KL(teacher || student) on assistant tokens = 0.662 nats/token
   tau = 4: KL(teacher || student) on assistant tokens = 1.506 nats/token
   teacher vs itself: 0.000000   |   over ALL positions (prompt included): 4.096
```

Read the first line as: on the answer tokens the student's distribution is on average 0.14 nats from the teacher's, small because both are near-certain about the restated question and the spaces and disagree only on some sum digits. Raising τ flattens both distributions and exposes the disagreement in the *tails* (which wrong digits each model considers plausible), and the τ² factor scales it back up, so the reported loss grows; that tail information is the "dark knowledge" logit distillation is designed to transfer. The last line is a warning about masks: over all positions, including the user's question, the KL is 4.1 nats, because neither model was trained to predict the prompt. Distil on the tokens you want to transfer, not on everything.

**(b) One on-policy step by hand.** The lab picks the first held-out sum the student gets wrong and the teacher gets right, samples four student answers, and scores them with both models:

```
   prompt: 'What is 3 3 + 7 7?'   (answer 1 1 0; the student gets it wrong greedily, the teacher right)
   sample 0: '3 3 + 7 7 = 1 1 0'      correct | reverse KL -0.038
   sample 1: '3 3 + 7 7 = 1 2 0'      wrong   | reverse KL  0.383
   per-token table for sample 1:
       token  log pi_s  log pi_t      A_t
         '3'    -0.000    -0.001   -0.001
        ' +'    -0.000    -0.000    0.000
   ...                                          (the question and the spaces: all within 0.002)
         '1'    -0.001    -0.002   -0.001
         '2'    -0.426    -6.292   -5.866
         ' '    -0.000    -0.000    0.000
         '0'    -0.011    -0.263   -0.251
   '<|end|>'    -0.000    -0.000    0.000
   most negative advantage in this sample: -5.87  (the token the teacher would not have written)
```

This is the figure with real numbers. Fourteen of the sixteen generated tokens have advantages within ±0.002: both models are certain about them and the update leaves them alone. The middle digit `2` is the mistake (it should be `1`): the student gave it probability e^−0.43 ≈ 0.65, the teacher e^−6.3 ≈ 0.002, and its advantage of −5.87 (clipped to −5 in the update) carries almost all of the step's gradient for this sample. The final `0` is right, but the teacher is a little less sure of it *after* a wrong `2`, so it gets a small push down too. GRPO's strict verifier would give this whole answer a single 0. The correct sample 0 has a slightly *negative* reverse KL: the teacher likes it more than the student does, so OPD pushes it up, even though nothing in the loop checked that it was right.

**(c) Dense reward: the 500-label student.** Three methods, about 5,000 samples each, from the same start:

```
   offline: teacher wrote 300 x 4 = 1200 answers, the verifier kept 786 (0.66); 150 SFT steps x 8 = 1,200 sequences; 28s
   offline distillation (rejection-sampling SFT) held-out greedy 0.535 [0.46, 0.60]   pass@8 0.69
   OPD 150 x 8 x 4 = 4,800 student samples, 55s; reverse KL first 30 steps 0.243 -> last 30 0.201; sample acc 0.40 -> 0.48
   on-policy distillation, 150 steps            held-out greedy 0.545 [0.47, 0.61]   pass@8 0.67
   GRPO 40 x 8 x 16 = 5,120 samples, 20s; groups skipped (all rewards equal) 0.57
   GRPO, 40 steps                               held-out greedy 0.535 [0.46, 0.60]   pass@8 0.66
```

All three gain five or six points over the 0.48 start, and their confidence intervals overlap almost completely: with a student that is right half the time, a verifier's one number per answer and a teacher's one number per token buy about the same improvement per sample. GRPO is cheapest in wall-clock here (it samples from the nano model and needs no teacher forward pass), but 57% of its groups were all-equal and taught nothing. In the course's longer runs the same picture continues: 25,600 OPD samples reached 57.5% and 38,400 GRPO samples (Chapter 19's default) 63.5%, so with a dense reward and enough samples GRPO catches up and passes a teacher-bounded method.

The full run adds one more line, and it is the most practical result in the chapter:

```
   offline, 4x the teacher samples: 1,200 x 4 = 4800 answers, kept 3140 (0.65), on 1125 distinct new sums; 600 SFT steps; 98s
   offline distillation, 4,800 teacher samples  held-out greedy 0.665 [0.59, 0.73]   pass@8 0.81
```

At the same 4,800 samples, rejection-sampling SFT from the teacher reaches 0.665 (pass@8 0.81), ahead of OPD and GRPO with intervals that barely overlap. Read what it actually did: the teacher plus the verifier manufactured 3,140 correct answers spread over 1,125 distinct prompts, most of them sums outside the student's 500 labels: in effect, a new labelled dataset larger than the one it was trained on. For scale, the same nano model trained on 1,000 human labels (`get_add_sft("nano1000")`) reaches 94%. Offline distillation is a label factory, and when a teacher is accurate and a verifier filters its mistakes it is the first thing to try; its costs are the teacher's generation compute (the 98 s here are mostly the small model decoding) and its blindness to the student's own mistakes, which is what the on-policy methods add afterwards.

**(d) Sparse reward: the 300-label student.** First, a census of where each method's signal would come from, on 16 samples for each of 32 unlabelled prompts:

```
   500-label student (dense)          correct samples 0.24 | GRPO: groups with mixed rewards 9/32 | OPD: wrong answers with a flagged token 385/391
   300-label student (sparse)         correct samples 0.15 | GRPO: groups with mixed rewards 4/32 | OPD: wrong answers with a flagged token 408/435
```

GRPO learns only from groups with mixed rewards, and the weak student produces such a group on 4 prompts in 32; on the other 28 every one of its 16 answers earns the same reward and the group is discarded. OPD learns from every wrong answer in which the teacher flags a token (A_t below −1 nat), which is 408 of 435. Then the race, at 25,600 samples each (full mode):

```
   OPD 400 x 16 x 4 = 25,600 student samples, 291s; reverse KL first 80 steps 0.518 -> last 80 0.317; sample acc 0.20 -> 0.29
   on-policy distillation, 400 steps            held-out greedy 0.325 [0.26, 0.39]   pass@8 0.42
   GRPO 200 x 8 x 16 = 25,600 samples, 91s; groups skipped (all rewards equal) 0.69
   GRPO, 200 steps                              held-out greedy 0.220 [0.16, 0.28]   pass@8 0.30
```

GRPO did not move (0.22 → 0.22): 69% of its groups were skipped, and the remaining third were not enough to shift a model that is right one time in seven. OPD gained ten points (0.22 → 0.325) and raised pass@8 from 0.27 to 0.42, which is *expansion*, not sharpening: sums for which none of eight samples was right before now have a right one, because the teacher's grades point toward digits the student had never been rewarded for. The Thinking Machines write-up puts this in information terms: an RL episode delivers at most about one bit (right or wrong), and none when every sample in the group agrees, whereas a distillation episode delivers a graded verdict on every token. When the student is right half the time the bit is cheap and plentiful, and the two methods tie; when it is mostly wrong, the bit is almost always zero, and the dense signal wins.

Two cautions from the same experiments (the course's Part III measurements, not in the lab). A *same-size* teacher with higher accuracy, `get_add_sft("nano1000")` at 94%, distilled *worse* into the 500-label student than the 83.5% small teacher (0.495 against 0.545 at 4,800 samples): a teacher's accuracy is not the same as the quality of its per-token grades on another model's mistakes. And raising OPD's learning rate to 3e-4 drove the reverse KL down faster (0.30 → 0.10) while held-out accuracy fell to 0.445: the student matched the teacher on the tokens it sampled and got worse on the task. Watch accuracy, not only the KL curve.

The lab saves `figures/generated/lab20_opd.png` (the reverse-KL curves, GRPO's skipped fraction for both starts, and the accuracy of every method) and `runs/lab20_student_opd.pt`, the dense-regime OPD student, which Chapter 23's lab evaluates with everything else.

## 🆕 What the 2026 papers add, and when OPD fails

Three findings, all from 2026, with the level of evidence stated.

- **OPD works when student and teacher share thinking patterns and the teacher has something new to offer.** "Rethinking On-Policy Distillation" (April 2026, arXiv 2604.13016) reports that OPD gains are largest when the student already writes in a style the teacher recognises (so the teacher's per-token opinions are meaningful) *and* the teacher is genuinely more capable on the task; a teacher that only differs in style produces reverse-KL curves that fall without accuracy rising. The same paper's recipe is the **two-stage** one: an off-policy SFT stage on teacher samples first (to get the student into the teacher's style, so that the teacher's grades become informative), then OPD. The lab's dense-regime result is the argument for that order at toy scale: offline distillation was the best single method per sample, and OPD is what can correct the student's own mistakes afterwards (exercise 5 runs the combination). https://arxiv.org/abs/2604.13016
- **Efficiency variants.** Lightning OPD (arXiv 2604.13010), Uni-OPD (arXiv 2605.03677) and DOPD (arXiv 2606.30626) propose ways to reduce the teacher's cost or unify OPD with RL objectives; a survey (arXiv 2606.22793) collects them. These are reported results from single papers and have not yet been reproduced across labs; treat the specific speed-up claims as provisional.
- **OPD is now the standard cheap stage.** Qwen3 (2025) used on-policy distillation from its flagship into its smaller models, and the Thinking Machines post reported reasoning gains at a small fraction of the RL cost. What is settled: OPD is cheaper than RL per unit of improvement whenever a good teacher exists. What is open: how far a student can be pushed past its teacher by mixing OPD with a verifiable reward, and whether the reverse-KL objective's mode-seeking behaviour costs diversity in ways the standard benchmarks do not measure.

**Distillation for reasoning models.** The R1 report of January 2025 made a claim that still holds in 2026: for small models, distilling the reasoning traces of a large RL-trained model (recipe 2) beats running RL on the small model directly, because a small model's own samples rarely contain the long, correct reasoning chains RL needs to reinforce. That is the lab's sparse-reward result at frontier scale: GRPO from the 300-label student had a correct sample in too few groups to learn from, while a teacher's per-token grades still had something to say about every answer. OPD is the natural next step (recipe 3 after recipe 2), which is exactly the two-stage recipe above.

## Try it yourself ✍️

1. **Temperature in logit distillation.** Repeat the `kd_logit_loss` snippet with `temperature=2.0` and `4.0`. Why does the loss grow even though both distributions get flatter? (Hint: print the τ² factor and the KL before multiplying by it.)
2. **Forward vs reverse KL by hand.** Take a teacher distribution `[0.5, 0.5, 0.0]` over three tokens and a student that can only put mass on one token. Compute forward and reverse KL for students `[1, 0, 0]` and `[0.5, 0.5, 0]`. Which objective prefers which student, and why does that match "mode-seeking" vs "mode-covering"?
3. **Break the teacher.** Run `opd_train` with `teacher = copy.deepcopy(student)`. What does the reverse-KL curve do, and why? Then use `base_small.pt` (the *base*, never fine-tuned on sums) as teacher. Does held-out accuracy rise or fall?
4. **Compute accounting.** Count forward passes per step for `on_policy_distill_step` (student sampling, teacher scoring, student scoring) and for `grpo_step` with the same number of samples. Use the lab's wall-clock numbers (OPD 55 s for 4,800 samples, GRPO 20 s for 5,120) to estimate what fraction of OPD's time is the `small` teacher's forward pass.
5. **Two-stage recipe.** From the 500-label student, run offline distillation on 300 prompts (as in (c)), then 150 OPD steps. Compare with each stage alone. Then repeat from the 300-label student: does the offline stage make OPD's reverse KL start lower, and does the combination beat OPD alone in the sparse regime?
6. **How much teacher is enough?** Run offline distillation from the 500-label student with 300, 600, 1,200 and 1,800 prompts (4 teacher samples each, SFT steps = prompts / 2). Plot held-out accuracy against the number of *distinct* sums the verifier kept. Where does the curve sit relative to the human-label results (48% at 500 labels, 94% at 1,000)?
7. **Interactive** 🎛️: in `interactive/19_grpo_simulator.html`, slide P(correct) down to 0.1 and resample: most groups are all-wrong and the advantages vanish. Then imagine each token having its own reward, as in OPD. Which of the simulator's failure modes (all-equal groups, entropy collapse) can OPD not have, and which can it still have?

## Check yourself ✅

<details><summary>1. What is the difference between off-policy and on-policy distillation, in terms of whose text the student is trained on?</summary>

Off-policy distillation (logit KD, rejection-sampling SFT) trains the student on text from a dataset or from the teacher; on-policy distillation trains the student on text the student itself sampled, with the teacher supplying per-token scores. Only the on-policy version corrects the student in the states it actually reaches at generation time.
</details>

<details><summary>2. Why is the naive gradient of the sampled reverse KL useless, and what replaces it?</summary>

The sampled sum Σ_t (log π_s − log π_t) is differentiated with respect to the student, but the expectation of ∇ log π_s under samples from π_s is zero, so the gradient is pure noise. The correct gradient is the score-function (REINFORCE) form: −Σ_t A_t ∇ log π_s(y_t) with A_t = log π_t(y_t) − log π_s(y_t) treated as a constant.
</details>

<details><summary>3. Name two things OPD needs that GRPO does not, and two things GRPO needs that OPD does not.</summary>

OPD needs a teacher model and enough capacity overlap that the teacher's per-token opinions are meaningful for the student; it also cannot exceed the teacher. GRPO needs a verifier (or reward model) and a group of samples per prompt so that the group mean can serve as a baseline; it also needs groups with mixed rewards, or the step is wasted.
</details>

<details><summary>4. Why does reverse KL suit a small student better than forward KL?</summary>

Reverse KL is minimised by a student that puts its mass where the teacher's mass is high and ignores the rest (mode-seeking); forward KL forces the student to cover every mode of the teacher (mode-covering). A small student cannot represent everything a large teacher can, so covering makes it mediocre everywhere while seeking lets it be good where it can be.
</details>

<details><summary>5. From the 300-label student, GRPO stayed at 22% while OPD reached 32.5% on the same number of samples. Why, and what would change if the student were right half the time?</summary>

GRPO learns only from groups whose rewards differ; a student that is usually wrong produces all-wrong groups (69% were skipped in the lab, and only 4 of 32 census prompts had a mixed group), so almost every sample carries no signal. OPD's teacher grades every token of every answer, wrong ones included, so the student is told *which* digit was wrong even when no sample was right. With a student that is right half the time, more groups are mixed (43% in the lab's dense run), GRPO's one bit per answer is cheap and informative, and the lab found the two methods about even per sample.
</details>

## Key takeaways

- Distillation trains a student on a teacher's outputs; the three recipes differ in whose text is used: a dataset (logit KD), the teacher's (rejection-sampling SFT), or the student's own (OPD).
- OPD minimises the reverse KL on student samples; the gradient is REINFORCE with a per-token advantage `log π_t − log π_s`, a dense signal instead of GRPO's one number per answer, and it needs no verifier.
- With a dense reward (student right half the time) OPD and GRPO gained about the same per sample; with a sparse reward (student mostly wrong) OPD gained ten points and raised pass@8 while GRPO did not move.
- Offline distillation with a verifier is a label factory: at 4,800 teacher samples it was the best method in the lab, because it turned the teacher into thousands of new correct examples.
- A more accurate teacher is not automatically a better one, and a falling KL is not the same as rising accuracy: measure the task.
- 🆕 2026 practice: off-policy distillation first, then OPD, then RL where a verifier exists; distilling from a strong RL-trained model beats running RL on a small model directly (R1, 2025).

## Going deeper

- Hinton, G., Vinyals, O. and Dean, J. "Distilling the Knowledge in a Neural Network" (2015). Logit distillation and the temperature trick. https://arxiv.org/abs/1503.02531
- Kim, Y. and Rush, A. "Sequence-Level Knowledge Distillation" (2016). Training on teacher samples instead of teacher logits. https://arxiv.org/abs/1606.07947
- Agarwal, R. et al. "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes" (GKD, 2023). The reverse-KL, student-samples formulation. https://arxiv.org/abs/2306.13649
- DeepSeek-AI. "DeepSeek-R1" (January 2025), section on distillation: rejection-sampling SFT of R1 traces into 1.5–70B models. https://arxiv.org/abs/2501.12948
- 🆕 Thinking Machines. "On-Policy Distillation" (October 2025). The recipe this chapter implements and the cost comparison with RL. https://thinkingmachines.ai/blog/on-policy-distillation/
- 🆕 "Rethinking On-Policy Distillation" (April 2026). When OPD works and the two-stage recipe. https://arxiv.org/abs/2604.13016
- 🆕 Lightning OPD (2026) https://arxiv.org/abs/2604.13010 , Uni-OPD https://arxiv.org/abs/2605.03677 , DOPD https://arxiv.org/abs/2606.30626 , and a survey https://arxiv.org/abs/2606.22793 . Efficiency variants; single-paper results.

---

← [Chapter 19](19-grpo-and-rlvr.md) · [Course home](../README.md) · [Chapter 21](21-agentic-rl.md) →
