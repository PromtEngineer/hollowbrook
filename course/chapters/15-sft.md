# Chapter 15: Supervised fine-tuning (SFT)

**Part III · ~3 hours · Prerequisites: Chapters 2, 10, 13, 14**

> 🎯 Goal: Turn a base model into an instruction follower, explain loss masking, and see when SFT teaches a skill rather than a lookup table.
> 🧪 Lab: `labs/lab15_sft.py` · 🎛️ Interactive: none for this chapter; use the SFT stage of `interactive/14_posttraining_map.html`

## Why this matters

At the end of Chapter 14 the small base model answered `Write in capitals: kite` with `boat.` This chapter makes it answer `KITE`, then `<|end|>`, then nothing. The method is the least glamorous in the pipeline: **supervised fine-tuning (SFT)** is the pretraining loop of Chapter 10 run again on a few thousand conversations, with the prompt masked out of the loss. Every 2026 model goes through it, usually more than once. It is also the stage most often done badly, because it looks like it cannot go wrong, and the lab measures three ways it does. First, SFT can teach the *format* without the *skill*: the same 9,000 labelled sums, written `23 + 45 = 68`, leave TinyLM-nano at 7% on 200 sums it has never seen; written one digit per token, `2 3 + 4 5 = 6 8`, the same model, steps and labels reach 25%, and with the answer digits reversed 81%. What the model *sees* (its tokens) decides whether imitation can turn into a procedure. Second, SFT on a narrow task erases what pretraining built: Storyland perplexity goes from 2.89 to 2,627, unless a slice of pretraining text is replayed into every step, which keeps it at 2.76. Third, an accuracy number means little until you know whether the test items were in the training set. The recipe the lab ends with, digit-spelled data, held-out evaluation and replay, is the one that builds the shared addition checkpoints Chapters 17 to 20 start from.

## The idea in pictures 📐

The base model already continues Storyland text. What it lacks is a mapping from "a conversation in the chat template, ending in `<|assistant|>`" to "an answer, then `<|end|>`". SFT supplies that mapping by example: show the model whole conversations and train it, with the same next-token loss as pretraining, to predict the assistant's tokens given everything before them.

![The SFT loss: next-token prediction shifted by one, then masked to assistant tokens](../figures/15_loss_mask.svg)

The figure follows one shortened example through `collate` and the loss. The top row is the token sequence with its mask from Chapter 14: only `K I T E <|end|>` are marked 1. `collate` produces three aligned rows: the input `x = ids[:-1]`, the target `y = ids[1:]`, and the mask `m = mask[1:]`, so that at every position `t` the model reads `x[t]` and is asked for `y[t]`, the *next* token. Under those rows is the per-token loss `ℓₜ`, the surprise the model expresses at the correct next token, and the mask multiplies each one by 0 or 1. Only five terms survive: the prediction made while reading `<|assistant|>` (target `K`), the three made while reading `K`, `I`, `T`, and the one made while reading `E` (target `<|end|>`). That last term is how the model learns to *stop*; a model trained without it produces a correct answer and keeps going. The prompt tokens still matter, because every one of the five predictions attends back over them; they are context, not targets.

Why mask at all, when pretraining trains on every token? Because the data is not a sample of what the model should produce. In the lab's addition examples about four tokens in five are the system prompt and the question. Training on them would spend most of every gradient step teaching the model to write system prompts and *questions*. Some 2024 recipes gave prompts a small weight ("prompt loss weight"); the default everywhere is zero.

### What the model sees decides what it can learn

![One sum, three spellings, and what each output digit depends on](../figures/15_digit_formats.svg)

The figure shows the sum 23 + 45 written three ways and cut into tokens by the course tokenizer of Chapter 2. In the top row, **plain**, almost every number below 199 is a single token (190 of them are), so `23 + 45 = 68` is seven opaque symbols and `68` has no visible relation to `23` or `45`. To answer it the model must have memorised this exact fact; there are 10,000 such facts for two-digit operands, and one it has not seen gives it nothing to go on. In the middle row, **digits** (the format `tasks.make_examples` uses everywhere in this course), every digit is its own token, separated by a space token. Now the columns are visible: the tens digit of the answer is `2 + 4` plus a carry from `3 + 5`, the same rule for every sum, so a model that learns the rule can answer sums it never saw. The purple arcs show the catch: the first answer digit, `6`, depends on the *carry* from the units column, which has not been written yet, so the model must compute the units column internally before it may emit the tens digit. The bottom row, **reversed**, writes the answer units-first (`8 6` for 68). Each output digit then depends only on digits already in the context plus the carry from the digit just written, which is the order you add on paper. Lee et al. (2023) showed that small Transformers learn reversed addition from far fewer examples, and the lab's run shows the same ordering (with a caveat in the worked example). The course keeps normal order everywhere else, because a readable answer matters in every later chapter.

The general lesson applies at every scale: the tokenizer (Chapter 2) fixes which regularities are visible to the model, and SFT can only imitate regularities it can see. Several frontier tokenizers split numbers into single digits for exactly this reason, and Singh and Strouse (2024) measured arithmetic accuracy in frontier models changing with how numbers were split.

### Where the conversations come from

```mermaid
flowchart LR
    H["human-written<br/>demonstrations<br/>(InstructGPT, LIMA)"] --> F
    S["synthetic<br/>Self-Instruct, Evol-Instruct:<br/>a model writes prompts + answers"] --> F
    D["distilled<br/>a stronger model answers<br/>your prompts (R1-distill)"] --> F
    R["rejection-sampled<br/>your model answers, a verifier<br/>or judge keeps the good ones"] --> F
    F["filter + dedup<br/>(Ch. 16)"] --> T["render through the<br/>chat template"]
    T --> M["mask prompt tokens"]
    M --> P["pack / pad<br/>into batches"]
    P --> L["masked next-token loss<br/>+ replay, small LR, 1–3 epochs"]
    L --> C["instruct checkpoint<br/>evaluated on HELD-OUT items"]
```

Four sources, in rising order of how much they depend on a model that already exists. **Human-written** data is what InstructGPT (2022) used: contractors wrote about 13k prompt-and-answer pairs; LIMA (2023) showed 1,000 careful examples teach the *format* to a strong base model. **Synthetic** data asks a model to invent prompts from a few seed tasks and answer them: Self-Instruct (2022) generated 52k from GPT-3; Evol-Instruct (WizardLM, 2023) made them progressively harder. **Distilled** data is a stronger model's answers to your prompts; DeepSeek's R1-distill models (2025) are SFT of Qwen and Llama bases on 800k R1 outputs, nothing else. **Rejection-sampled** data is the model's own answers, filtered by a verifier or judge, and is the bridge to on-policy methods: R1's third stage rejection-sampled 600k reasoning traces from its own RL checkpoint and fine-tuned on them. TinyLM's lab uses the first kind in spirit: `tasks.make_examples` writes the demonstrations from a template, so every one is correct by construction, and `split="train"` / `split="test"` (a fixed hash of the operands) guarantees that no evaluation sum is ever a training sum.

### Full fine-tuning vs LoRA

Full fine-tuning updates every weight. For a 380k-parameter TinyLM-nano that is free; for a 70B model it means 70B parameters plus AdamW's two running averages per parameter (Chapter 4) in memory, and a full copy of the model per task. **LoRA (low-rank adaptation)** keeps the pretrained weights frozen and adds, next to each chosen linear layer, a small trainable detour.

![LoRA: a frozen weight plus a trainable low-rank detour](../figures/15_lora.svg)

In the figure the input `x` takes two paths. The upper path is the frozen weight `W` (192 × 192 for TinyLM-small's `q_proj`, 36,864 numbers). The lower path is two thin matrices: `A` squeezes `x` from 192 dimensions to `r = 8`, and `B` expands it back to 192. Their product `B A` has the same shape as `W`, so the two paths can be added, scaled by `α/r`. Only `A` and `B` train: 8 × 192 + 192 × 8 = 3,072 numbers, 8.3% of `W`. `B` starts at zero, so on step 0 the layer computes exactly `W x`. After training, `W + (α/r) B A` is computed once and written back into `W` (`merge_lora`), so the served model is an ordinary model with no extra cost. The **rank** `r` bounds how much the adapter can change: the update `B A` has at most 8 independent directions. Hu et al. (2021) found small ranks match full fine-tuning on many tasks; the current evidence (Biderman et al., 2024, "LoRA Learns Less and Forgets Less") is that LoRA under-performs full fine-tuning on tasks that need new capability, and forgets less of the base model's abilities. The lab measures both halves on the digit task.

An analogy: LoRA is an errata sheet clipped to a printed book instead of a reprint: small, swappable, and pasteable into the text for a clean copy. Its limit: an erratum can change any sentence, while a rank-8 update can only move a weight matrix along eight directions.

## The idea in code

The library file is `llm/sft.py` (about 330 lines) on top of `llm/chat.py` from Chapter 14. The imports:

```python
import copy, torch
from llm.sft import SFTConfig, sft_train, build_sft_dataset, sft_loss, describe_mask
from llm.sft import LoRALinear, apply_lora, trainable_params, respond
from llm.pipeline import get_tokenizer, get_base_model, get_tokens
from llm.tasks import make_examples
from llm.evals import eval_tasks, perplexity
tok = get_tokenizer()
base, _ = get_base_model(quick=True)              # TinyLM-nano: 295,584 non-embedding params
train_tokens, val_tokens = get_tokens(tok)        # the Storyland pretraining stream, for replay and perplexity
```

### Step 1: instruction examples become masked sequences

`tasks.make_examples` produces `TaskExample`s: a task name, a user prompt, and a reference answer with a checker. `build_sft_dataset` renders each one with the system prompt and tokenizes it into `(ids, mask)`.

```python
train = make_examples(9000, seed=1, tasks=["add"], split="train")   # labelled sums, never a test-split pair
test = make_examples(100, seed=2, tasks=["add"], split="test")      # held-out sums, for evaluation only
train[0].prompt, train[0].answer          # ('What is 9 7 + 8?', '9 7 + 8 = 1 0 5')
data = build_sft_dataset(tok, train[:100])                          # list of (ids, mask)
ids, mask = data[0]
len(ids), sum(mask)                       # (71, 14)
print(describe_mask(tok, ids, mask))
# <|bos|><|system|>You are TinyLM, a helpful assistant. Answer briefly.<|end|><|user|>What is 9 7 + 8?<|end|><|assistant|>[9][ ][7][ +][ ][8][ =][ ][1][ ][0][ ][5][<|end|>]
```

The trainable part is the restated sum, the answer digits with the space tokens between them, and `<|end|>`. The answer restates the question (`2 3 + 4 5 = 6 8`, not just `6 8`) because `tasks.strict_verify` checks the operands in later chapters and because a restated question is context the model can attend to while it computes. `max_len` truncates conversations longer than the model's context window, `min(cfg.max_len, model.cfg.max_seq_len)` (the RoPE position tables of Chapter 5 only reach that far); at about 70 tokens per example it never fires here.

### Step 2: the loss is masked cross-entropy

```python
pad_id = tok.special_tokens["<|pad|>"]
loss = sft_loss(base, data[:16], pad_id, "cpu")   # collate -> (B=16, T-1) x, y, m; model(x, targets=y, loss_mask=m)
loss.item()                                         # 4.73: the base model finds these assistant tokens very surprising
```

`sft_loss` is four lines: `collate` the batch, call the model with `targets` and `loss_mask`, and return the loss. Inside `TinyLM.forward`, the loss function computes per-token cross-entropy, multiplies by the mask and divides by the mask's sum:

$$\mathcal{L}_{\text{SFT}} = \frac{\sum_t m_t \,\big(-\log p_\theta(y_t \mid x_{\le t})\big)}{\sum_t m_t}$$

Read this as: average the surprise at the correct next token over the assistant positions only. Dividing by `Σ m` rather than by the sequence length keeps the loss on the same scale as pretraining (nats per *trained* token), so "loss 2.3" means the same thing in both loops. Conversations with more trainable tokens contribute more, which is the standard choice and slightly favours long answers; per-example normalisation is the main alternative.

### Step 3: the loop is the pretraining loop with a mask

`sft_train` is the training loop of Chapter 10 with three edits: batches are shuffled *conversations* rather than random windows of a token stream; the loss is `sft_loss`; and every `eval_every` steps it runs `eval_tasks` on the validation examples, so the history carries an accuracy curve next to the loss curve. AdamW, warmup, the LR schedule and gradient clipping are shared through `llm/optim.py`.

```python
cfg = SFTConfig(steps=1200, lr=1e-3, schedule="constant", eval_every=400, eval_max_new_tokens=24)
model = copy.deepcopy(base)
hist = sft_train(model, tok, train, cfg, val_examples=test, verbose=False)
hist.val_acc                              # [0.01, 0.04, 0.29] at steps 400, 800, 1200 (seeded; about a minute)
```

The defaults in `SFTConfig` encode the folklore of the stage, with one deliberate exception. Production SFT of a 7B-to-70B model uses an `lr` of `1e-5` to `2e-5`, roughly a tenth of its pretraining rate, because the model is already in a good basin and a large step leaves it. `SFTConfig.lr` is `1e-3`, the *same* as TinyLM's pretraining rate: TinyLM is thousands of times smaller, and at `3e-4` nano learns nothing usable in 300 steps (the comment in `llm/sft.py` records the sweep). `weight_decay = 0` because decay pulls weights away from the pretrained solution. `eval_max_new_tokens` must cover the longest answer: a spelled sum such as `9 9 + 9 9 = 1 9 8` is 15 tokens, so every arithmetic evaluation in Part III uses 24. The lab uses `schedule="constant"` for its comparisons, so that the accuracy logged at step 400 is what a 400-step run would have reached; the library default is cosine decay.

`SFTConfig.system` is the system prompt rendered into every example (`tasks.SYSTEM_PROMPT` by default); `None` omits the turn. It is 43 of the roughly 70 tokens of an addition example, so dropping it makes a step much cheaper, and it changes what is learned: Exercise 6 shows by how much. The price is that `respond` and `eval_tasks` must then be called with the same `system=None`, or the model is evaluated under a prompt it never trained with (Chapter 21's "train with the prompt you serve with"). The labs keep the default so that every checkpoint in `runs/` answers under one prompt.

### Step 4: replay

Fine-tuning on one narrow task moves every weight toward that task, and the model loses what pretraining built: **catastrophic forgetting**, measured here as Storyland perplexity on held-out text. The standard, cheap fix is **replay**: mix a slice of the old data back in. `sft_train` does it per step: with `replay_weight > 0` it draws a few random windows from the pretraining stream and adds their plain next-token loss, times the weight, to the SFT loss.

```python
cfg = SFTConfig(steps=1200, lr=1e-3, schedule="constant", replay_weight=0.5)
model = copy.deepcopy(base)
sft_train(model, tok, train, cfg, verbose=False, replay_tokens=train_tokens)
perplexity(model, val_tokens, batch_size=8, n_batches=8)   # 2.76 (the base: 2.89; without replay: 2,627)
```

Read the change as one line inside the loop: `loss = sft_loss(...) + 0.5 * model(xr, yr)[1]`, where `(xr, yr)` are 8 random 128-token windows of Storyland. It costs about 1.6× the wall-clock at nano's size and keeps the model a storyteller. Chapter 13 mixed old data into mid-training for the same reason.

### Step 5: LoRA in three functions

```python
lora = copy.deepcopy(base)
apply_lora(lora, rank=8)                            # freezes everything, wraps q,v,o,gate,up,down in every block
q = lora.blocks[0].attn.q_proj                      # a LoRALinear
q.base.weight.shape, q.lora_A.shape, q.lora_B.shape  # (96, 96), (8, 96), (96, 8) for nano
trainable_params(lora), sum(p.numel() for p in base.parameters())   # (37,632, 379,200): 9.9%
```

`LoRALinear.forward` is one line, `self.base(x) + (x @ A.T @ B.T) * scale`, with `scale = α/r` and `α = 2r` by default. Because `B` starts at zero, `lora(x)` equals `base(x)` before the first step; the lab checks this to `1e-5`. `sft_train` with `cfg.lora_rank > 0` calls `apply_lora`, filters the optimizer down to parameters with `requires_grad`, trains, and calls `merge_lora`, which copies `W + scale · B @ A` into each base weight and puts the plain `nn.Linear` back, so the returned model saves and loads like any TinyLM. `apply_lora` is idempotent: calling it yourself before `sft_train` neither double-wraps the layers nor freezes the adapters.

### Step 6: talking to it, and grading on held-out items

```python
respond(model, tok, test[0].prompt, max_new_tokens=24)    # '1 0 + 4 6 = 5 6' (the replay model from step 4)
print(eval_tasks(model, tok, test, max_new_tokens=24).table())   # | add | 100 | 0.35 | [0.26, 0.44] |  (and an **all** row)
```

`respond` encodes the system and user turns with `chat.encode_chat` (role ids from the template, content with `allowed_special=False`, a trailing `<|assistant|>`), decodes greedily and stops at `<|end|>`. `eval_tasks` does that for every example and grades with `tasks.verify`, which reads the number after the last `=` and accepts both `6 8` and `68`. `EvalResult.table()` adds a 95% **bootstrap confidence interval** (resample the items with replacement 1,000 times and read off the spread of the mean; Chapter 23): with 100 items it is about ±0.09, with 200 about ±0.07, so two runs 0.05 apart are not distinguishable.

## Worked example 🧪

```bash
python3 labs/lab15_sft.py            # quick: TinyLM-nano throughout, saves runs/sft_nano.pt, about 6 minutes of compute (355 s)
python3 labs/lab15_sft.py --full     # 200 held-out sums, sampled accuracy and pass@8; the multi-task demo on TinyLM-small -> runs/sft_small.pt, about 9 minutes (515 s)
```

Everything except the `--full` multi-task demo runs on TinyLM-nano (295,584 non-embedding parameters), so `--full` repeats the quick experiments on 200 held-out sums instead of 100 and adds sampled accuracy and pass@8 (both defined in section 4). The numbers below are from the quick run unless marked; every run is seeded, so they repeat on the same machine, and only the wall-clock column moves with CPU load.

Section 1 shows the data and the split:

```
  'What is 9 7 + 8?' -> '9 7 + 8 = 1 0 5'
  <|bos|><|system|>You are TinyLM, a helpful assistant. Answer briefly.<|end|><|user|>What is 9 7 + 8?<|end|><|assistant|>[9][ ][7][ +][ ][8][ =][ ][1][ ][0][ ][5][<|end|>]
  71 tokens, 14 trainable: the restated sum, the answer digits (with the spaces between them) and <|end|>
  9000 labelled train-split sums (5,714 distinct pairs) | 100 held-out test-split sums (94 distinct) | overlap 0
✅ no held-out sum appears in the training labels (tasks.in_test_split)
  plain     '97 + 8 = 105'             ->  7 tokens: 97| +| |8| =| |105
  digits    '9 7 + 8 = 1 0 5'          -> 13 tokens: 9| |7| +| |8| =| |1| |0| |5
  reversed  '9 7 + 8 = 5 0 1'          -> 13 tokens: 9| |7| +| |8| =| |5| |0| |1
```

The 9,000 labels are drawn with replacement from the roughly 9,000 train-split pairs, so they cover 5,714 distinct sums, and none of the 100 test sums. Section 2 is the baseline: the base model answers every sum with `+ 78 = 78`, scores 0.00, and has a Storyland perplexity of 2.89, the number SFT will put at risk. (Storyland's pretraining text contains arithmetic written the plain way, `What is 23 + 45?` / `Answer: 23 + 45 = 68.`, which is why the base model's babble is plus signs and numbers.)

Section 3 is the multi-task demo, 2,000 examples of `upper`, `reverse`, `count` and `add` with replay, cosine LR, 750 steps; this is the checkpoint `runs/sft_nano.pt` that Labs 14, 24 and 29 look for:

```
  upper/reverse validation prompts also in the training set: 15/15 (their words come from one 55-word list)
   val loss 1.2946 | accuracy 0.12 (add=0.00 count=0.50 reverse=0.00 upper=0.00)     <- step 250
   val loss 0.7817 | accuracy 0.38 (add=0.00 count=1.00 reverse=0.25 upper=0.27)     <- step 500
   val loss 0.6055 | accuracy 0.59 (add=0.00 count=1.00 reverse=1.00 upper=0.64)     <- step 750
  [add    ] 'What is 1 0 + 4 6?'               -> '1 0 + 4 6 = 6 0'      ✗ (want '1 0 + 4 6 = 5 6')
  [upper  ] 'Write in capitals: brown'         -> 'BROWN'                ✓ (want 'BROWN')
  [reverse] 'Reverse the word: ring'           -> 'gnir'                 ✓ (want 'gnir')
  750 steps in 53s | add (498 labels): 0.00 on 50 TRAINING sums vs 0.00 on 50 HELD-OUT sums | Storyland perplexity 2.89 -> 2.73
✅ every reply is short and ends with <|end|>: the format is learned
```

Read it in three parts. The *format* arrives first, and completely: every reply is short and terminated, and the `add` reply restates the sum and puts a number after `=`. `count` (one digit determined by a length) is learned by step 500, `reverse` and most of `upper` by step 750; `upper` lags because the capital letters are byte tokens the model has almost never produced (Chapter 14). But all fifteen `upper` and `reverse` validation prompts were also training prompts, because the words come from one 55-word list, so those accuracies measure *recall of seen items*, not a skill. And `add` scores 0.00 even on its own training sums: 498 labels shared with three other tasks over 750 steps is not enough to fit addition at all. The answer `1 0 + 4 6 = 6 0` is format without capability. Storyland perplexity *fell* (2.89 to 2.73) because every step also replayed pretraining text.

Section 4 is the chapter's central experiment: the same 9,000 sums, the same 1,200 steps at constant LR, three spellings, graded on the 100 held-out sums at steps 400, 800 and 1,200:

```
  plain     replay 0.0          held-out acc by step  400:0.05  800:0.10  1200:0.10 | 46s
  digits    replay 0.0          held-out acc by step  400:0.01  800:0.04  1200:0.29 | 54s
  reversed  replay 0.0          held-out acc by step  400:0.01  800:0.48  1200:0.79 | 54s
  plain     'What is 10 + 46?'       -> '10 + 46 = 60'             (want '10 + 46 = 56')
  digits    'What is 1 0 + 4 6?'     -> '1 0 + 4 6 = 5 6'          (want '1 0 + 4 6 = 5 6')
  reversed  'What is 1 0 + 4 6?'     -> '1 0 + 4 6 = 6 5'          (want '1 0 + 4 6 = 6 5')
```

The plain spelling plateaus at 0.10 from step 800 on: whatever it can get right without a rule, it has. The digit spellings sit near zero for 800 steps and then jump, which looks like a procedure being found rather than facts accumulating one at a time; reversed jumps earlier (0.48 at step 800) and ends at 0.79, digits ends at 0.29. On 200 held-out sums the `--full` run agrees, and adds two sampled columns:

```
  plain     replay 0.0          held-out acc by step  400:0.05  800:0.08  1200:0.07 | sampled 0.050 pass@8 0.32 | 43s
  digits    replay 0.0          held-out acc by step  400:0.01  800:0.06  1200:0.25 | sampled 0.181 pass@8 0.69 | 53s
  reversed  replay 0.0          held-out acc by step  400:0.01  800:0.49  1200:0.81 | sampled 0.640 pass@8 0.87 | 49s
```

"Sampled" is the mean accuracy of eight answers drawn at temperature 1 on 100 held-out sums, and **pass@k** is the fraction of sums for which at least one of k samples is right (here k = 8). Pass@8 is the generous view: the digit model's greedy answer is right a quarter of the time, but some sample is right on 69% of sums, so the procedure is partly there and sampling finds it; for plain numbers it is 32%. That gap between pass@8 and greedy accuracy is the headroom Chapter 19's RL turns into greedy accuracy.

How far to trust the ordering? Bootstrap intervals on 100 items are about ±0.09, so 0.10 vs 0.79 is unambiguous, and 0.29 vs 0.10 is confirmed by the `--full` run's 200 items (0.25 vs 0.07). Which digit spelling jumps first is more fragile: a probe run while building the course, identical except for `SFTConfig(system=None)`, got digits 0.85 and reversed 0.47 at step 1,200: the opposite order. The robust conclusion, true in every run, is digits ≫ plain; Exercise 6 asks you to see this for yourself.

Section 5 repeats the digit run with replay:

```
  run              held-out acc  Storyland ppl   time
  no replay                0.29   2.89 -> 2627.28    54s
  replay 0.5               0.35   2.89 -> 2.76       88s
✅ without replay Storyland perplexity explodes (2.89 -> 2627): catastrophic forgetting
```

Without replay, 1,200 steps of addition destroy the model's prose: a perplexity of 2,627 is worse than guessing uniformly among the roughly 870 tokens the tokenizer actually has. With replay it ends at 2.76, below its starting point, for about 1.6× the wall-clock. Held-out accuracy also rose, from 0.29 to 0.35 on 100 items (inside the noise) and from 0.25 to 0.38 on the `--full` run's 200 (pass@8 0.69 to 0.71); the course's separate measurement with 4,000 labels and cosine decay saw the same direction (24.5% to 44%), because replay acts as a regulariser. It is not guaranteed: the no-system-prompt probe saw replay cost accuracy (0.85 to 0.61). The perplexity effect is the one that holds every time, and it is why every SFT checkpoint the labs save is trained with replay.

Section 6 is LoRA on the same task, no replay:

```
  trainable params: 37,632 (LoRA) vs 379,200 (full) = 9.9%
✅ at initialisation B = 0, so the LoRA model computes exactly what the base did
  LoRA    'What is 1 0 + 4 6?'     -> '1 0 + 4 6 = 6 78'
  method                trainable held-out acc  Storyland ppl   time
  full FT                 379,200         0.29        2627.28    54s
  full FT + replay        379,200         0.35           2.76    88s
  LoRA r=8                 37,632         0.00         214.52    49s
  one training step, evals excluded: full FT 37 ms | LoRA 36 ms
```

"LoRA learns less and forgets less", both halves in one row. Rank-8 adapters learn the format (`1 0 + 4 6 = 6 78`, restated sum and all) and not the procedure: 0.00 on held-out sums, where full fine-tuning reached 0.29. Its perplexity of 215 is twelve times better than full fine-tuning's 2,627 and still nearly eighty times worse than replay's 2.76, so a small rank limits forgetting without preventing it. On cost, the micro-benchmark is a tie (37 ms against 36 ms): at nano's size the activation-gradient work LoRA does not skip is most of the step. LoRA's reliable win is memory (no AdamW moments for frozen weights), which matters at 70B, not at 380k.

The `--full` run trains the multi-task demo on TinyLM-small instead, and saves `runs/sft_small.pt`:

```
  upper/reverse validation prompts also in the training set: 27/27 (their words come from one 55-word list)
| add | 11 | 0.00 | [0.00, 0.00] |
| count | 10 | 0.80 | [0.50, 1.00] |
| reverse | 12 | 1.00 | [1.00, 1.00] |
| upper | 15 | 1.00 | [1.00, 1.00] |
| **all** | 48 | 0.73 | [0.60, 0.83] |
  800 steps in 207s | add (498 labels): 0.06 on 50 TRAINING sums vs 0.02 on 50 HELD-OUT sums | Storyland perplexity 1.97 -> 1.94
```

The bigger model recalls every seen word in both copy tasks and still does not add: three of 50 training sums and one of 50 held-out sums, too few to call either way. Addition is learned by the dedicated runs of section 4 and by the shared checkpoints, not by a 500-label slice of a mixed set.

The lab saves `figures/generated/lab15_sft.png`: the three learning curves of section 4, held-out accuracy and Storyland perplexity for full fine-tuning, replay and LoRA, and the multi-task per-task bars.

## What SFT teaches, and what it does not

Three things are settled. SFT teaches the **format**: within a few hundred steps the model emits `<|end|>`, answers on one line, and restates the sum before the equals sign, because those are the cheapest regularities in the data. SFT teaches **style**: tone, length, markdown, the habit of restating the question, which is why R1-distill models "sound like" R1. And SFT teaches a **procedure** when the data makes the procedure visible and supplies enough distinct examples of it; the lab's section 4 is the evidence for the first half, and the course's measurements of the shared checkpoints are the evidence for the second (TinyLM-nano, digit format, replay 0.5, 200 held-out sums, measured while building the shared checkpoints whose recipes `llm/pipeline.py` lists):

| labelled sums | SFT steps | accuracy on those training sums | held-out accuracy |
|---:|---:|---:|---:|
| 300 | 1,500 | 100% | 22% |
| 500 | 2,000 | 100% | 48% |
| 500 | 3,500 | 100% | 36.5% |
| 1,000 | 2,000 | 100% | 94% |

Read the table as the line between memorisation and generalisation (Chapter 1). Every row fits its training sums perfectly; only the held-out column says whether a rule was learned. Three hundred labels are memorised and barely generalise; a thousand are enough for nano to find the column-and-carry procedure. Training *longer* on the same 500 labels makes held-out accuracy *worse* (48% to 36.5%): past a point, more SFT on the same data is more memorisation. And size does not rescue a small label set: TinyLM-small on 300 labels also fits them perfectly and reaches only 8% held-out, because a bigger model memorises more easily. That 500-label nano model is the shared `student` checkpoint (`pipeline.get_add_sft("student")`): SFT has run out of useful labels there, which is exactly where Chapter 19's RL and Chapter 20's distillation have something to add.

The same caution applies to the lab's multi-task demo. `upper` and `reverse` draw their words from one 55-word list, so every validation word was also a training word, and their high accuracy measures recall of seen items. Only a held-out split, like the arithmetic one, can measure generalisation; a benchmark that leaks its test items into training (Chapter 23's contamination) reports memorisation as capability.

Two things SFT does not teach well. It does not add **knowledge**. The Storyland facts the model knows come from pretraining; SFT on questions whose answers the base model cannot produce installs the *habit of answering confidently*, and Gekhman et al. (2024) showed that fine-tuning on unknown facts measurably increases hallucination on known ones. And SFT does not produce **robust reasoning** from imitation alone: "The False Promise of Imitating Proprietary LLMs" (2023) found imitation-tuned models matched the teacher's style while their factual accuracy did not improve, and the 2025 shift to RLVR (Chapter 19) is the response: reward the *outcome* and let the model find chains that reach it.

**Catastrophic forgetting** is the cost side, and the lab puts a number on it: without replay, 1,200 steps of addition take Storyland perplexity from 2.89 to 2,627; with replay weight 0.5 it ends at 2.76, *below* where it started, because replay is extra pretraining. Production recipes mix 5 to 20 percent of earlier-stage data into SFT for the same reason, and Chapter 13 did it for mid-training. LoRA limits forgetting as a side effect of moving the weights less, which the lab also measures, but it is not a substitute for replay.

## 🆕 SFT in 2026

- **SFT is a short warm-start, not the main event.** DeepSeek-R1 used a few thousand cold-start examples before RL; Qwen3's report describes its SFT stages as preparation for RL and as the place where thinking and non-thinking modes are fused. The 2026 pattern is SFT for hundreds to a few thousand steps to establish the format and a sensible starting policy, then RLVR to improve it, then a final SFT or distillation pass to consolidate. https://arxiv.org/abs/2501.12948
- **Instruction data has moved into pretraining.** FineInstructions (January 2026) synthesises instruction-answer pairs at pretraining scale, so that the base model already knows the format when post-training begins; mid-training mixes of 2025 models already did this at smaller scale (Chapter 13). The base-to-instruct gap shrinks, and the SFT stage becomes shorter still. https://arxiv.org/abs/2601.22146
- **On-policy distillation replaces off-policy SFT for the small-model case.** Thinking Machines (October 2025) and 2026 follow-ups (arXiv 2604.13016) report that a short off-policy SFT followed by on-policy distillation beats SFT alone at a fraction of the compute of RL. Chapter 20 implements it, starting from the shared student. https://thinkingmachines.ai/blog/on-policy-distillation/

What is open: how much SFT data is "enough" once instruction data is in pretraining (LIMA's 1,000 examples were for a 65B model; the table above shows a small model needs more distinct examples to generalise), and whether SFT on chain-of-thought helps or hurts the RL that follows (R1-Zero says it is not needed; every shipped model still uses it).

🎛️ **Interactive.** This chapter shares Chapter 14's `interactive/14_posttraining_map.html`. Click the SFT stage and read the "what goes wrong" entry, then step the `17 × 24` trace: the SFT answer is well-formatted and ends `340 + 68 = 418`, a slip imitated confidently, which is "format without capability" in one line.

## Try it yourself ✍️

1. **How many labels?** Re-run section 4's digit format with 300, 1,000 and 3,000 labelled sums (`N_LABELS`), and report accuracy on the *training* sums next to held-out accuracy. Where does the gap between them close? Compare with the table above.
2. **Learning-rate sweep.** Try `lr` in `{1e-4, 3e-4, 1e-3, 3e-3}` for the digit run. Which is best on held-out sums, and what happens at `3e-3`? Compare with the "pretraining LR / 10" rule.
3. **Packing.** Write `pack_sft_dataset(data, T)` that concatenates `(ids, mask)` pairs into windows of length `T` (dropping the `<|bos|>` of all but the first, keeping the masks aligned) and a `packed_batches` generator, then train with it. How many addition examples fit in one 128-token window, and how much faster is a step?
4. **Replay weight.** Sweep `replay_weight` over `{0, 0.1, 0.25, 0.5, 1.0}`. Plot Storyland perplexity and held-out accuracy against it. What is the smallest weight that keeps perplexity within 10% of the base?
5. **Rank.** Train LoRA at ranks 1, 8, 32 and 96 (96 = full rank for nano's `q_proj`) on the digit task, and at learning rates 1e-3 and 1e-2. Does any setting learn held-out sums within 1,200 steps? What happens to perplexity as rank grows?
6. **The system prompt.** Re-run section 4 with `SFTConfig(system=None)` (and `eval_tasks(..., system=None)`). In the course's probe of exactly this (100 held-out sums) digits reached 0.85 and reversed 0.47 at step 1,200, the opposite order to the lab. What does that tell you about drawing conclusions from one seed and one setting, and which conclusion survives both?
7. **Unknown facts.** Add a task whose answers the base model cannot know (for example `"What is the secret number for kite?"` → a random 3-digit number per word, spelled). Fine-tune on half the words and evaluate on the other half. What does the model answer for an unseen word, and how confidently?

## Check yourself ✅

<details><summary>1. Write the SFT loss for one sequence and explain why the sum is divided by <code>Σ mₜ</code> rather than by the sequence length.</summary>

$\mathcal{L} = \sum_t m_t\,(-\log p_\theta(y_t \mid x_{\le t})) / \sum_t m_t$, with $m_t = 1$ only at assistant targets. Dividing by the number of trained tokens makes the loss "nats per trained token", the same unit as pretraining loss, so its scale does not depend on how long the prompts are.
</details>

<details><summary>2. The same 9,000 labelled sums, written <code>23 + 45 = 68</code>, give 7% on held-out sums; written <code>2 3 + 4 5 = 6 8</code>, 25%. Why?</summary>

With the plain spelling almost every number below 199 is one token, so a sum is a relation between three unrelated symbols and the only strategy is to memorise each fact; a held-out pair was never seen. With one digit per token the columns are visible, and the same column-and-carry rule produces every answer, so a model that learns the rule answers sums it never saw. SFT can only imitate regularities the tokenization exposes.
</details>

<details><summary>3. Why does writing the answer digits in reverse order make addition easier to learn?</summary>

In normal order the first answer digit (the tens) depends on the carry from the units column, which the model has not written yet, so it must compute that column internally first. Reversed, the units digit comes first and each later digit depends only on digits already in the context plus the carry from the digit just written: every step is local.
</details>

<details><summary>4. A model fits its 500 training sums perfectly and scores 48% on held-out sums. A colleague proposes 1,500 more SFT steps on the same labels. What do you expect, and what would you do instead?</summary>

Held-out accuracy falls (the course measured 48% to 36.5%): more steps on the same labels is more memorisation. Get more distinct labels (1,000 gave 94%), or switch to a method that does not need labels: RL with a verifier on unlabelled prompts (Chapter 19) or distillation from a stronger teacher (Chapter 20).
</details>

<details><summary>5. What is catastrophic forgetting, how did the lab measure it, and what fixed it?</summary>

The loss of pretrained ability when every weight moves toward a narrow fine-tuning task. The lab measured Storyland perplexity on held-out text: 2.89 before and 2,627 after 1,200 steps of addition SFT. Replay, adding 0.5 × the pretraining loss on a few random Storyland windows to every step, kept it at 2.76, for about 1.6× the wall-clock. LoRA forgot less than full fine-tuning (215) but learned nothing on the task.
</details>

## Key takeaways

- SFT is the pretraining loop on chat-formatted conversations with the prompt masked out of the loss; the mask keeps assistant tokens and their `<|end|>`, and the loss is normalised by the number of trained tokens.
- SFT teaches format and style within a few hundred steps; whether it teaches a *procedure* depends on whether the tokens expose it: plain numbers 7% vs one digit per token 25% vs reversed digits 81% on held-out sums, same labels and steps.
- Judge SFT on held-out items: training-set accuracy and items drawn from a small pool (55 words) measure memorisation; more steps on the same labels can lower held-out accuracy.
- Narrow SFT erases pretraining (perplexity 2.89 → 2,627); replaying pretraining text in every step prevents it (2.76) at about 1.6× the wall-clock.
- LoRA trains a rank-r detour around frozen weights, is a no-op at initialisation and merges back into a plain model; it forgets less and, on a task that needs a new procedure, learns less (here: nothing).
- Small LR for large models (≈ pretraining/10), no weight decay, 1–3 epochs, packing for throughput; TinyLM's numbers do not transfer.

## Going deeper

- Ouyang, L. et al. InstructGPT (2022), section 3.2. The original SFT stage: 13k demonstrations, 16 epochs, LR chosen by validation. https://arxiv.org/abs/2203.02155
- Zhou, C. et al. "LIMA: Less Is More for Alignment" (2023). 1,000 examples teach the format to a 65B base. https://arxiv.org/abs/2305.11206
- Lee, N. et al. "Teaching Arithmetic to Small Transformers" (2023). Reversed-digit output, data formatting and sample efficiency; the source of this chapter's section 4. https://arxiv.org/abs/2307.03381
- Singh, A. K. and Strouse, D. J. "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs" (2024). https://arxiv.org/abs/2402.14903
- Gudibande, A. et al. "The False Promise of Imitating Proprietary LLMs" (2023). Imitation copies style, not capability. https://arxiv.org/abs/2305.15717
- Hu, E. et al. "LoRA" (2021) and Biderman, D. et al. "LoRA Learns Less and Forgets Less" (2024). https://arxiv.org/abs/2106.09685 · https://arxiv.org/abs/2405.09673
- Gekhman, Z. et al. "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?" (2024). https://arxiv.org/abs/2405.05904
- 🆕 FineInstructions (January 2026). Instruction data at pretraining scale. https://arxiv.org/abs/2601.22146
- 🆕 Karpathy, A. *nanochat* (October 2025). Its `chat_sft` stage is this chapter at 560M parameters; compare its LR and epoch choices with `SFTConfig`. https://github.com/karpathy/nanochat

---

← [Chapter 14](14-posttraining-pipeline.md) · [Course home](../README.md) · [Chapter 16](16-data-labeling.md) →
