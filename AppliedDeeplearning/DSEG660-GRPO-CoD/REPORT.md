# GRPO Lab: Reward Design with Chain of Diagnosis (CoD)

Ali Shahroor | DSEG660 Applied Deep Learning | Hamad Bin Khalifa University | Qwen3-1.7B, Unsloth, 4-bit LoRA, one GPU

Sections 1 to 8 are the report the lab asks for. Appendix A (numerical robustness) and Appendix B (extra experiments) are additional and change none of the numbers in sections 1 to 8.

## Summary

- **Verifier.** One unambiguous choice A, B or C earns 1 if it equals the reference letter; anything else earns 0. All 52 test replies in the four required categories behave as specified (56 pytest checks pass).
- **Calibration (128 cases, 1,024 answers per setting, 3-token cap).** Two groups of 4 per case gave 40 mixed groups out of 256 (15.6%) and 63.5 mixed groups per sampling minute; one group of 8 gave 36 of 128 (28.1%) and 60.6 per minute. I chose **groups of 4**.
- **Training.** 200 GRPO steps took 764 s (12.7 min) including rollouts, with a peak of 4.60 GB of GPU memory.
- **Held-out (240 cases).** Base: 167 scorable, 99 correct (41.2%). Adapter: 240 scorable, 132 correct (55.0%). 35 cases went from incorrect to correct and 2 from correct to incorrect.
- **What GRPO learned.** 30 of the 35 improvements are cases where the base reply was unscorable (typically the cut-off prose "The most likely") and the adapter simply answered with a letter. On the 167 cases the base model already answered, correct answers moved only from 99 to 102. The adapter mostly learned the answer format, not better diagnosis. Appendix B tests this directly.

- **Extra work (Appendix B, not required by the lab).** With the answer format removed (forced choice among A/B/C, all three option rotations), the base model and the adapter pick the same diagnoses equally well (412 vs 412 of 720). Three seeds per group size give 130-133 correct for groups of 4 and 127-130 for groups of 8. Across five model sizes (0.6B to 14B) the gain tracks how far the base model's lab score sits below what it can do once the format is removed: Qwen3-0.6B 84 to 122 correct, 1.7B 99 to 132, 4B 147 to 148, 8B 157 to 156, 14B 173 to 173.

## 1. Setup and reproducibility

**Table 1. Settings and measurements of the training run.**

| Setting | Value |
|---|---|
| Model | Qwen/Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Unsloth is loaded with `use_exact_model_name=True`, otherwise it silently swaps in its own mirror and ignores the revision. |
| Precision | 4-bit NF4 base (bitsandbytes); LoRA adapter in float32; compute in bf16 |
| Prompt | Clinical findings, the three options labelled A, B, C in file order, and "Reply with only the letter A, B, or C." The reference letter is never shown. Qwen3 chat template in non-thinking mode (`enable_thinking=False`), identical for calibration, training and evaluation. Left padding for batched generation. |
| Hardware | 1 x NVIDIA A16 (15.7 GB, T4-class memory). On a GPU without bf16 the code uses float16; I checked that path (`COD_DTYPE=float16`) with a 6-step training run and a held-out evaluation: it runs, peaks at 4.5 GB, and the base model scores the same 167 scorable / 99 correct as in bf16. |
| Software | python 3.12.4, torch 2.11.0+cu128, transformers 5.17.0, trl 1.15.0, peft 0.22.0, bitsandbytes 0.50.2, unsloth 2026.11.9 |
| Seed | 660 (data order, LoRA initialisation, trainer, sampling). Calibration replicates use seeds 660-664. |
| LoRA | r=16, alpha=32, dropout 0.0, all attention and MLP projections |
| GRPO | TRL GRPOTrainer under Unsloth. `loss_type=grpo`, advantages = group-standardised rewards (`scale_rewards=group`), beta = 0.0 (no KL term, no reference model), one update per rollout batch. |
| Rollouts | Group size 4; 8 cases x 4 = 32 completions per step; at most 3 new tokens; temperature 1.0, top-p 1.0, top-k off. I checked that transformers does not replace these with Qwen's own defaults (0.6 / 0.95 / 20). |
| Optimiser | AdamW 8-bit, learning rate 5e-06 (the value in the Unsloth GRPO notebooks), cosine schedule, 10% warm-up, weight decay 0.1, gradient clip 0.1 |
| Steps | 200 |
| Training cases | Each epoch is a random permutation (seed 660) of all 480 training-pool cases; step s uses the next 8 cases. 200 steps = 1600 case visits = every case 3 to 4 times, including all 128 calibration cases (they belong to the pool). No case appears twice in one step. The exact order is in `results/train_case_order.json`, and the logged cases per step match it at every step. |
| Training wall time | 763.8 s for `trainer.train()`, rollout generation included (787.8 s for the whole script with model load and save) |
| Peak GPU memory | 4.60 GB allocated (4.74 GB reserved), peak over the whole process including model loading |

**Process notes.** A 6-step and a 3-step smoke run (scratch output, not used for any result) checked the pipeline, and the evaluation script was debugged on the 6-step adapter. No setting was changed in response to any held-out number: the group size came from the calibration rule below, and the learning rate, steps and case selection were fixed before the final run. After the held-out evaluation I ran only diagnostics (Appendix A); they changed no setting and no reported result.

## 2. Reward verifier

A reply is **scorable** only if it contains exactly one distinct choice among A, B, C. A choice is a standalone uppercase letter (not inside a word, a number or a hyphenated term such as "B-cell"). The English article "A" at the start of a sentence ("A patient with") is not a choice. A reply that is only one letter in any case ("b") is accepted, and the same letter repeated is still one choice. Two different letters ("A or B", "B, C") are **ambiguous**, and replies without a choice are **malformed**. Both earn reward 0 and count as incorrect in evaluation. The reward is 1.0 when the choice equals the reference letter and 0.0 otherwise.

**Table 2. Verifier tests (`tests/test_verifier.py`, 56 checks; full table in `results/verifier_tests.md`).**

| Category | Replies tested | Behaved as expected | Replies with reward 1 |
|---|---|---|---|
| correct | 19 | 19 | 19 |
| incorrect | 7 | 7 | 0 |
| malformed | 14 | 14 | 0 |
| ambiguous | 12 | 12 | 0 |

**Table 3. Examples. "A or B" earns 0 even though the reference B is one of the two. The replies `</think>\n\nB` and `B. C` were produced by the model during these runs.**

| Category | Reference | Reply | Parsed | Status | Reward |
|---|---|---|---|---|---|
| correct | B | `'B'` | B | ok | 1 |
| correct | B | `'Answer: B'` | B | ok | 1 |
| correct | B | `'</think>\n\nB'` | B | ok | 1 |
| incorrect | B | `'C'` | C | ok | 0 |
| malformed | B | `'The most likely'` | None | malformed | 0 |
| malformed | A | `'A diagnosis of'` | None | malformed | 0 |
| malformed | B | `'D'` | None | malformed | 0 |
| ambiguous | B | `'A or B'` | None | ambiguous | 0 |
| ambiguous | B | `'B. C'` | None | ambiguous | 0 |

The tests really do detect mistakes: when I broke the parser on purpose (returning the first letter of an ambiguous reply, or removing the article rule), 11 and 3 of the then 53 tests failed. One documented edge case: a reply that starts with "A is correct" is read as the article and scored malformed.

## 3. Rollout calibration

Same 128 calibration cases, same pretrained 4-bit model, prompt, temperature (1.0), top-p (1.0), top-k off and 3-token cap in both settings. Each setting draws 1,024 answers. Sampling time (tokenise, generate, decode) is measured after two warm-up rounds with `torch.cuda.synchronize()` before and after. A group is mixed when at least one answer earns 1 and at least one earns 0; an invalid reply earns 0.

**Table 4. Calibration, headline run (seed 660).**

| Setting | Answers | Scorable answers | Groups | Mixed groups | Sampling seconds | Mixed groups per minute |
|---|---|---|---|---|---|---|
| 2 independent groups of 4 per case | 1024 | 656 (64.1%) | 256 | 40 (15.6%) | 37.8 | 63.5 |
| 1 group of 8 per case | 1024 | 667 (65.1%) | 128 | 36 (28.1%) | 35.7 | 60.6 |

**Table 5. Mean +/- standard deviation over five replicates (seeds 660-664, order of the two settings alternated). Replicate 0 is Table 4.**

| Setting | Scorable | Mixed groups | Mixed % | Seconds | Mixed per minute |
|---|---|---|---|---|---|
| 2 groups of 4 | 65.4 +/- 1.0% | 42.8 +/- 3.3 | 16.7 +/- 1.3% | 37.8 +/- 0.0 | 67.9 +/- 5.2 |
| 1 group of 8 | 64.7 +/- 0.9% | 29.8 +/- 4.4 | 23.3 +/- 3.5% | 35.6 +/- 0.1 | 50.2 +/- 7.4 |

![Figure 1. Calibration. Bars: headline run. Dots: the five replicates. Dark bar: the chosen setting.](report/figures/calibration.png)

*Figure 1. Calibration. Bars: headline run. Dots: the five replicates. Dark bar: the chosen setting.*

**Decision rule (written into `02_calibrate.py` before the run):** choose the group size with more mixed groups per sampling minute in the headline run; if the replicate mean disagrees, the replicate mean decides. Both pointed to **4 samples per group** (63.5 vs 60.6 per minute in the headline run; 67.9 vs 50.2 on average over the replicates).

**Justification.** The two settings cost almost the same (37.8 s vs 35.7 s) and produce the same share of scorable answers (64.1% vs 65.1%). Only mixed groups carry gradient, and for the same number of completions groups of 4 give twice as many groups, hence more chances of a mixed one: 40 mixed groups against 36. A single group of 8 is mixed more often per group (28.1% vs 15.6%) and touches more distinct cases (36 vs 31 of 128), but with the same completion budget per step it yields fewer usable groups. The difference is modest in the headline run and clearer over the replicates, so the evidence for 4 is moderate, not overwhelming.

**What the unscorable answers are.** About 36% of the pretrained model's sampled answers earn 0 because they are not scorable. Most are the prose prefix "The most likely" (308 of the 368 unscorable answers in the first setting), cut off by the 3-token cap before any letter appears. In 58 of the 256 groups all four answers were unscorable, and 136 groups tied at zero in total. So part of what GRPO can learn from this reward is simply to put the letter first.

## 4. GRPO training

**Table 6. Training log, averaged over windows of steps (from `results/grpo_train_steps.jsonl`).**

| Steps | Mean reward | Scorable answers | Mixed groups per step | Share of groups mixed |
|---|---|---|---|---|
| 1-20 | 0.447 | 83.1% | 2.10 of 8 | 26% |
| 21-60 | 0.587 | 98.4% | 0.82 of 8 | 10% |
| 61-100 | 0.614 | 99.3% | 0.80 of 8 | 10% |
| 101-150 | 0.609 | 99.1% | 0.96 of 8 | 12% |
| 151-200 | 0.623 | 99.4% | 0.66 of 8 | 8% |

![Figure 2. Training curves (grey: each step; colour: average of the last 10 steps).](report/figures/training.png)

*Figure 2. Training curves (grey: each step; colour: average of the last 10 steps).*

Within about 40 steps the model stopped writing prose first: scorable answers rose from 83% to over 98% and the mean reward from 0.45 to about 0.61. The share of mixed groups fell from 26% in the first 20 steps to 10% in steps 101-200, so late in training about 90% of groups had identical rewards and produced no gradient (section 6). TRL's own `frac_reward_zero_std` agrees with my mixed-group count at all 200 steps.

## 5. Held-out evaluation (240 cases)

Base model and adapter use identical prompts, greedy decoding, the same 3-token cap, left padding (batch of 16) and the same verifier; an unscorable reply counts as incorrect. In the same process the base result is produced with the adapter disabled, so both use the same 4-bit weights.

**Table 7. Held-out result (primary protocol).**

|  | Scorable (of 240) | Correct (of 240) | Accuracy (95% Wilson) | Malformed |
|---|---|---|---|---|
| Base model | 167 | 99 | 41.2% (35%-48%) | 73 |
| GRPO adapter | 240 | 132 | 55.0% (49%-61%) | 0 |

**Table 8. Per-case changes (they add up to 240). Exact McNemar test p = 1.0e-08; accuracy difference +13.8 points, paired bootstrap 95% interval +9.2 to +18.3.**

| Incorrect to correct | Correct to incorrect | Correct in both | Incorrect in both |
|---|---|---|---|
| 35 | 2 | 97 | 106 |

![Figure 3. Held-out comparison.](report/figures/heldout.png)

*Figure 3. Held-out comparison.*

**Where the gain comes from.** Of the 35 improved cases, 30 were cases whose base reply was unscorable; only 5 were cases where the base had picked a wrong letter. On the 73 cases the base could not answer, the adapter is right on 30 (41.1%; chance is 33%). On the 167 cases the base did answer, it was right 99 times (59.3%) and the adapter 102 times (61.1%). The mean probability of the correct letter among A/B/C barely moved (0.533 to 0.540), while the probability mass on a letter as first token rose from 0.70 to 0.99. Accuracy among scorable answers was 59.3% before and 55.0% after.

**Position bias.** The adapter answers C for 112 of 240 cases (47%) although C is correct for only 82 (34%). Correct answers by true letter: A 42/82, B 33/76, C 57/82.

**Held-out case examples** (the adapter never trained on these cases):

- *en_11850_3* (Bundle Branch Reentrant Ventricular Tachycardia, reference A). Findings: Chest pain; Dyspnea; Frequent ventricular premature contractions; Ectopic tachycardia. The base greedy reply is "The most likely" and only 13% of its first-token probability is on a letter. Eight sampled base answers earn rewards [0, 0, 0, 0, 0, 0, 0, 1]; eight adapter answers earn [1, 1, 1, 1, 1, 1, 1, 1]. Improved.
- *en_14979_1* (Urinary and Reproductive System Mycosis, reference B). Base greedy "The most likely"; eight base samples earn [0, 0, 0, 0, 0, 0, 0, 0], so this case gave no signal. The adapter answers "B. Ur" and its eight samples earn [1, 1, 1, 1, 1, 1, 1, 1]. Improved.
- *en_13528_2* (reference A). The base answered "A" (3 of 8 samples correct); the adapter answers "C" (0 of 8 correct). Regressed.

## 6. Interpretation

**Tied rewards give no learning signal.** GRPO has no value network. For each prompt it samples a group of answers and scores each by how far its reward is from the group: advantage = (reward - group mean) / (group standard deviation + small constant). If all answers in a group earn the same reward (all 1 or all 0), every reward equals the mean, the numerator is zero for every answer, and so is every advantage. The policy-gradient term of that group is then exactly zero. With beta = 0.0 there is no KL term either, so such a group changes nothing, although it still costs rollout time. With a binary reward and groups of 4 the probability that a group is mixed is 1 - p^4 - (1 - p)^4, where p is the chance that one sample is correct. This is 88% at p = 0.5 but only 34% at p = 0.1 or 0.9, so a model that is confidently right or confidently wrong on a case gives no signal there.

**How the metrics relate to the result.** At the start, reward varied for a format reason: the same prompt sometimes gave a letter and sometimes "The most likely". For the pretrained model 20% of groups were mixed, 48% were all-zero and 32% all-correct (480 training cases, 4 samples each). That format variation was the learnable signal, and the model used it within about 40 steps. In the training log only 10% of groups were mixed in steps 101-200. When I re-sampled the saved adapter (standard PEFT path, Table A2), 50% of groups were all-correct, 34% all-zero and 16% mixed, so the remaining signal about which diagnosis is right was thin. This matches the held-out result: the improved cases are almost entirely format cases (30 of 35), and the model's preference among the three diagnoses barely changed. *en_11850_3* shows both sides: before training, its group of eight held a single success among zeros (a weak signal), and after training all eight answers are correct, a tied group with zero advantage. *en_14979_1* is the other case: all eight base answers earned 0, so this case itself could never have taught the model anything, yet the adapter answers it correctly. The format was learned from other cases' mixed groups and then transferred. The regression *en_13528_2* is a confident wrong answer (C), in line with the position bias above.

**Limitation and follow-up.** With a 3-token cap and a binary reward, the only strong signal is format, so this experiment cannot show whether GRPO improved diagnostic knowledge, and it is also confounded by the evaluation rule that counts unscorable replies as wrong. The base model's real accuracy is hidden behind its format failures. **Follow-up that tests it:** (1) score the base model with a format-free protocol, for example a longer cap or a forced prefix such as "The most likely diagnosis is option", and compare it with the adapter on the same 240 cases. If the base then matches the adapter, the GRPO gain was format only. (2) Evaluate each case with its three options in all rotations to separate diagnostic ability from the position bias towards C. (3) Repeat training with three seeds, since one run and 240 cases give a 95% interval of about plus or minus six points. A reward that also pays for the correct letter being more probable than the others, not only for sampling it, could give signal on groups that are tied under a 0/1 reward. Appendix B carries out versions of the first three follow-ups (a forced choice among the letters in place of a longer cap, rotations of the options, and three seeds per group size).

## 7. Reproduction and files

```text
pip install -r requirements.txt        # Python 3.12, PyTorch 2.11 + CUDA 12.8, one 16 GB GPU
CUDA_VISIBLE_DEVICES=0 bash run_all.sh   # about 30 minutes on an NVIDIA A16
# or step by step: pytest tests; 02_calibrate.py; 03_train_grpo.py; 04_evaluate.py (in scripts/)
```

**Clean-room re-run.** I unpacked the ZIP into a new folder, deleted the adapter and the key result files, and ran `run_all.sh` from scratch. It chose the same group size (4), produced identical calibration counts, identical mean reward and mixed-group counts at all 200 training steps, an adapter with the **same SHA-256 weights**, and identical held-out replies (240 of 240 for the adapter, 240 of 240 for the base model): base 167 scorable / 99 correct, adapter 240 / 132, 35 improved and 2 regressed, peak memory 4.60 GB. Only the wall time differed (691 s instead of 764 s). This holds on the same GPU model and package versions; Appendix A shows that other batch sizes or code paths move the counts slightly. `run_all.sh` overwrites `results/` and `adapter/`, so run it in a copy of the folder (`results/clean_room_rerun.json`).

**Full run on a Tesla T4 (the GPU the lab names).** I also ran the whole pipeline once on a Tesla T4 (Panther cluster, float16 because a T4 has no bf16; `panther/run_t4_full.sbatch`, recorded by `scripts/18_record_t4_run.py`). It chose the same group size (4) and gave the same headline: base 168 scorable / 99 correct, adapter 240 / 132 (accuracy 41.2% to 55.0%), 39 improved and 6 regressed (McNemar exact p = 5.4e-07; paired bootstrap 95% interval for the gain +8.7 to +19.2 points), peak memory 4.59 GB, training 431 s. The run is not bit-identical to the A16 run (the adapter weights differ, and the adapter picks the same letter as the A16 adapter on 215 of 240 cases), which is the numerical effect described in Appendix A: a different precision and GPU change individual cases slightly (A16: 35 improved / 2 regressed) but not the conclusion. The numbers in sections 1 to 8 are from the A16 run; the T4 files are in `results/t4_run/`.

**Table 9. Where everything is.**

| Item | Location |
|---|---|
| Runnable notebook | `notebooks/DSEG660_GRPO_CoD.ipynb` (displays saved results; flags re-run each GPU step) |
| Code | `scripts/` (cod_common.py: prompt, verifier, loading; 02 calibration; 03 training; 04 evaluation; 05-06 figures and report; 07-11 diagnostics; 16-17 reproduction checks), `run_all.sh`, `requirements.txt` |
| Verifier tests and evidence | `tests/`, `results/verifier_tests.md`, `results/verifier_tests.json`, `results/verifier_pytest_output.txt` |
| Saved adapter and configuration | `adapter/adapter_model.safetensors`, `adapter/adapter_config.json`, `results/train_meta.json` |
| Calibration data | `results/calibration.json`, `results/calibration_samples_*.jsonl` (all 2 x 1,024 sampled answers with rewards) |
| Training evidence | `results/grpo_train_steps.jsonl`, `results/train_case_order.json`, `results/train_meta.json`, `logs/train_grpo.log` |
| Held-out evidence | `results/heldout_base.jsonl`, `results/heldout_adapter.jsonl` (every reply and its reward), `results/heldout_summary.json`, `results/heldout_flipped_cases.json` |
| Extra experiments | `scripts/12_format_free_analysis.py`, `13_prefix_probe.py`, `14_extra_runs.sh`, `15_aggregate_extras.py`; evidence in `results/extra/` (one folder per run: training log, case order, analysis). `panther/run_grpo_large.sbatch` ran the Qwen3-8B and 14B jobs on an H200. `scripts/19_ablation_runs.sh` runs the four ablations of B5; `scripts/20_translate_zh.py` and `21_eval_zh.py` do the Chinese transfer test of B4. The extra adapters (70 MB each) are not in the ZIP. |
| Reproduction evidence | `results/clean_room_rerun.json` (full re-run compared with the shipped results), `results/fp16_check.json` (float16 path), `results/t4_full_run.json` and `results/t4_run/` (full run on a Tesla T4) |
| Environment | `report/pip_freeze.txt`, `results/data_sha256.txt` |

## 8. Rubric checklist

**Table 10. Rubric checklist.**

| Requirement | Where it is met |
|---|---|
| Verifier parses one unambiguous choice, binary reward; tests for correct, incorrect, malformed, ambiguous | Section 2, Tables 2-3, `tests/`, `results/verifier_tests.md` |
| Four vs eight samples, same 128 cases, 1,024 answers per setting, 3-token cap | Section 3, Table 4 (`results/calibration.json`) |
| Scorable rate, mixed groups (count and %), mixed groups per minute; justified choice | Tables 4-5, decision rule and justification in section 3 |
| One 200-step Unsloth GRPO run on a single GPU | Section 4 and Table 1 |
| Code, adapter, seed, model revision, training settings | Table 1, `adapter/`, `scripts/`, `run_all.sh` |
| Single-GPU run on the GPU the lab names (T4) | Section 7: the whole pipeline also ran on a Tesla T4 in float16 with the same headline (`results/t4_full_run.json`) |
| Training wall time and peak allocated VRAM | Table 1: 764 s and 4.60 GB |
| Same 240 held-out cases, identical prompts, decoding and scoring; scorable and correct counts; improved and regressed | Section 5, Tables 7-8 |
| Tied rewards give zero relative signal; use of metrics and a case example; limitation and follow-up | Section 6 |

## Appendix A. Numerical robustness of the held-out result

The held-out numbers move slightly with the batch size and the LoRA code path, because the 4-bit bf16 model is numerically sensitive and greedy decoding flips near-tied first tokens. The conclusion does not change: the adapter always gets 131-132 correct and 240 of 240 scorable, the base model 93-102 correct. The headline protocol (row 1) was fixed before looking at any result.

**Table A1. Held-out result under six protocols (the same adapter weights).**

| Protocol | Base: scorable / correct | Adapter: scorable / correct | Improved / regressed |
|---|---|---|---|
| 1. Headline: Unsloth-loaded 4-bit base + PEFT adapter, batch 16 | 167 / 99 | 240 / 132 | 35 / 2 |
| 2. Same, batch size 1 (no padding) | 167 / 102 | 240 / 131 | 32 / 3 |
| 3. Same as 1 without Unsloth inference mode | 167 / 99 | 240 / 132 | 35 / 2 |
| 4. Plain transformers + bitsandbytes + PEFT, no Unsloth | 166 / 99 | 240 / 132 | 35 / 2 |
| 5. Weights loaded into the Unsloth LoRA model used in training, inference mode | 167 / 99 | 240 / 131 | 41 / 9 |
| 6. Same as 5 without inference mode | 159 / 93 | 240 / 131 | 46 / 8 |

**Training-time rollouts differ from re-sampling the saved adapter.** The same weights give different sampling behaviour in the Unsloth LoRA path used during training and in the standard PEFT path. This is the usual train-versus-inference numerical mismatch of RL fine-tuning, not a saving error: all 392 LoRA tensors load with none missing, and loading the saved weights into the Unsloth model reproduces the training log.

**Table A2. The same adapter weights sampled through different code paths.**

| Rollouts at temperature 1.0 from ... | Scorable | Mixed groups | Mean reward |
|---|---|---|---|
| Pretrained model (480 training cases, 4 samples each) | 66.7% | 20.2% | 0.413 |
| Training log, steps 161-200 | 99.3% | 7.2% | 0.631 |
| Saved weights in the Unsloth LoRA model (480 cases) | 99.0% | 8.3% | 0.628 |
| Saved adapter, standard PEFT path (480 cases) | 95.5% | 15.8% | 0.572 |
| TRL pipeline from the saved adapter, learning rate 0, steps 161-200 cases | 95.5% | 16.6% | 0.576 |

The calibration was done on the pretrained model, where both paths coincide (the LoRA is empty), so the group-size decision is not affected. The numbers in sections 4 and 6 about reward variation during training describe the policy GRPO actually optimised, i.e. the Unsloth path.

## Appendix B. Extra experiments (not required by the lab)

These runs test the weaknesses named in section 6: the gain looks like format learning, there is one seed and one group size, and one model size. They use the same data, prompt, verifier, 3-token cap and learning rate, with every model pinned to a revision, and they change none of the numbers above. All evidence is in `results/extra/`.

**B1. Is the gain format or diagnosis?** I asked each model to choose among the letters directly. The probability of the letters A, B, C at the answer position is read from the model, so it does not matter whether the model would have written prose first. I did this for the normal prompt and for the prompt followed by the word "Option" (chosen because it puts 96% of the base model's probability on a letter, against about 0% for "The most likely diagnosis is option"; the choice used 30 training cases and one criterion fixed beforehand, `results/extra/prefix_probe.json`). To measure position bias, every case is also scored with its three options rotated, so the correct diagnosis sits at A, B and C once each. The first row reproduces the lab protocol exactly, which checks the analysis.

**Table B1. Format-free comparison. Chance is 80 of 240 and 240 of 720.**

| Measure (Qwen3-1.7B, main adapter) | Base | Adapter |
|---|---|---|
| Lab protocol: greedy, 3 tokens, correct of 240 | 99 | 132 |
| Forced choice, normal prompt, original order (of 240) | 129 | 134 |
| Forced choice, normal prompt, all 3 rotations (of 720) | 409 | 410 |
| Forced choice after "Option", original order (of 240) | 143 | 144 |
| Forced choice after "Option", all 3 rotations (of 720) | 412 | 412 |
| Probability on a letter at the answer position (normal prompt) | 0.70 | 0.99 |
| Same diagnosis picked in all 3 rotations (normal prompt) | 57% | 61% |
| Share of picks at position A / B / C (normal prompt, all rotations) | 38% / 24% / 38% | 29% / 29% / 41% |

- **Without the format, the adapter knows no more than the base model.** Over all rotations the two get 409 and 410 of 720 right on the normal prompt and 412 and 412 after the prefix. The gain from 99 to 132 correct under the lab protocol is therefore the answer format.
- **The base model was hiding its accuracy.** After the prefix the base model gets 143 of 240 right (59.6%), more than the adapter's 132 (55.0%) under the lab protocol.
- **Answers depend on where the option sits.** Only 57% (base) and 61% (adapter) of cases get the same diagnosis in all three rotations, so about four in ten picks change when the options are reordered.

**Table B2. Three seeds for each group size. Group 8 uses 4 cases per step, so both arms generate 32 completions per step.**

| Qwen3-1.7B run | Scorable / correct | Improved / regressed | Forced choice, after prefix (of 720) | Mixed groups, steps 1-20 to 101-200 | Training seconds |
|---|---|---|---|---|---|
| Base model (no training) | 167 / 99 | - | 412 | - | - |
| group 4, seed 660 (main run) | 240 / 132 | 35 / 2 | 412 | 26% to 10% | 764 |
| group 4, seed 661 | 238 / 130 | 32 / 1 | 415 | 17% to 10% | 642 |
| group 4, seed 662 | 235 / 133 | 35 / 1 | 412 | 19% to 11% | 718 |
| group 8, seed 660 | 235 / 130 | 32 / 1 | 418 | 30% to 18% | 637 |
| group 8, seed 661 | 240 / 127 | 29 / 1 | 412 | 25% to 11% | 487 |
| group 8, seed 662 | 238 / 130 | 35 / 4 | 413 | 26% to 10% | 506 |

**B2. Seeds and group size.** The main result is not a lucky seed: groups of 4 give 132, 130, 133 correct (mean 131.7, sd 1.5). I also trained groups of 8 (4 cases per step, so the completions per step stay at 32): it gives 130, 127, 130 (mean 129.0, sd 1.7). Groups of 4 end 2.7 cases higher on average, which agrees with the calibration choice, but with three seeds per arm this is not conclusive (exact permutation test over the six runs, two-sided p = 0.30). It is also confounded: groups of 8 see half as many case visits (800 against 1,600) and train faster (487-637 s against 642-764 s). Across the six runs, the forced choice (either phrasing) moved by at most 6 of 720 (0.8 points), so none of them gained diagnostic knowledge.

**Table B3. The same recipe on five model sizes (seed 660, group 4). The 8B and 14B runs used one H200 on Panther.**

| Model | Base: scorable / correct | Adapter: scorable / correct | Improved / regressed | Forced choice, normal prompt (of 720) | Forced choice, after prefix (of 720) | Mixed groups, steps 1-20 to 101-200 | Seconds / peak GB |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 237 / 84 | 238 / 122 | 64 / 26 | 247 to 355 | 352 to 348 | 29% to 31% | 423 / 3.7 |
| Qwen3-1.7B (main) | 167 / 99 | 240 / 132 | 35 / 2 | 409 to 410 | 412 to 412 | 26% to 10% | 764 / 4.6 |
| Qwen3-4B | 237 / 147 | 238 / 148 | 3 / 2 | 458 to 460 | 456 to 457 | 8% to 6% | 1163 / 7.0 |
| Qwen3-8B (Panther H200) | 240 / 157 | 240 / 156 | 0 / 1 | 470 to 471 | 467 to 468 | 16% to 12% | 435 / 10.6 |
| Qwen3-14B (Panther H200) | 240 / 173 | 240 / 173 | 1 / 1 | 496 to 497 | 492 to 494 | 5% to 5% | 335 / 15.2 |

![Figure 4. Left: three seeds per group size (dots) against the base model. Right: the lab-protocol result for the model sizes; the black line is what the base model gets once the format is removed (forced choice after the prefix, scaled to 240).](report/figures/extra.png)

*Figure 4. Left: three seeds per group size (dots) against the base model. Right: the lab-protocol result for the model sizes; the black line is what the base model gets once the format is removed (forced choice after the prefix, scaled to 240).*

**B3. Model size.** The gain depends on how far the base model's zero-shot behaviour is from what the reward asks. Call headroom the base model's forced-choice score after the prefix (scaled from 720 to 240 cases) minus its lab-protocol score. Headroom and gain for 0.6B, 1.7B, 4B, 8B and 14B are +33 and +38, +38 and +33, +5 and +1, -1 and -1, -9 and +0. The 4B, 8B and 14B models already answer in the right format (237, 240 and 240 of 240 scorable) and their lab score is about what they reach with the format removed, so GRPO changed almost nothing (3 / 2, 0 / 1 and 1 / 1 improved / regressed). The 0.6B model was scorable (237 of 240) but answered at chance on the normal prompt (247 of 720), although after the prefix it was right 352 times. GRPO lifted its normal-prompt choice to 355 of 720 and its lab score from 84 to 122, with heavy churn (64 improved, 26 regressed). That is the same level as the base model's own prefixed accuracy, so here GRPO aligned the answer position with knowledge the model already had. In every size the prefixed forced choice is unchanged (352 to 348, 412 to 412, 456 to 457, 467 to 468, 492 to 494 of 720). The share of mixed groups at the start (29%, 26%, 8%, 16%, 5%) alone does not predict the gain: the 8B model starts with a clearly higher share than 4B and 14B but still gains nothing, because its mixed groups reflect uncertainty about the diagnosis, which a 3-token reward at this learning rate does not fix, and not a format failure. With five models this is a pattern, not a fit. The five rows are single runs, so they carry no seed variation.

**Larger models.** The Qwen3-8B and 14B runs used `panther/run_grpo_large.sbatch` on one NVIDIA H200 (Panther cluster), with the same code, the same 480-case pool and the same seed 660 (the adapters, 70 MB or more each, are not in the ZIP).

**Table B4. Cross-lingual transfer: the adapter was trained on English prompts only and is evaluated on Chinese prompts (greedy, 3 tokens, same verifier).**

| Prompt language (same 240 held-out cases) | Base: scorable / correct | Adapter: scorable / correct | Improved / regressed | Format-free argmax over A/B/C (base to adapter, of 240) | Probability mass on A/B/C (base to adapter) |
|---|---|---|---|---|---|
| English (main result) | 167 / 99 | 240 / 132 | 35 / 2 | not measured | not measured |
| Chinese (machine-translated) | 77 / 48 | 163 / 92 | 44 / 0 | 123 to 123 | 0.34 to 0.66 |

**B4. Does the English-trained adapter work in Chinese?** The 240 held-out cases were machine-translated into Simplified Chinese (findings and the three diagnosis names; Qwen3-14B, greedy, scripts 20 and 21), with a Chinese instruction line and the same A/B/C letters. I read a sample of the translations and they are accurate, with a few terms slightly narrower than the English (for example 'genital area' became a vulvar term); I did not review all 240, so treat the Chinese numbers as indicative. The base model answers in Chinese prose far more often than it answers with a letter: only 77 of 240 replies are scorable, and the most common invalid reply starts with 'According to the clinical findings' (84 cases). The adapter, which never saw Chinese, raises this to 163 scorable and from 48 to 92 correct, with 44 cases improved and 0 regressed (exact McNemar p = 1.1e-13). So the learned behaviour 'answer with just a letter' transfers across languages, but only partly: 77 replies are still unscorable, against none in English. As in English, the gain is format and not knowledge: when the format is removed (argmax over the first-token probabilities of A/B/C) the base model and the adapter get the same 123 of 240 right (51%, for comparison, the English forced choice averaged over the three option orders is about 57%, which is not an identical measure), while the probability mass on the three letters rises from 0.34 to 0.66. This is one adapter, one translation and one run; it shows transfer, it does not measure how much.

**Table B5. Ablations of the training recipe (Qwen3-1.7B, group 4, seed 660, 200 steps; the base model scores 167 scorable / 99 correct in every row).**

| Training change (one at a time) | Adapter: scorable / correct | Improved / regressed | Forced choice, normal prompt (of 720) | Forced choice, after prefix (of 720) | Mixed groups, steps 1-20 to 101-200 | Seconds / peak GB |
|---|---|---|---|---|---|---|
| Main run (lr 5e-6, group-std scaling, no KL) | 240 / 132 | 35 / 2 | 409 to 410 | 412 to 412 | 26% to 10% | 764 / 4.60 |
| Learning rate 1e-5 | 240 / 135 | 39 / 3 | 409 to 420 | 412 to 417 | 24% to 4% | 681 / 4.59 |
| Learning rate 2e-6 | 232 / 124 | 26 / 1 | 409 to 406 | 412 to 412 | 28% to 13% | 845 / 4.59 |
| No division by the group std | 239 / 131 | 34 / 2 | 409 to 407 | 412 to 418 | 26% to 9% | 770 / 4.60 |
| KL penalty beta = 0.04 | 237 / 125 | 26 / 0 | 409 to 411 | 412 to 415 | 28% to 8% | 946 / 4.61 |

**B5. Ablations.** Each run changes one thing in the main recipe. Reference for seed noise: the three group-of-4 seeds in B1 end at 130-133 correct, so differences of a few cases between single runs are not evidence. **Learning rate.** 135 correct at 1e-5 (240 of 240 scorable) is 2 cases above that range (about the size of the seed noise), and its share of mixed groups falls to 4% in the second half of training, against 10% for the main run: the policy becomes consistent sooner, so later steps have fewer groups with a signal. At 2e-6 the adapter is clearly behind (124 correct, only 232 of 240 scorable): in 200 steps it has not yet fixed the answer format for every case. **Scaling.** Without dividing by the group standard deviation the result (131 correct) is inside the seed range, so no effect of the scaling is visible at this size. **KL penalty.** With beta = 0.04 the adapter ends at 125 correct (237 scorable, 26 improved and 0 regressed): it never makes a correct answer wrong, but it moves less, as expected when the policy is tied to the base model, and it costs 182 s more because of the reference pass. In all four runs the forced-choice scores after the prefix stay within 6 of 720 of the base model, so, as in B1 and B3, what changes is the answer format and not the diagnosis. These are single runs.
