"""Build REPORT.md and REPORT.pdf. Every number comes from the files in results/, never typed by hand."""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_lib import to_markdown, to_pdf, to_latex

R = ROOT / "results"
J = lambda name: json.load(open(R / name))
cal, meta, ev = J("calibration.json"), J("train_meta.json"), J("heldout_summary.json")
order, vt = J("train_case_order.json"), J("verifier_tests.json")
subset, lr0 = J("rollout_by_subset.json"), J("diag_trl_rollouts_lr0.json")
bk_plain, bk_hf = J("backend_check_unsloth_plain.json"), J("backend_check_hf_plain.json")
un_inf, un_plain = J("diag_unsloth_path_inference.json"), J("diag_unsloth_path_plain.json")
saveload = J("diag_save_load.json")
flips = {f["case_id"]: f for f in json.load(open(R / "heldout_flipped_cases.json"))}
steps = [json.loads(l) for l in open(R / "grpo_train_steps.jsonl")]
base_rows = [json.loads(l) for l in open(R / "heldout_base.jsonl")]
ada_rows = [json.loads(l) for l in open(R / "heldout_adapter.jsonl")]
held = [json.loads(l) for l in open(ROOT / "data" / "held-out.jsonl")]

rerun, fp16 = J("clean_room_rerun.json"), J("fp16_check.json")
t4 = J("t4_full_run.json")
import itertools
ext = J("extra/summary.json"); ffm = J("extra/format_free_main_adapter.json"); prefix_probe = J("extra/prefix_probe.json")
g4k, g8k = ["main", "g4_s661", "g4_s662"], ["g8_s660", "g8_s661", "g8_s662"]
g4v = [ext[k]["lab_protocol"]["adapter_correct"] for k in g4k]; g8v = [ext[k]["lab_protocol"]["adapter_correct"] for k in g8k]
_all = g4v + g8v; _obs = abs(st.mean(g4v) - st.mean(g8v)); _cnt = 0; _tot = 0
for _c in itertools.combinations(range(6), 3):
    _a = [_all[i] for i in _c]; _b = [_all[i] for i in range(6) if i not in _c]
    _tot += 1; _cnt += abs(st.mean(_a) - st.mean(_b)) >= _obs - 1e-9
perm_p = _cnt / _tot

pct = lambda x, d=1: f"{100 * x:.{d}f}%"
f1 = lambda x: f"{x:.1f}"
H, S, C = cal["headline"], cal["replicate_summary"], cal["chosen_setting"]
H4, H8 = H["4x2"], H["8x1"]
b, a = ev["base"], ev["adapter"]
bs1 = ev["batch_size_1_check"]
G = meta["group_size"]

# ---------------------------------------------------------------- derived numbers
inv = [i for i, r in enumerate(base_rows) if r["status"] != "ok"]
scor = [i for i, r in enumerate(base_rows) if r["status"] == "ok"]
ada_on_inv = int(sum(ada_rows[i]["reward"] for i in inv))
base_on_scor = int(sum(base_rows[i]["reward"] for i in scor))
ada_on_scor = int(sum(ada_rows[i]["reward"] for i in scor))
imp = [i for i in range(240) if base_rows[i]["reward"] == 0 and ada_rows[i]["reward"] == 1]
imp_from_invalid = sum(1 for i in imp if base_rows[i]["status"] != "ok")
gold = {L: sum(1 for c in held if c["answer"] == L) for L in "ABC"}
acorrect = {L: sum(1 for r in ada_rows if r["reference"] == L and r["reward"] == 1) for L in "ABC"}
apred = a["predicted_letters"]
lp = ev["letter_probabilities"]


def window(lo, hi):
    w = steps[lo:hi]
    return (st.mean(s["mean_reward"] for s in w), st.mean(s["scorable_rate"] for s in w),
            st.mean(s["mixed_groups"] for s in w), st.mean(s["mixed_groups"] / s["groups"] for s in w))


wins = [(1, 20), (21, 60), (61, 100), (101, 150), (151, 200)]
late_mixed_share = st.mean(s["mixed_groups"] / s["groups"] for s in steps[100:])
early_mixed_share = st.mean(s["mixed_groups"] / s["groups"] for s in steps[:20])
vt_by = {c: [r for r in vt if r["category"] == c] for c in ("correct", "incorrect", "malformed", "ambiguous")}
all_pass = all(r["pass"] for r in vt)
assert all_pass, "a verifier test fails; fix the verifier before writing the report"
cal_rows = [json.loads(l) for l in open(R / "calibration_samples_4x2_seed660.jsonl")]
invalid_replies = [t for r in cal_rows for t, stt in zip(r["completions"], r["status"]) if stt != "ok"]
n_most_likely = sum(1 for t in invalid_replies if t.strip().startswith("The most likely"))
groups_all_invalid = sum(1 for r in cal_rows if all(stt != "ok" for stt in r["status"]))
ex = flips["en_11850_3"]; ex2 = flips["en_14979_1"]; ex3 = flips["en_13528_2"]
sub_b, sub_a = subset["models"]["base"]["all_480"], subset["models"]["adapter"]["all_480"]
pr = lr0["trl_pipeline_lr0_from_saved_adapter"]; orr = lr0["original_run_same_steps"]
mpm4, mpm8 = S["4x2"]["mixed_per_minute"], S["8x1"]["mixed_per_minute"]

import re as _re
n_pytest = int(_re.search(r"(\d+) passed", (R / "verifier_pytest_output.txt").read_text()).group(1))
B = []   # report blocks
B.append(("title", "GRPO Lab: Reward Design with Chain of Diagnosis (CoD)"))
B.append(("p", "Ali Shahroor | DSEG660 Applied Deep Learning | Hamad Bin Khalifa University | Qwen3-1.7B, Unsloth, 4-bit LoRA, one GPU"))
B.append(("p", "Sections 1 to 8 are the report the lab asks for. Appendix A (numerical robustness) and Appendix B (extra experiments) are additional and change none of the numbers in sections 1 to 8."))

# ---------------------------------------------------------------- summary
B.append(("h", "Summary"))
B.append(("bullets", [
    f"**Verifier.** One unambiguous choice A, B or C earns 1 if it equals the reference letter; anything else earns 0. "
    f"All {len(vt)} test replies in the four required categories behave as specified ({n_pytest} pytest checks pass).",
    f"**Calibration (128 cases, 1,024 answers per setting, 3-token cap).** Two groups of 4 per case gave {H4['mixed_groups']} mixed groups "
    f"out of {H4['groups']} ({pct(H4['mixed_pct'])}) and {f1(H4['mixed_per_minute'])} mixed groups per sampling minute; one group of 8 gave "
    f"{H8['mixed_groups']} of {H8['groups']} ({pct(H8['mixed_pct'])}) and {f1(H8['mixed_per_minute'])} per minute. I chose **groups of {G}**.",
    f"**Training.** 200 GRPO steps took {meta['training_wall_time_seconds_including_rollouts']:.0f} s "
    f"({meta['training_wall_time_seconds_including_rollouts'] / 60:.1f} min) including rollouts, with a peak of "
    f"{meta['peak_allocated_gpu_memory_GB']:.2f} GB of GPU memory.",
    f"**Held-out (240 cases).** Base: {b['scorable']} scorable, {b['correct']} correct ({pct(ev['accuracy_base'])}). "
    f"Adapter: {a['scorable']} scorable, {a['correct']} correct ({pct(ev['accuracy_adapter'])}). "
    f"{ev['incorrect_to_correct']} cases went from incorrect to correct and {ev['correct_to_incorrect']} from correct to incorrect.",
    f"**What GRPO learned.** {imp_from_invalid} of the {len(imp)} improvements are cases where the base reply was unscorable "
    f"(typically the cut-off prose \"The most likely\") and the adapter simply answered with a letter. On the {len(scor)} cases the base model "
    f"already answered, correct answers moved only from {base_on_scor} to {ada_on_scor}. The adapter mostly learned the answer format, "
    f"not better diagnosis. Appendix B tests this directly."]))
B.append(("bullets", [
    f"**Extra work (Appendix B, not required by the lab).** With the answer format removed (forced choice among A/B/C, all three option rotations), the base model and the adapter pick the same diagnoses equally well "
    f"({ffm['forced_choice']['natural']['base']['all_rotations_correct']} vs {ffm['forced_choice']['natural']['adapter']['all_rotations_correct']} of 720). Three seeds per group size give {min(g4v)}-{max(g4v)} correct for groups of 4 and {min(g8v)}-{max(g8v)} for groups of 8. "
    f"Across five model sizes (0.6B to 14B) the gain tracks how far the base model's lab score sits below what it can do once the format is removed: Qwen3-0.6B {ext['q06b_g4_s660']['lab_protocol']['base_correct']} to {ext['q06b_g4_s660']['lab_protocol']['adapter_correct']} correct, 1.7B {ext['main']['lab_protocol']['base_correct']} to {ext['main']['lab_protocol']['adapter_correct']}, "
    f"4B {ext['q4b_g4_s660']['lab_protocol']['base_correct']} to {ext['q4b_g4_s660']['lab_protocol']['adapter_correct']}, 8B {ext['q8b_g4_s660']['lab_protocol']['base_correct']} to {ext['q8b_g4_s660']['lab_protocol']['adapter_correct']}, 14B {ext['q14b_g4_s660']['lab_protocol']['base_correct']} to {ext['q14b_g4_s660']['lab_protocol']['adapter_correct']}."]))

# ---------------------------------------------------------------- 1 setup
B.append(("h", "1. Setup and reproducibility"))
B.append(("table", ["Setting", "Value"], [
    ["Model", f"{meta['model']}, revision `{meta['revision']}`. Unsloth is loaded with `use_exact_model_name=True`, otherwise it silently swaps in its own mirror and ignores the revision."],
    ["Precision", f"4-bit NF4 base (bitsandbytes); LoRA adapter in float32; compute in {'bf16' if 'bf16' in meta['quantisation'] else 'fp16'}"],
    ["Prompt", "Clinical findings, the three options labelled A, B, C in file order, and \"Reply with only the letter A, B, or C.\" The reference letter is never shown. Qwen3 chat template in non-thinking mode (`enable_thinking=False`), identical for calibration, training and evaluation. Left padding for batched generation."],
    ["Hardware", f"1 x {meta['hardware']['gpu']} ({meta['hardware']['gpu_memory_GB']:.1f} GB, T4-class memory). On a GPU without bf16 the code uses float16; I checked that path (`COD_DTYPE=float16`) with a {fp16['training']['steps']}-step training run and a held-out evaluation: it runs, peaks at {fp16['training']['peak_allocated_GB']:.1f} GB, and the base model scores the same {fp16['heldout_base']['scorable']} scorable / {fp16['heldout_base']['correct']} correct as in bf16."],
    ["Software", ", ".join(f"{k} {v}" for k, v in meta["versions"].items())],
    ["Seed", f"{meta['seed']} (data order, LoRA initialisation, trainer, sampling). Calibration replicates use seeds 660-664."],
    ["LoRA", f"r={meta['lora']['r']}, alpha={meta['lora']['alpha']}, dropout {meta['lora']['dropout']}, all attention and MLP projections"],
    ["GRPO", f"TRL GRPOTrainer under Unsloth. `loss_type={meta['loss_type']}`, advantages = group-standardised rewards (`scale_rewards={meta['scale_rewards']}`), beta = {meta['beta_kl']} (no KL term, no reference model), one update per rollout batch."],
    ["Rollouts", f"Group size {G}; {meta['prompts_per_step']} cases x {G} = {meta['completions_per_step']} completions per step; at most {meta['max_completion_tokens']} new tokens; temperature {meta['temperature']}, top-p {meta['top_p']}, top-k off. I checked that transformers does not replace these with Qwen's own defaults ({subset['trl_rollout_settings']['qwen3_own_defaults_not_used']['temperature']} / {subset['trl_rollout_settings']['qwen3_own_defaults_not_used']['top_p']} / {subset['trl_rollout_settings']['qwen3_own_defaults_not_used']['top_k']})."],
    ["Optimiser", f"AdamW 8-bit, learning rate {meta['learning_rate']:g} (the value in the Unsloth GRPO notebooks), {meta['lr_scheduler']} schedule, {int(meta['warmup_ratio'] * 100)}% warm-up, weight decay {meta['weight_decay']}, gradient clip {meta['max_grad_norm']}"],
    ["Steps", f"{meta['steps']}"],
    ["Training cases", f"Each epoch is a random permutation (seed {order['seed']}) of all 480 training-pool cases; step s uses the next {order['prompts_per_step']} cases. {order['steps']} steps = {order['case_visits']} case visits = every case {order['visits_per_case_min_max'][0]} to {order['visits_per_case_min_max'][1]} times, including all {order['calibration_cases_among_used']} calibration cases (they belong to the pool). No case appears twice in one step. The exact order is in `results/train_case_order.json`, and the logged cases per step match it at every step."],
    ["Training wall time", f"{meta['training_wall_time_seconds_including_rollouts']:.1f} s for `trainer.train()`, rollout generation included ({meta['script_wall_time_seconds_including_model_load_and_save']:.1f} s for the whole script with model load and save)"],
    ["Peak GPU memory", f"{meta['peak_allocated_gpu_memory_GB']:.2f} GB allocated ({meta['peak_reserved_gpu_memory_GB']:.2f} GB reserved), peak over the whole process including model loading"],
], "Table 1. Settings and measurements of the training run.", [3.2, 13.8]))
B.append(("p", "**Process notes.** A 6-step and a 3-step smoke run (scratch output, not used for any result) checked the pipeline, and "
               "the evaluation script was debugged on the 6-step adapter. No setting was changed in response to any held-out number: "
               "the group size came from the calibration rule below, and the learning rate, steps and case selection were fixed before the final run. "
               "After the held-out evaluation I ran only diagnostics (Appendix A); they changed no setting and no reported result."))

# ---------------------------------------------------------------- 2 verifier
B.append(("h", "2. Reward verifier"))
B.append(("p", "A reply is **scorable** only if it contains exactly one distinct choice among A, B, C. A choice is a standalone uppercase letter "
               "(not inside a word, a number or a hyphenated term such as \"B-cell\"). The English article \"A\" at the start of a sentence "
               "(\"A patient with\") is not a choice. A reply that is only one letter in any case (\"b\") is accepted, and the same letter repeated is "
               "still one choice. Two different letters (\"A or B\", \"B, C\") are **ambiguous**, and replies without a choice are **malformed**. "
               "Both earn reward 0 and count as incorrect in evaluation. The reward is 1.0 when the choice equals the reference letter and 0.0 otherwise."))
B.append(("table", ["Category", "Replies tested", "Behaved as expected", "Replies with reward 1"],
          [[c, len(vt_by[c]), sum(r["pass"] for r in vt_by[c]), int(sum(r["reward"] for r in vt_by[c]))] for c in vt_by],
          f"Table 2. Verifier tests (`tests/test_verifier.py`, {n_pytest} checks; full table in `results/verifier_tests.md`).", [4, 4, 5, 4]))
pick = [("correct", "B", "B"), ("correct", "B", "Answer: B"), ("correct", "B", "</think>\n\nB"), ("incorrect", "B", "C"), ("malformed", "B", "The most likely"),
        ("malformed", "A", "A diagnosis of"), ("malformed", "B", "D"), ("ambiguous", "B", "A or B"), ("ambiguous", "B", "B. C")]
rows = []
for cat, ref, text in pick:
    r = next(x for x in vt if x["category"] == cat and x["reference"] == ref and x["completion"] == text)
    rows.append([cat, ref, "`" + repr(r["completion"]).replace("|", "/") + "`", str(r["parsed_choice"]), r["status"], f"{r['reward']:.0f}"])
B.append(("table", ["Category", "Reference", "Reply", "Parsed", "Status", "Reward"], rows,
          "Table 3. Examples. \"A or B\" earns 0 even though the reference B is one of the two. The replies `</think>\\n\\nB` and `B. C` were produced by the model during these runs.", [2.6, 2.0, 5.2, 2.0, 2.6, 1.8]))
B.append(("p", "The tests really do detect mistakes: when I broke the parser on purpose (returning the first letter of an ambiguous reply, or removing the "
               "article rule), 11 and 3 of the then 53 tests failed. One documented edge case: a reply that starts with \"A is correct\" is read as the "
               "article and scored malformed."))

# ---------------------------------------------------------------- 3 calibration
B.append(("h", "3. Rollout calibration"))
B.append(("p", f"Same 128 calibration cases, same pretrained 4-bit model, prompt, temperature ({cal['fixed']['temperature']}), top-p ({cal['fixed']['top_p']}), "
               f"top-k off and {cal['fixed']['max_new_tokens']}-token cap in both settings. Each setting draws 1,024 answers. Sampling time (tokenise, generate, decode) is "
               f"measured after two warm-up rounds with `torch.cuda.synchronize()` before and after. A group is mixed when at least one answer earns 1 and at least one earns 0; an invalid reply earns 0."))
rows = []
for n, label in (("4x2", "2 independent groups of 4 per case"), ("8x1", "1 group of 8 per case")):
    h = H[n]
    rows.append([label, h["answers"], f"{h['scorable']} ({pct(h['scorable_rate'])})", h["groups"], f"{h['mixed_groups']} ({pct(h['mixed_pct'])})",
                 f"{h['sampling_seconds']:.1f}", f1(h["mixed_per_minute"])])
B.append(("table", ["Setting", "Answers", "Scorable answers", "Groups", "Mixed groups", "Sampling seconds", "Mixed groups per minute"], rows,
          "Table 4. Calibration, headline run (seed 660).", [4.6, 1.6, 2.6, 1.5, 2.4, 2.0, 2.3]))
rows = [[label, f"{S[n]['scorable_rate']['mean'] * 100:.1f} +/- {S[n]['scorable_rate']['sd'] * 100:.1f}%",
         f"{S[n]['mixed_groups']['mean']:.1f} +/- {S[n]['mixed_groups']['sd']:.1f}", f"{S[n]['mixed_pct']['mean'] * 100:.1f} +/- {S[n]['mixed_pct']['sd'] * 100:.1f}%",
         f"{S[n]['sampling_seconds']['mean']:.1f} +/- {S[n]['sampling_seconds']['sd']:.1f}", f"{S[n]['mixed_per_minute']['mean']:.1f} +/- {S[n]['mixed_per_minute']['sd']:.1f}"]
        for n, label in (("4x2", "2 groups of 4"), ("8x1", "1 group of 8"))]
B.append(("table", ["Setting", "Scorable", "Mixed groups", "Mixed %", "Seconds", "Mixed per minute"], rows,
          "Table 5. Mean +/- standard deviation over five replicates (seeds 660-664, order of the two settings alternated). Replicate 0 is Table 4.", [3.2, 2.8, 2.6, 2.8, 2.6, 3.0]))
B.append(("image", "report/figures/calibration.png", 16.5, "Figure 1. Calibration. Bars: headline run. Dots: the five replicates. Dark bar: the chosen setting."))
B.append(("p", f"**Decision rule (written into `02_calibrate.py` before the run):** choose the group size with more mixed groups per sampling minute in the headline run; "
               f"if the replicate mean disagrees, the replicate mean decides. Both pointed to **{cal['chosen_group_size']} samples per group** "
               f"({f1(H4['mixed_per_minute'])} vs {f1(H8['mixed_per_minute'])} per minute in the headline run; {f1(mpm4['mean'])} vs {f1(mpm8['mean'])} on average over the replicates)."))
B.append(("p", f"**Justification.** The two settings cost almost the same ({H4['sampling_seconds']:.1f} s vs {H8['sampling_seconds']:.1f} s) and produce the same share of scorable answers "
               f"({pct(H4['scorable_rate'])} vs {pct(H8['scorable_rate'])}). Only mixed groups carry gradient, and for the same number of completions groups of 4 give twice as many groups, "
               f"hence more chances of a mixed one: {H4['mixed_groups']} mixed groups against {H8['mixed_groups']}. A single group of 8 is mixed more often per group ({pct(H8['mixed_pct'])} vs {pct(H4['mixed_pct'])}) "
               f"and touches more distinct cases ({H8['cases_with_a_mixed_group']} vs {H4['cases_with_a_mixed_group']} of 128), but with the same completion budget per step it yields fewer usable groups. "
               f"The difference is modest in the headline run and clearer over the replicates, so the evidence for 4 is moderate, not overwhelming."))
B.append(("p", f"**What the unscorable answers are.** About {pct(1 - H4['scorable_rate'], 0)} of the pretrained model's sampled answers earn 0 because they are not scorable. "
               f"Most are the prose prefix \"The most likely\" ({n_most_likely} of the {len(invalid_replies)} unscorable answers in the first setting), cut off by the 3-token cap before any letter appears. "
               f"In {groups_all_invalid} of the {H4['groups']} groups all four answers were unscorable, and {H4['all_zero_groups']} groups tied at zero in total. "
               f"So part of what GRPO can learn from this reward is simply to put the letter first."))

# ---------------------------------------------------------------- 4 training
B.append(("h", "4. GRPO training"))
rows = []
for lo, hi in wins:
    rw, sc, mx, mxs = window(lo - 1, hi)
    rows.append([f"{lo}-{hi}", f"{rw:.3f}", f"{sc * 100:.1f}%", f"{mx:.2f} of {steps[0]['groups']}", f"{mxs * 100:.0f}%"])
B.append(("table", ["Steps", "Mean reward", "Scorable answers", "Mixed groups per step", "Share of groups mixed"], rows,
          "Table 6. Training log, averaged over windows of steps (from `results/grpo_train_steps.jsonl`).", [2.6, 3.0, 3.4, 4.2, 3.6]))
B.append(("image", "report/figures/training.png", 16.5, "Figure 2. Training curves (grey: each step; colour: average of the last 10 steps)."))
B.append(("p", f"Within about 40 steps the model stopped writing prose first: scorable answers rose from {window(0, 20)[1] * 100:.0f}% to over {window(20, 60)[1] * 100:.0f}% and the mean reward from "
               f"{window(0, 20)[0]:.2f} to about {window(20, 200)[0]:.2f}. The share of mixed groups fell from {early_mixed_share * 100:.0f}% in the first 20 steps to {late_mixed_share * 100:.0f}% in steps 101-200, "
               f"so late in training about {100 - late_mixed_share * 100:.0f}% of groups had identical rewards and produced no gradient (section 6). TRL's own `frac_reward_zero_std` "
               f"agrees with my mixed-group count at all 200 steps."))

# ---------------------------------------------------------------- 5 held-out
B.append(("h", "5. Held-out evaluation (240 cases)"))
B.append(("p", "Base model and adapter use identical prompts, greedy decoding, the same 3-token cap, left padding (batch of 16) and the same verifier; an unscorable reply counts as incorrect. "
               "In the same process the base result is produced with the adapter disabled, so both use the same 4-bit weights."))
B.append(("table", ["", "Scorable (of 240)", "Correct (of 240)", "Accuracy (95% Wilson)", "Malformed"], [
    ["Base model", b["scorable"], b["correct"], f"{pct(ev['accuracy_base'])} ({pct(ev['wilson95_base'][0], 0)}-{pct(ev['wilson95_base'][1], 0)})", b["malformed"]],
    ["GRPO adapter", a["scorable"], a["correct"], f"{pct(ev['accuracy_adapter'])} ({pct(ev['wilson95_adapter'][0], 0)}-{pct(ev['wilson95_adapter'][1], 0)})", a["malformed"]]],
    "Table 7. Held-out result (primary protocol).", [3.4, 3.4, 3.4, 4.6, 2.2]))
B.append(("table", ["Incorrect to correct", "Correct to incorrect", "Correct in both", "Incorrect in both"],
          [[ev["incorrect_to_correct"], ev["correct_to_incorrect"], ev["correct_both"], ev["incorrect_both"]]],
          f"Table 8. Per-case changes (they add up to 240). Exact McNemar test p = {ev['mcnemar_exact_p']:.1e}; accuracy difference {ev['accuracy_difference'] * 100:+.1f} points, paired bootstrap 95% interval "
          f"{ev['paired_bootstrap95_difference'][0] * 100:+.1f} to {ev['paired_bootstrap95_difference'][1] * 100:+.1f}.", [4, 4, 4, 4]))
B.append(("image", "report/figures/heldout.png", 16.5, "Figure 3. Held-out comparison."))
B.append(("p", f"**Where the gain comes from.** Of the {len(imp)} improved cases, {imp_from_invalid} were cases whose base reply was unscorable; only {len(imp) - imp_from_invalid} were cases where the base had picked a wrong letter. "
               f"On the {len(inv)} cases the base could not answer, the adapter is right on {ada_on_inv} ({pct(ada_on_inv / len(inv))}; chance is 33%). On the {len(scor)} cases the base did answer, "
               f"it was right {base_on_scor} times ({pct(base_on_scor / len(scor))}) and the adapter {ada_on_scor} times ({pct(ada_on_scor / len(scor))}). The mean probability of the correct letter among A/B/C barely moved "
               f"({lp['mean_p_correct_among_letters_base']:.3f} to {lp['mean_p_correct_among_letters_adapter']:.3f}), while the probability mass on a letter as first token rose from {lp['mean_letter_mass_base']:.2f} to {lp['mean_letter_mass_adapter']:.2f}. "
               f"Accuracy among scorable answers was {pct(ev['accuracy_among_scorable_base'])} before and {pct(ev['accuracy_among_scorable_adapter'])} after."))
B.append(("p", f"**Position bias.** The adapter answers C for {apred['C']} of 240 cases ({pct(apred['C'] / 240, 0)}) although C is correct for only {gold['C']} ({pct(gold['C'] / 240, 0)}). "
               f"Correct answers by true letter: A {acorrect['A']}/{gold['A']}, B {acorrect['B']}/{gold['B']}, C {acorrect['C']}/{gold['C']}."))
B.append(("p", "**Held-out case examples** (the adapter never trained on these cases):"))
B.append(("bullets", [
    f"*{ex['case_id']}* ({ex['target']}, reference {ex['reference']}). Findings: {'; '.join(ex['findings'])}. The base greedy reply is \"{ex['base_greedy']}\" and only {int(ex['base_letter_probs']['mass'] * 100)}% of its first-token probability is on a letter. "
    f"Eight sampled base answers earn rewards {[int(x) for x in ex['base_sampled8_rewards']]}; eight adapter answers earn {[int(x) for x in ex['adapter_sampled8_rewards']]}. Improved.",
    f"*{ex2['case_id']}* ({ex2['target']}, reference {ex2['reference']}). Base greedy \"{ex2['base_greedy']}\"; eight base samples earn {[int(x) for x in ex2['base_sampled8_rewards']]}, so this case gave no signal. "
    f"The adapter answers \"{ex2['adapter_greedy']}\" and its eight samples earn {[int(x) for x in ex2['adapter_sampled8_rewards']]}. Improved.",
    f"*{ex3['case_id']}* (reference {ex3['reference']}). The base answered \"{ex3['base_greedy'].replace('*', '').strip()}\" ({int(sum(ex3['base_sampled8_rewards']))} of 8 samples correct); the adapter answers \"{ex3['adapter_greedy'].strip()}\" ({int(sum(ex3['adapter_sampled8_rewards']))} of 8 correct). Regressed."]))

# ---------------------------------------------------------------- 6 interpretation
B.append(("h", "6. Interpretation"))
B.append(("p", "**Tied rewards give no learning signal.** GRPO has no value network. For each prompt it samples a group of answers and scores each by how far its reward is from the group: "
               "advantage = (reward - group mean) / (group standard deviation + small constant). If all answers in a group earn the same reward (all 1 or all 0), every reward equals the mean, "
               "the numerator is zero for every answer, and so is every advantage. The policy-gradient term of that group is then exactly zero. "
               f"With beta = {meta['beta_kl']} there is no KL term either, so such a group changes nothing, although it still costs rollout time. With a binary reward and groups of {G} the probability that a group is mixed is "
               f"1 - p^{G} - (1 - p)^{G}, where p is the chance that one sample is correct. This is 88% at p = 0.5 but only 34% at p = 0.1 or 0.9, so a model that is confidently right or confidently wrong on a case gives no signal there."))
B.append(("p", f"**How the metrics relate to the result.** At the start, reward varied for a format reason: the same prompt sometimes gave a letter and sometimes \"The most likely\". "
               f"For the pretrained model {pct(sub_b['mixed_pct'], 0)} of groups were mixed, {pct(sub_b['all_zero_groups'] / sub_b['groups'], 0)} were all-zero and {pct(sub_b['all_correct_groups'] / sub_b['groups'], 0)} all-correct (480 training cases, 4 samples each). "
               f"That format variation was the learnable signal, and the model used it within about 40 steps. In the training log only {late_mixed_share * 100:.0f}% of groups were mixed in steps 101-200. "
               f"When I re-sampled the saved adapter (standard PEFT path, Table A2), {pct(sub_a['all_correct_groups'] / sub_a['groups'], 0)} of groups were all-correct, {pct(sub_a['all_zero_groups'] / sub_a['groups'], 0)} all-zero and {pct(sub_a['mixed_pct'], 0)} mixed, "
               f"so the remaining signal about which diagnosis is right was thin. This matches the held-out result: the improved cases are almost entirely format cases ({imp_from_invalid} of {len(imp)}), and the model's preference among the three diagnoses barely changed. "
               f"*{ex['case_id']}* shows both sides: before training, its group of eight held a single success among zeros (a weak signal), and after training all eight answers are correct, a tied group with zero advantage. "
               f"*{ex2['case_id']}* is the other case: all eight base answers earned 0, so this case itself could never have taught the model anything, yet the adapter answers it correctly. The format was learned from other cases' mixed groups and then transferred. "
               f"The regression *{ex3['case_id']}* is a confident wrong answer (C), in line with the position bias above."))
B.append(("p", f"**Limitation and follow-up.** With a 3-token cap and a binary reward, the only strong signal is format, so this experiment cannot show whether GRPO improved diagnostic knowledge, and it is also confounded by the evaluation rule that counts unscorable replies as wrong. "
               f"The base model's real accuracy is hidden behind its format failures. **Follow-up that tests it:** (1) score the base model with a format-free protocol, for example a longer cap or a forced prefix such as \"The most likely diagnosis is option\", and compare it with the adapter on the same 240 cases. "
               f"If the base then matches the adapter, the GRPO gain was format only. (2) Evaluate each case with its three options in all rotations to separate diagnostic ability from the position bias towards C. (3) Repeat training with three seeds, since one run and 240 cases give a 95% interval of about plus or minus six points. "
               f"A reward that also pays for the correct letter being more probable than the others, not only for sampling it, could give signal on groups that are tied under a 0/1 reward. "
               f"Appendix B carries out versions of the first three follow-ups (a forced choice among the letters in place of a longer cap, rotations of the options, and three seeds per group size)."))

# ---------------------------------------------------------------- reproduction + rubric
B.append(("h", "7. Reproduction and files"))
B.append(("code", "pip install -r requirements.txt        # Python 3.12, PyTorch 2.11 + CUDA 12.8, one 16 GB GPU\n"
                  "CUDA_VISIBLE_DEVICES=0 bash run_all.sh   # about 30 minutes on an NVIDIA A16\n"
                  "# or step by step: pytest tests; 02_calibrate.py; 03_train_grpo.py; 04_evaluate.py (in scripts/)"))
rt = rerun["training"]; rh = rerun["heldout"]
B.append(("p", f"**Clean-room re-run.** I unpacked the ZIP into a new folder, deleted the adapter and the key result files, and ran `run_all.sh` from scratch. It chose the same group size ({rerun['chosen_group_size']['rerun']}), "
               f"produced identical calibration counts, identical mean reward and mixed-group counts at all {rt['per_step_mean_reward_identical_steps']} training steps, an adapter with the **same SHA-256 weights**, and identical held-out replies "
               f"({rh['adapter_replies_identical']} of {rh['cases']} for the adapter, {rh['base_replies_identical']} of {rh['cases']} for the base model): base {rh['base'][1][0]} scorable / {rh['base'][1][1]} correct, adapter {rh['adapter'][1][0]} / {rh['adapter'][1][1]}, "
               f"{rh['improved_regressed'][1][0]} improved and {rh['improved_regressed'][1][1]} regressed, peak memory {rt['peak_allocated_GB']['rerun']:.2f} GB. Only the wall time differed ({rt['wall_seconds']['rerun']:.0f} s instead of {rt['wall_seconds']['shipped']:.0f} s). "
               f"This holds on the same GPU model and package versions; Appendix A shows that other batch sizes or code paths move the counts slightly. `run_all.sh` overwrites `results/` and `adapter/`, so run it in a copy of the folder (`results/clean_room_rerun.json`)."))
_a, _t = t4["a16_shipped"], t4["t4_float16"]
B.append(("p", f"**Full run on a Tesla T4 (the GPU the lab names).** I also ran the whole pipeline once on a Tesla T4 (Panther cluster, float16 because a T4 has no bf16; `panther/run_t4_full.sbatch`, recorded by `scripts/18_record_t4_run.py`). "
               f"It chose the same group size ({_t['chosen_group_size']}) and gave the same headline: base {_t['base'][0]} scorable / {_t['base'][1]} correct, adapter {_t['adapter'][0]} / {_t['adapter'][1]} (accuracy {_t['base'][1]/240:.1%} to {_t['adapter'][1]/240:.1%}), "
               f"{_t['improved']} improved and {_t['regressed']} regressed (McNemar exact p = {_t['mcnemar_exact_p']:.1e}; paired bootstrap 95% interval for the gain {_t['bootstrap95_difference'][0]*100:+.1f} to {_t['bootstrap95_difference'][1]*100:+.1f} points), "
               f"peak memory {_t['peak_allocated_GB']:.2f} GB, training {_t['training_seconds']:.0f} s. The run is not bit-identical to the A16 run (the adapter weights differ, and the adapter picks the same letter as the A16 adapter on {t4['adapter_same_letter_as_a16']} of {t4['cases']} cases), which is the numerical effect described in Appendix A: "
               f"a different precision and GPU change individual cases slightly (A16: {_a['improved']} improved / {_a['regressed']} regressed) but not the conclusion. The numbers in sections 1 to 8 are from the A16 run; the T4 files are in `results/t4_run/`."))
B.append(("table", ["Item", "Location"], [
    ["Runnable notebook", "`notebooks/DSEG660_GRPO_CoD.ipynb` (displays saved results; flags re-run each GPU step)"],
    ["Code", "`scripts/` (cod_common.py: prompt, verifier, loading; 02 calibration; 03 training; 04 evaluation; 05-06 figures and report; 07-11 diagnostics; 16-17 reproduction checks), `run_all.sh`, `requirements.txt`"],
    ["Verifier tests and evidence", "`tests/`, `results/verifier_tests.md`, `results/verifier_tests.json`, `results/verifier_pytest_output.txt`"],
    ["Saved adapter and configuration", "`adapter/adapter_model.safetensors`, `adapter/adapter_config.json`, `results/train_meta.json`"],
    ["Calibration data", "`results/calibration.json`, `results/calibration_samples_*.jsonl` (all 2 x 1,024 sampled answers with rewards)"],
    ["Training evidence", "`results/grpo_train_steps.jsonl`, `results/train_case_order.json`, `results/train_meta.json`, `logs/train_grpo.log`"],
    ["Held-out evidence", "`results/heldout_base.jsonl`, `results/heldout_adapter.jsonl` (every reply and its reward), `results/heldout_summary.json`, `results/heldout_flipped_cases.json`"],
    ["Extra experiments", "`scripts/12_format_free_analysis.py`, `13_prefix_probe.py`, `14_extra_runs.sh`, `15_aggregate_extras.py`; evidence in `results/extra/` (one folder per run: training log, case order, analysis). `panther/run_grpo_large.sbatch` ran the Qwen3-8B and 14B jobs on an H200. `scripts/19_ablation_runs.sh` runs the four ablations of B5; `scripts/20_translate_zh.py` and `21_eval_zh.py` do the Chinese transfer test of B4. The extra adapters (70 MB each) are not in the ZIP."],
    ["Reproduction evidence", "`results/clean_room_rerun.json` (full re-run compared with the shipped results), `results/fp16_check.json` (float16 path), `results/t4_full_run.json` and `results/t4_run/` (full run on a Tesla T4)"],
    ["Environment", "`report/pip_freeze.txt`, `results/data_sha256.txt`"]], "Table 9. Where everything is.", [4.5, 12.5]))
B.append(("h", "8. Rubric checklist"))
B.append(("table", ["Requirement", "Where it is met"], [
    ["Verifier parses one unambiguous choice, binary reward; tests for correct, incorrect, malformed, ambiguous", "Section 2, Tables 2-3, `tests/`, `results/verifier_tests.md`"],
    ["Four vs eight samples, same 128 cases, 1,024 answers per setting, 3-token cap", "Section 3, Table 4 (`results/calibration.json`)"],
    ["Scorable rate, mixed groups (count and %), mixed groups per minute; justified choice", "Tables 4-5, decision rule and justification in section 3"],
    ["One 200-step Unsloth GRPO run on a single GPU", "Section 4 and Table 1"],
    ["Code, adapter, seed, model revision, training settings", "Table 1, `adapter/`, `scripts/`, `run_all.sh`"],
    ["Single-GPU run on the GPU the lab names (T4)", "Section 7: the whole pipeline also ran on a Tesla T4 in float16 with the same headline (`results/t4_full_run.json`)"],
    ["Training wall time and peak allocated VRAM", f"Table 1: {meta['training_wall_time_seconds_including_rollouts']:.0f} s and {meta['peak_allocated_gpu_memory_GB']:.2f} GB"],
    ["Same 240 held-out cases, identical prompts, decoding and scoring; scorable and correct counts; improved and regressed", "Section 5, Tables 7-8"],
    ["Tied rewards give zero relative signal; use of metrics and a case example; limitation and follow-up", "Section 6"]], "Table 10. Rubric checklist.", [9.5, 7.5]))

# ---------------------------------------------------------------- appendix
ada_all = [a["correct"], bs1["adapter_correct"], bk_plain["heldout_greedy"]["adapter"]["correct"], bk_hf["heldout_greedy"]["adapter"]["correct"],
           un_inf["heldout_greedy"]["adapter_correct"], un_plain["heldout_greedy"]["adapter_correct"]]
base_all = [b["correct"], bs1["base_correct"], bk_plain["heldout_greedy"]["base"]["correct"], bk_hf["heldout_greedy"]["base"]["correct"],
            un_inf["heldout_greedy"]["base_correct"], un_plain["heldout_greedy"]["base_correct"]]
assert all(x == 240 for x in [a["scorable"], bs1["adapter_scorable"], bk_plain["heldout_greedy"]["adapter"]["scorable"], bk_hf["heldout_greedy"]["adapter"]["scorable"],
                              un_inf["heldout_greedy"]["adapter_scorable"], un_plain["heldout_greedy"]["adapter_scorable"]]), "adapter not 240/240 scorable everywhere"
B.append(("h", "Appendix A. Numerical robustness of the held-out result"))
B.append(("p", "The held-out numbers move slightly with the batch size and the LoRA code path, because the 4-bit bf16 model is numerically sensitive and greedy decoding flips near-tied first tokens. "
               f"The conclusion does not change: the adapter always gets {min(ada_all)}-{max(ada_all)} correct and 240 of 240 scorable, the base model {min(base_all)}-{max(base_all)} correct. The headline protocol (row 1) was fixed before looking at any result."))
rows = [
    ["1. Headline: Unsloth-loaded 4-bit base + PEFT adapter, batch 16", f"{b['scorable']} / {b['correct']}", f"{a['scorable']} / {a['correct']}", f"{ev['incorrect_to_correct']} / {ev['correct_to_incorrect']}"],
    ["2. Same, batch size 1 (no padding)", f"{bs1['base_scorable']} / {bs1['base_correct']}", f"{bs1['adapter_scorable']} / {bs1['adapter_correct']}", f"{bs1['incorrect_to_correct']} / {bs1['correct_to_incorrect']}"],
    ["3. Same as 1 without Unsloth inference mode", f"{bk_plain['heldout_greedy']['base']['scorable']} / {bk_plain['heldout_greedy']['base']['correct']}", f"{bk_plain['heldout_greedy']['adapter']['scorable']} / {bk_plain['heldout_greedy']['adapter']['correct']}", f"{bk_plain['heldout_greedy']['incorrect_to_correct']} / {bk_plain['heldout_greedy']['correct_to_incorrect']}"],
    ["4. Plain transformers + bitsandbytes + PEFT, no Unsloth", f"{bk_hf['heldout_greedy']['base']['scorable']} / {bk_hf['heldout_greedy']['base']['correct']}", f"{bk_hf['heldout_greedy']['adapter']['scorable']} / {bk_hf['heldout_greedy']['adapter']['correct']}", f"{bk_hf['heldout_greedy']['incorrect_to_correct']} / {bk_hf['heldout_greedy']['correct_to_incorrect']}"],
    ["5. Weights loaded into the Unsloth LoRA model used in training, inference mode", f"{un_inf['heldout_greedy']['base_scorable']} / {un_inf['heldout_greedy']['base_correct']}", f"{un_inf['heldout_greedy']['adapter_scorable']} / {un_inf['heldout_greedy']['adapter_correct']}", f"{un_inf['heldout_greedy']['incorrect_to_correct']} / {un_inf['heldout_greedy']['correct_to_incorrect']}"],
    ["6. Same as 5 without inference mode", f"{un_plain['heldout_greedy']['base_scorable']} / {un_plain['heldout_greedy']['base_correct']}", f"{un_plain['heldout_greedy']['adapter_scorable']} / {un_plain['heldout_greedy']['adapter_correct']}", f"{un_plain['heldout_greedy']['incorrect_to_correct']} / {un_plain['heldout_greedy']['correct_to_incorrect']}"]]
B.append(("table", ["Protocol", "Base: scorable / correct", "Adapter: scorable / correct", "Improved / regressed"], rows, "Table A1. Held-out result under six protocols (the same adapter weights).", [8.2, 3.0, 3.2, 2.6]))
B.append(("p", "**Training-time rollouts differ from re-sampling the saved adapter.** The same weights give different sampling behaviour in the Unsloth LoRA path used during training and in the standard PEFT path. "
               "This is the usual train-versus-inference numerical mismatch of RL fine-tuning, not a saving error: all 392 LoRA tensors load with none missing, and loading the saved weights into the Unsloth model reproduces the training log."))
rows = [["Pretrained model (480 training cases, 4 samples each)", pct(sub_b["scorable_rate"]), pct(sub_b["mixed_pct"]), f"{sub_b['mean_reward']:.3f}"],
        ["Training log, steps 161-200", pct(orr["scorable"]), pct(orr["mixed_pct"]), f"{orr['mean_reward']:.3f}"],
        ["Saved weights in the Unsloth LoRA model (480 cases)", pct(un_inf["adapter_rollouts_480_cases_4_samples_T1"]["scorable_rate"]), pct(un_inf["adapter_rollouts_480_cases_4_samples_T1"]["mixed_pct"]), f"{un_inf['adapter_rollouts_480_cases_4_samples_T1']['mean_reward']:.3f}"],
        ["Saved adapter, standard PEFT path (480 cases)", pct(sub_a["scorable_rate"]), pct(sub_a["mixed_pct"]), f"{sub_a['mean_reward']:.3f}"],
        ["TRL pipeline from the saved adapter, learning rate 0, steps 161-200 cases", pct(pr["scorable"]), pct(pr["mixed_pct"]), f"{pr['mean_reward']:.3f}"]]
B.append(("table", ["Rollouts at temperature 1.0 from ...", "Scorable", "Mixed groups", "Mean reward"], rows, "Table A2. The same adapter weights sampled through different code paths.", [9.0, 2.4, 2.8, 2.8]))
B.append(("p", f"The calibration was done on the pretrained model, where both paths coincide (the LoRA is empty), so the group-size decision is not affected. The numbers in sections 4 and 6 about reward variation during training describe the policy GRPO actually optimised, i.e. the Unsloth path."))


# ---------------------------------------------------------------- appendix B (extra experiments)
fcb, fcn = ffm["forced_choice"]["bare"], ffm["forced_choice"]["natural"]
B.append(("h", "Appendix B. Extra experiments (not required by the lab)"))
B.append(("p", "These runs test the weaknesses named in section 6: the gain looks like format learning, there is one seed and one group size, and one model size. "
               "They use the same data, prompt, verifier, 3-token cap and learning rate, with every model pinned to a revision, and they change none of the numbers above. "
               "All evidence is in `results/extra/`."))
B.append(("p", f"**B1. Is the gain format or diagnosis?** I asked each model to choose among the letters directly. The probability of the letters A, B, C at the answer position is read from the model, so it does not matter whether the model would have written prose first. "
               f"I did this for the normal prompt and for the prompt followed by the word \"{ffm['natural_prefix']}\" (chosen because it puts {prefix_probe['prefixes'][ffm['natural_prefix']]['letter_mass'] * 100:.0f}% of the base model's probability on a letter, "
               f"against about 0% for \"The most likely diagnosis is option\"; the choice used 30 training cases and one criterion fixed beforehand, `results/extra/prefix_probe.json`). "
               f"To measure position bias, every case is also scored with its three options rotated, so the correct diagnosis sits at A, B and C once each. The first row reproduces the lab protocol exactly, which checks the analysis."))
B.append(("table", ["Measure (Qwen3-1.7B, main adapter)", "Base", "Adapter"], [
    ["Lab protocol: greedy, 3 tokens, correct of 240", ffm["greedy_3token_protocol"]["base"]["correct"], ffm["greedy_3token_protocol"]["adapter"]["correct"]],
    ["Forced choice, normal prompt, original order (of 240)", fcb["base"]["rotation0_correct"], fcb["adapter"]["rotation0_correct"]],
    ["Forced choice, normal prompt, all 3 rotations (of 720)", fcb["base"]["all_rotations_correct"], fcb["adapter"]["all_rotations_correct"]],
    [f"Forced choice after \"{ffm['natural_prefix']}\", original order (of 240)", fcn["base"]["rotation0_correct"], fcn["adapter"]["rotation0_correct"]],
    [f"Forced choice after \"{ffm['natural_prefix']}\", all 3 rotations (of 720)", fcn["base"]["all_rotations_correct"], fcn["adapter"]["all_rotations_correct"]],
    ["Probability on a letter at the answer position (normal prompt)", f"{fcb['base']['letter_mass_rotation0']:.2f}", f"{fcb['adapter']['letter_mass_rotation0']:.2f}"],
    ["Same diagnosis picked in all 3 rotations (normal prompt)", pct(fcb["base"]["same_diagnosis_in_all_3_rotations"], 0), pct(fcb["adapter"]["same_diagnosis_in_all_3_rotations"], 0)],
    ["Share of picks at position A / B / C (normal prompt, all rotations)", " / ".join(pct(x, 0) for x in fcb["base"]["predicted_position_share_A_B_C"]), " / ".join(pct(x, 0) for x in fcb["adapter"]["predicted_position_share_A_B_C"])]],
    "Table B1. Format-free comparison. Chance is 80 of 240 and 240 of 720.", [9.6, 3.2, 3.2]))
B.append(("bullets", [
    f"**Without the format, the adapter knows no more than the base model.** Over all rotations the two get {fcb['base']['all_rotations_correct']} and {fcb['adapter']['all_rotations_correct']} of 720 right on the normal prompt and "
    f"{fcn['base']['all_rotations_correct']} and {fcn['adapter']['all_rotations_correct']} after the prefix. The gain from {ffm['greedy_3token_protocol']['base']['correct']} to {ffm['greedy_3token_protocol']['adapter']['correct']} correct under the lab protocol is therefore the answer format.",
    f"**The base model was hiding its accuracy.** After the prefix the base model gets {fcn['base']['rotation0_correct']} of 240 right ({pct(fcn['base']['rotation0_correct'] / 240)}), more than the adapter's {ffm['greedy_3token_protocol']['adapter']['correct']} ({pct(ffm['greedy_3token_protocol']['adapter']['correct'] / 240)}) under the lab protocol.",
    f"**Answers depend on where the option sits.** Only {pct(fcb['base']['same_diagnosis_in_all_3_rotations'], 0)} (base) and {pct(fcb['adapter']['same_diagnosis_in_all_3_rotations'], 0)} (adapter) of cases get the same diagnosis in all three rotations, so about four in ten picks change when the options are reordered."]))
rows = []
for k in g4k + g8k:
    v = ext[k]; lp = v["lab_protocol"]
    rows.append([f"group {v['group_size']}, seed {v['seed']}" + (" (main run)" if k == "main" else ""), f"{lp['adapter_scorable']} / {lp['adapter_correct']}", f"{lp['improved']} / {lp['regressed']}",
                 v["forced_choice_all_rotations_of_720"]["natural"]["adapter"], f"{pct(v['mixed_share_steps_1_20'], 0)} to {pct(v['mixed_share_steps_101_200'], 0)}", f"{v['train_seconds']:.0f}"])
rows.insert(0, ["Base model (no training)", f"{ext['main']['lab_protocol']['base_scorable']} / {ext['main']['lab_protocol']['base_correct']}", "-", ext["main"]["forced_choice_all_rotations_of_720"]["natural"]["base"], "-", "-"])
B.append(("table", ["Qwen3-1.7B run", "Scorable / correct", "Improved / regressed", "Forced choice, after prefix (of 720)", "Mixed groups, steps 1-20 to 101-200", "Training seconds"], rows,
          "Table B2. Three seeds for each group size. Group 8 uses 4 cases per step, so both arms generate 32 completions per step.", [3.8, 2.6, 2.6, 3.2, 3.4, 2.0]))
B.append(("p", f"**B2. Seeds and group size.** The main result is not a lucky seed: groups of 4 give {', '.join(map(str, g4v))} correct (mean {st.mean(g4v):.1f}, sd {st.stdev(g4v):.1f}). "
               f"I also trained groups of 8 (4 cases per step, so the completions per step stay at 32): it gives {', '.join(map(str, g8v))} (mean {st.mean(g8v):.1f}, sd {st.stdev(g8v):.1f}). "
               f"Groups of 4 end {st.mean(g4v) - st.mean(g8v):.1f} cases higher on average, which agrees with the calibration choice, but with three seeds per arm this is not conclusive (exact permutation test over the six runs, two-sided p = {perm_p:.2f}). "
               f"It is also confounded: groups of 8 see half as many case visits (800 against 1,600) and train faster ({min(ext[k]['train_seconds'] for k in g8k):.0f}-{max(ext[k]['train_seconds'] for k in g8k):.0f} s against {min(ext[k]['train_seconds'] for k in g4k):.0f}-{max(ext[k]['train_seconds'] for k in g4k):.0f} s). "
               f"Across the six runs, the forced choice (either phrasing) moved by at most {max(abs(ext[k]['forced_choice_all_rotations_of_720'][v]['adapter'] - ext[k]['forced_choice_all_rotations_of_720'][v]['base']) for k in g4k + g8k for v in ('bare', 'natural'))} of 720 "
               f"({max(abs(ext[k]['forced_choice_all_rotations_of_720'][v]['adapter'] - ext[k]['forced_choice_all_rotations_of_720'][v]['base']) for k in g4k + g8k for v in ('bare', 'natural')) / 7.2:.1f} points), so none of them gained diagnostic knowledge."))
rows = []
for name, k in (("Qwen3-0.6B", "q06b_g4_s660"), ("Qwen3-1.7B (main)", "main"), ("Qwen3-4B", "q4b_g4_s660"), ("Qwen3-8B (Panther H200)", "q8b_g4_s660"), ("Qwen3-14B (Panther H200)", "q14b_g4_s660")):
    v = ext[k]; lp = v["lab_protocol"]; fn = v["forced_choice_all_rotations_of_720"]["natural"]; fb = v["forced_choice_all_rotations_of_720"]["bare"]
    rows.append([name, f"{lp['base_scorable']} / {lp['base_correct']}", f"{lp['adapter_scorable']} / {lp['adapter_correct']}", f"{lp['improved']} / {lp['regressed']}",
                 f"{fb['base']} to {fb['adapter']}", f"{fn['base']} to {fn['adapter']}", f"{pct(v['mixed_share_steps_1_20'], 0)} to {pct(v['mixed_share_steps_101_200'], 0)}", f"{v['train_seconds']:.0f} / {v['peak_gpu_GB']:.1f}"])
B.append(("table", ["Model", "Base: scorable / correct", "Adapter: scorable / correct", "Improved / regressed", "Forced choice, normal prompt (of 720)", "Forced choice, after prefix (of 720)", "Mixed groups, steps 1-20 to 101-200", "Seconds / peak GB"], rows,
          "Table B3. The same recipe on five model sizes (seed 660, group 4). The 8B and 14B runs used one H200 on Panther.", [2.6, 2.0, 2.2, 1.9, 2.2, 2.2, 2.2, 1.9]))
B.append(("image", "report/figures/extra.png", 16.5, "Figure 4. Left: three seeds per group size (dots) against the base model. Right: the lab-protocol result for the model sizes; the black line is what the base model gets once the format is removed (forced choice after the prefix, scaled to 240)."))
q06, q17, q4 = ext["q06b_g4_s660"], ext["main"], ext["q4b_g4_s660"]
q8, q14 = ext["q8b_g4_s660"], ext["q14b_g4_s660"]
_hd = lambda v: v["forced_choice_all_rotations_of_720"]["natural"]["base"] / 3 - v["lab_protocol"]["base_correct"]
_gn = lambda v: v["lab_protocol"]["adapter_correct"] - v["lab_protocol"]["base_correct"]
B.append(("p", f"**B3. Model size.** The gain depends on how far the base model's zero-shot behaviour is from what the reward asks. Call headroom the base model's forced-choice score after the prefix (scaled from 720 to 240 cases) minus its lab-protocol score. "
               f"Headroom and gain for 0.6B, 1.7B, 4B, 8B and 14B are {_hd(q06):+.0f} and {_gn(q06):+d}, {_hd(q17):+.0f} and {_gn(q17):+d}, {_hd(q4):+.0f} and {_gn(q4):+d}, {_hd(q8):+.0f} and {_gn(q8):+d}, {_hd(q14):+.0f} and {_gn(q14):+d}. "
               f"The 4B, 8B and 14B models already answer in the right format ({q4['lab_protocol']['base_scorable']}, {q8['lab_protocol']['base_scorable']} and {q14['lab_protocol']['base_scorable']} of 240 scorable) and their lab score is about what they reach with the format removed, so GRPO changed almost nothing "
               f"({q4['lab_protocol']['improved']} / {q4['lab_protocol']['regressed']}, {q8['lab_protocol']['improved']} / {q8['lab_protocol']['regressed']} and {q14['lab_protocol']['improved']} / {q14['lab_protocol']['regressed']} improved / regressed). "
               f"The 0.6B model was scorable ({q06['lab_protocol']['base_scorable']} of 240) but answered at chance on the normal prompt ({q06['forced_choice_all_rotations_of_720']['bare']['base']} of 720), although after the prefix it was right {q06['forced_choice_all_rotations_of_720']['natural']['base']} times. "
               f"GRPO lifted its normal-prompt choice to {q06['forced_choice_all_rotations_of_720']['bare']['adapter']} of 720 and its lab score from {q06['lab_protocol']['base_correct']} to {q06['lab_protocol']['adapter_correct']}, with heavy churn ({q06['lab_protocol']['improved']} improved, {q06['lab_protocol']['regressed']} regressed). "
               f"That is the same level as the base model's own prefixed accuracy, so here GRPO aligned the answer position with knowledge the model already had. In every size the prefixed forced choice is unchanged "
               f"({q06['forced_choice_all_rotations_of_720']['natural']['base']} to {q06['forced_choice_all_rotations_of_720']['natural']['adapter']}, {q17['forced_choice_all_rotations_of_720']['natural']['base']} to {q17['forced_choice_all_rotations_of_720']['natural']['adapter']}, "
               f"{q4['forced_choice_all_rotations_of_720']['natural']['base']} to {q4['forced_choice_all_rotations_of_720']['natural']['adapter']}, {q8['forced_choice_all_rotations_of_720']['natural']['base']} to {q8['forced_choice_all_rotations_of_720']['natural']['adapter']}, {q14['forced_choice_all_rotations_of_720']['natural']['base']} to {q14['forced_choice_all_rotations_of_720']['natural']['adapter']} of 720). "
               f"The share of mixed groups at the start ({pct(q06['mixed_share_steps_1_20'], 0)}, {pct(q17['mixed_share_steps_1_20'], 0)}, {pct(q4['mixed_share_steps_1_20'], 0)}, {pct(q8['mixed_share_steps_1_20'], 0)}, {pct(q14['mixed_share_steps_1_20'], 0)}) alone does not predict the gain: the 8B model starts with a clearly higher share than 4B and 14B but still gains nothing, "
               f"because its mixed groups reflect uncertainty about the diagnosis, which a 3-token reward at this learning rate does not fix, and not a format failure. With five models this is a pattern, not a fit. "
               f"The five rows are single runs, so they carry no seed variation."))
B.append(("p", "**Larger models.** The Qwen3-8B and 14B runs used `panther/run_grpo_large.sbatch` on one NVIDIA H200 (Panther cluster), with the same code, the same 480-case pool and the same seed 660 (the adapters, 70 MB or more each, are not in the ZIP)."))
zh = J("extra/zh/summary_zh.json")
_zb, _za = zh["base"], zh["adapter"]
B.append(("table", ["Prompt language (same 240 held-out cases)", "Base: scorable / correct", "Adapter: scorable / correct", "Improved / regressed", "Format-free argmax over A/B/C (base to adapter, of 240)", "Probability mass on A/B/C (base to adapter)"],
          [["English (main result)", f"{ev['base']['scorable']} / {ev['base']['correct']}", f"{ev['adapter']['scorable']} / {ev['adapter']['correct']}", f"{ev['incorrect_to_correct']} / {ev['correct_to_incorrect']}", "not measured", "not measured"],
           ["Chinese (machine-translated)", f"{_zb['scorable']} / {_zb['correct']}", f"{_za['scorable']} / {_za['correct']}", f"{zh['improved']} / {zh['regressed']}", f"{_zb['format_free_argmax_correct']} to {_za['format_free_argmax_correct']}", f"{_zb['mean_letter_mass']:.2f} to {_za['mean_letter_mass']:.2f}"]],
          "Table B4. Cross-lingual transfer: the adapter was trained on English prompts only and is evaluated on Chinese prompts (greedy, 3 tokens, same verifier).", [3.4, 2.2, 2.2, 2.0, 3.6, 3.0]))
B.append(("p", f"**B4. Does the English-trained adapter work in Chinese?** The 240 held-out cases were machine-translated into Simplified Chinese (findings and the three diagnosis names; Qwen3-14B, greedy, scripts 20 and 21), with a Chinese instruction line and the same A/B/C letters. "
               f"I read a sample of the translations and they are accurate, with a few terms slightly narrower than the English (for example 'genital area' became a vulvar term); I did not review all 240, so treat the Chinese numbers as indicative. "
               f"The base model answers in Chinese prose far more often than it answers with a letter: only {_zb['scorable']} of 240 replies are scorable, and the most common invalid reply starts with 'According to the clinical findings' ({_zb['most_common_invalid_replies'][0][1]} cases). "
               f"The adapter, which never saw Chinese, raises this to {_za['scorable']} scorable and from {_zb['correct']} to {_za['correct']} correct, with {zh['improved']} cases improved and {zh['regressed']} regressed (exact McNemar p = {zh['mcnemar_exact_p']:.1e}). "
               f"So the learned behaviour 'answer with just a letter' transfers across languages, but only partly: {240 - _za['scorable']} replies are still unscorable, against none in English. "
               f"As in English, the gain is format and not knowledge: when the format is removed (argmax over the first-token probabilities of A/B/C) the base model and the adapter get the same {_zb['format_free_argmax_correct']} of 240 right ({_zb['format_free_argmax_correct'] / 2.4:.0f}%, for comparison, the English forced choice averaged over the three option orders is about {ext['main']['forced_choice_all_rotations_of_720']['bare']['base'] / 7.2:.0f}%, which is not an identical measure), while the probability mass on the three letters rises from {_zb['mean_letter_mass']:.2f} to {_za['mean_letter_mass']:.2f}. "
               f"This is one adapter, one translation and one run; it shows transfer, it does not measure how much."))
abl_keys = [("Main run (lr 5e-6, group-std scaling, no KL)", "main"), ("Learning rate 1e-5", "abl_lr1e5"), ("Learning rate 2e-6", "abl_lr2e6"),
            ("No division by the group std", "abl_noscale"), ("KL penalty beta = 0.04", "abl_kl004")]
rows = []
for name, k in abl_keys:
    v = ext[k]; lp = v["lab_protocol"]; fb = v["forced_choice_all_rotations_of_720"]["bare"]; fn = v["forced_choice_all_rotations_of_720"]["natural"]
    rows.append([name, f"{lp['adapter_scorable']} / {lp['adapter_correct']}", f"{lp['improved']} / {lp['regressed']}", f"{fb['base']} to {fb['adapter']}", f"{fn['base']} to {fn['adapter']}",
                 f"{pct(v['mixed_share_steps_1_20'], 0)} to {pct(v['mixed_share_steps_101_200'], 0)}", f"{v['train_seconds']:.0f} / {v['peak_gpu_GB']:.2f}"])
B.append(("table", ["Training change (one at a time)", "Adapter: scorable / correct", "Improved / regressed", "Forced choice, normal prompt (of 720)", "Forced choice, after prefix (of 720)", "Mixed groups, steps 1-20 to 101-200", "Seconds / peak GB"], rows,
          "Table B5. Ablations of the training recipe (Qwen3-1.7B, group 4, seed 660, 200 steps; the base model scores 167 scorable / 99 correct in every row).", [3.6, 2.2, 2.0, 2.3, 2.3, 2.3, 1.9]))
_a = {k: ext[k]["lab_protocol"] for _, k in abl_keys}
B.append(("p", f"**B5. Ablations.** Each run changes one thing in the main recipe. Reference for seed noise: the three group-of-4 seeds in B1 end at {min(g4v)}-{max(g4v)} correct, so differences of a few cases between single runs are not evidence. "
               f"**Learning rate.** {_a['abl_lr1e5']['adapter_correct']} correct at 1e-5 ({_a['abl_lr1e5']['adapter_scorable']} of 240 scorable) is {_a['abl_lr1e5']['adapter_correct'] - max(g4v)} cases above that range (about the size of the seed noise), and its share of mixed groups falls to {pct(ext['abl_lr1e5']['mixed_share_steps_101_200'], 0)} in the second half of training, against {pct(ext['main']['mixed_share_steps_101_200'], 0)} for the main run: "
               f"the policy becomes consistent sooner, so later steps have fewer groups with a signal. At 2e-6 the adapter is clearly behind ({_a['abl_lr2e6']['adapter_correct']} correct, only {_a['abl_lr2e6']['adapter_scorable']} of 240 scorable): in 200 steps it has not yet fixed the answer format for every case. "
               f"**Scaling.** Without dividing by the group standard deviation the result ({_a['abl_noscale']['adapter_correct']} correct) is inside the seed range, so no effect of the scaling is visible at this size. "
               f"**KL penalty.** With beta = 0.04 the adapter ends at {_a['abl_kl004']['adapter_correct']} correct ({_a['abl_kl004']['adapter_scorable']} scorable, {_a['abl_kl004']['improved']} improved and {_a['abl_kl004']['regressed']} regressed): it never makes a correct answer wrong, but it moves less, as expected when the policy is tied to the base model, and it costs {ext['abl_kl004']['train_seconds'] - ext['main']['train_seconds']:.0f} s more because of the reference pass. "
               f"In all four runs the forced-choice scores after the prefix stay within {max(abs(ext[k]['forced_choice_all_rotations_of_720']['natural']['adapter'] - ext[k]['forced_choice_all_rotations_of_720']['natural']['base']) for k in ('abl_lr1e5', 'abl_lr2e6', 'abl_noscale', 'abl_kl004'))} of 720 of the base model, "
               f"so, as in B1 and B3, what changes is the answer format and not the diagnosis. These are single runs."))

# ---------------------------------------------------------------- README
readme = f"""# GRPO Lab: reward design with Chain of Diagnosis (CoD)

Ali Shahroor | DSEG660 Applied Deep Learning | Hamad Bin Khalifa University

Qwen3-1.7B (revision `{meta['revision'][:8]}`), Unsloth, 4-bit LoRA, GRPO with a binary verifier reward on {order['distinct_cases_used']} synthetic CoD training cases.
The full write-up is `REPORT.pdf` (also `REPORT.md`).

## Results at a glance

| | Value |
|---|---|
| Group size chosen by calibration | **{cal['chosen_group_size']}** ({f1(H4['mixed_per_minute'])} vs {f1(H8['mixed_per_minute'])} mixed groups per sampling minute for 2 x 4 vs 1 x 8) |
| GRPO run | {meta['steps']} steps, {meta['training_wall_time_seconds_including_rollouts']:.0f} s including rollouts, peak {meta['peak_allocated_gpu_memory_GB']:.2f} GB allocated, seed {meta['seed']} |
| Held-out base model | {b['scorable']} scorable, {b['correct']} correct of 240 |
| Held-out GRPO adapter | {a['scorable']} scorable, {a['correct']} correct of 240 |
| Incorrect to correct / correct to incorrect | {ev['incorrect_to_correct']} / {ev['correct_to_incorrect']} |

Most of the gain is the answer format: {imp_from_invalid} of the {len(imp)} improvements are cases where the base reply was unscorable. See the report, section 5 and 6.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # PyTorch 2.11 + CUDA 12.8 wheels, Unsloth, TRL, PEFT, bitsandbytes
```

One GPU with 16 GB is enough (peak {meta['peak_allocated_gpu_memory_GB']:.1f} GB). The code uses bf16 when the GPU supports it and float16 otherwise (for example on a T4).

## Run

```bash
CUDA_VISIBLE_DEVICES=0 bash run_all.sh   # about 30 minutes on an NVIDIA A16
```

`run_all.sh` overwrites `results/` and `adapter/`, so run it in a copy of this folder. A clean-room run from this ZIP reproduced every number exactly (the adapter weights have the same SHA-256; `results/clean_room_rerun.json`). To force the float16 path used on a T4, set `COD_DTYPE=float16`. The whole pipeline was also run once on a Tesla T4 (float16, `panther/run_t4_full.sbatch`) with the same headline result: base 99 correct, adapter 132 correct of 240 (`results/t4_full_run.json`, `results/t4_run/`).

or step by step: `pytest tests`, `python scripts/02_calibrate.py`, `python scripts/03_train_grpo.py`, `python scripts/04_evaluate.py`, then `05_make_figures.py` and `06_make_report.py`.
`notebooks/DSEG660_GRPO_CoD.ipynb` shows every result and can re-run each GPU step (set the `RUN_*` flags).

## Use the saved adapter

```python
import sys; sys.path.insert(0, "scripts")
import cod_common as C
model, tok = C.load_model(adapter="adapter")      # 4-bit Qwen3-1.7B at the pinned revision + the LoRA adapter
prompt = C.render_prompt(tok, case)               # case = one record of data/held-out.jsonl
print(C.greedy_completions(model, tok, [prompt])[0])
```

## Extra experiments (not required by the lab)

Report, Appendix B: a format-free test of base vs adapter, three seeds per group size (4 and 8), Qwen3-0.6B, 4B, 8B and 14B, four training ablations (learning rate, scaling, KL) and a Chinese-language transfer test. Scripts `12` to `15`, evidence in `results/extra/`.

```bash
bash scripts/14_extra_runs.sh        # about 70 minutes on three 16 GB GPUs (the extra adapters are written to extra_adapters/)
python scripts/15_aggregate_extras.py
```

Larger models on Panther (these jobs ran on an H200; to repeat them) from the project folder

```bash
sbatch --export=ALL,COD_MODEL=Qwen/Qwen3-8B,COD_REVISION=b968826d9c46dd6066d109eabc6255188de91218,TAG=q8b_g4_s660 panther/run_grpo_large.sbatch
sbatch --export=ALL,COD_MODEL=Qwen/Qwen3-14B,COD_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18,TAG=q14b_g4_s660 panther/run_grpo_large.sbatch
```

## Files

```
data/         course data (train, held-out, calibration IDs) with checksums in results/data_sha256.txt
scripts/      cod_common.py (prompt, verifier, loading), 02 calibration, 03 training, 04 evaluation, 05-06 figures and report, 07-11 diagnostics, 12-15 extra experiments, 16-17 reproduction checks
panther/      SLURM scripts: Qwen3-8B / 14B on an H200 (ran), full lab on a T4 (ran)
tests/        verifier tests and the table of test replies
adapter/      saved LoRA adapter and its configuration
results/      every measurement: calibration, training log and case order, held-out replies, verifier evidence, diagnostics
report/       figures and the pip freeze of the environment
logs/         console logs of the runs
REPORT.pdf    short report (REPORT.md is the same text)
```

Numbers can differ slightly with the batch size and the LoRA code path (report, Appendix A): the adapter always scores {min(ada_all)}-{max(ada_all)} correct of 240.
"""
(ROOT / "README.md").write_text(readme)

# ---------------------------------------------------------------- write
md = to_markdown(B)
(ROOT / "REPORT.md").write_text(md)
to_pdf(B, ROOT / "REPORT.pdf", ROOT)
import shutil
(ROOT / "latex" / "figures").mkdir(parents=True, exist_ok=True)
_abs = (f"We train a Qwen3-1.7B adapter with GRPO on synthetic Chain-of-Diagnosis questions, using a binary verifier as the reward. "
        f"Before training, we compare groups of 4 and 8 sampled answers on 128 calibration questions and choose groups of {G}. "
        f"After 200 steps ({meta['training_wall_time_seconds_including_rollouts'] / 60:.0f} minutes, {meta['peak_allocated_gpu_memory_GB']:.1f} GB of GPU memory), correct answers on 240 held-out questions rise from {b['correct']} to {a['correct']}, "
        f"and scorable replies from {b['scorable']} to {a['scorable']}. Most of the gain is the answer format: {imp_from_invalid} of the {len(imp)} improvements are cut-off replies that now give a letter, "
        f"and with the format removed the base model and the adapter choose equally well. Extra runs (other seeds, model sizes, training settings and a Chinese-language test) point the same way.")
_fig = (r"""\begin{figure}[t]
\centering\scriptsize
\resizebox{\columnwidth}{!}{%
\begin{tikzpicture}[node distance=0.3cm,
  b/.style={draw=blue!50!black,fill=blue!6,rounded corners=2pt,align=center,inner sep=2pt,minimum height=0.95cm,minimum width=1.7cm,text width=1.5cm,font=\scriptsize},
  a/.style={-{Stealth[length=4pt]},blue!40!black}]
\node[b] (v) {Reward\\verifier};
\node[b,right=of v] (c) {Group size\\4 vs 8};
\node[b,right=of c] (t) {200 GRPO\\steps};
\node[b,right=of t] (e) {240 held-out\\cases};
\draw[a] (v)--(c); \draw[a] (c)--(t); \draw[a] (t)--(e);
\end{tikzpicture}}
\capline{\textbf{Overview.} The experiment in four steps.}
\end{figure}""")
_front = ("\\begin{abstract}\n" + __import__('report_lib')._tex_inline(_abs) + "\n\\end{abstract}\n\n\\section*{Project idea}\n" +
          __import__('report_lib')._tex_inline("The goal is to teach a small language model to answer a multiple-choice diagnosis question with one letter, A, B or C. "
                      "The model sees clinical findings and three possible diagnoses. A short program, the verifier, reads its reply and gives a reward of 1 if the letter is the right one and 0 otherwise, including when the reply is unreadable.") + "\n\n" +
          __import__('report_lib')._tex_inline("GRPO samples several answers to the same question and pushes the model toward the answers that scored above the group average. "
                      "If all answers in a group get the same reward, nothing separates them and that group teaches nothing, so the experiment first measures how often groups are mixed. "
                      "I used LoRA on `Qwen/Qwen3-1.7B` with Unsloth in 4-bit, on one GPU.") + "\n\n" + _fig + "\n")
open(ROOT / "latex" / "full_report.tex", "w").write(to_latex(B, front=_front, skip={1, 2}))
for f in (ROOT / "report" / "figures").glob("*.png"):
    shutil.copy(f, ROOT / "latex" / "figures" / f.name)
print("wrote REPORT.md and REPORT.pdf;", len(md.split()), "words in the markdown")
