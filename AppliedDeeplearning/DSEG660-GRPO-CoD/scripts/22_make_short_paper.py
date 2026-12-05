"""Short ACL two-column paper (latex/main.tex), written from the saved results so every number matches the report.
The long version is latex/full_report.tex (scripts/06). Usage: python scripts/22_make_short_paper.py"""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from report_lib import _tex_inline as T
R = ROOT / "results"
J = lambda *p: json.load(open(R.joinpath(*p)))
L = lambda *p: [json.loads(l) for l in open(R.joinpath(*p))]
cal, meta, ev, ext, zh, t4 = J("calibration.json"), J("train_meta.json"), J("heldout_summary.json"), J("extra", "summary.json"), J("extra", "zh", "summary_zh.json"), J("t4_full_run.json")
H4, H8 = cal["headline"]["4x2"], cal["headline"]["8x1"]
G = meta["group_size"]; b, a = ev["base"], ev["adapter"]
base_rows, ada_rows = L("heldout_base.jsonl"), L("heldout_adapter.jsonl")
held = [json.loads(l) for l in open(ROOT / "data" / "held-out.jsonl")]
imp = [i for i in range(240) if base_rows[i]["reward"] == 0 and ada_rows[i]["reward"] == 1]
scor = [i for i in range(240) if base_rows[i]['status'] == 'ok']
base_on_scor = sum(int(base_rows[i]['reward']) for i in scor); ada_on_scor = sum(int(ada_rows[i]['reward']) for i in scor)
imp_inv = sum(1 for i in imp if base_rows[i]["status"] != "ok")
ei = next(i for i in imp if base_rows[i]["status"] != "ok"); ec = held[ei]
pc = lambda x, d=1: f"{100 * x:.{d}f}\\%"
n_pytest = int(re.search(r"(\d+) passed", (R / "verifier_pytest_output.txt").read_text()).group(1))
vt = J("verifier_tests.json"); n_vt = len(vt) if isinstance(vt, list) else len(vt.get("rows", vt))
# tie statistics of the pretrained model on the 480-case pool
sub_b = J("calibration.json")["headline"]["4x2"]  # headline calibration groups (128 cases x 2 groups of 4)
lp = lambda k: ext[k]["lab_protocol"]
g4v = [ext[k]["lab_protocol"]["adapter_correct"] for k in ("main", "g4_s661", "g4_s662")]
fc = lambda k, v: ext[k]["forced_choice_all_rotations_of_720"][v]

def fig(name, cap):
    return ("\\begin{figure*}[t]\n\\centering\n\\includegraphics[width=0.92\\textwidth]{figures/" + name + ".png}\n"
            "\\capline{" + cap + "}\n\\end{figure*}\n")

tex = r"""\documentclass[11pt]{article}
\usepackage[final]{acl}
\usepackage{times}
\usepackage{latexsym}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{microtype}
\usepackage{inconsolata}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage{hyperref}
\setlist{nosep,leftmargin=1.2em}
\hypersetup{colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!65!black,citecolor=blue!55!black}
\newcommand{\capline}[1]{\par\vspace{3pt}{\small #1}\par}
\newcommand{\best}[1]{\textbf{#1}}
\newcommand{\blk}[1]{\multicolumn{4}{@{}l}{\small\textit{#1}}\\[1pt]}
\renewcommand{\arraystretch}{1.18}

\title{Reward Design for GRPO: Training Qwen3-1.7B\\on Chain-of-Diagnosis Questions}
\author{Ali Shahroor \\
  College of Science and Engineering, Hamad Bin Khalifa University \\
  DSEG660 Applied Deep Learning}

\begin{document}
\maketitle

\begin{abstract}
""" + T(f"This project trains a small language model to answer a diagnosis question with a single letter, A, B or C. A short verifier gives a reward of 1 for the right letter and 0 for anything else, and GRPO updates a Qwen3-1.7B LoRA adapter from groups of sampled answers. "
        f"Before training, I measure how often a group of answers is mixed (some right, some wrong) with 4 and with 8 samples, and choose groups of {G}. After 200 steps, correct answers on 240 held-out questions rise from {b['correct']} to {a['correct']}, and readable replies from {b['scorable']} to {a['scorable']}. "
        f"Most of the gain is the answer format: {imp_inv} of the {len(imp)} improved cases were replies that used to be cut off. With the format removed, the base model and the adapter choose equally well.") + r"""
\end{abstract}

\section{Task and Code}
""" + T("Each question lists clinical findings and three possible diagnoses. The model must reply with one letter. The data is a fixed split: a 480-question training pool, 128 questions for rollout calibration, and 240 held-out questions. "
        "I used `Qwen/Qwen3-1.7B` @@qwen3@@ in non-thinking mode with Unsloth, a 4-bit base and a LoRA adapter @@hu2022lora@@ (rank 16), trained with GRPO @@shao2024deepseekmath@@ through TRL, on one GPU.") + r"""

\begin{itemize}
\item \href{https://github.com/AliShahroor/HBKU-Assignment/tree/main/AppliedDeeplearning/DSEG660-GRPO-CoD}{\textbf{Code, report and results}} -- notebook, scripts, tests, saved results.
\end{itemize}

\section{Reward Verifier}
""" + T(f"The verifier looks for one standalone letter A, B or C in the reply. One clear choice that matches the reference scores 1. An empty reply, prose without a letter, or two different letters (such as \u201cA or B\u201d) scores 0 and counts as incorrect. "
        f"The English article \u201cA\u201d at the start of a sentence is not a choice. I wrote {n_vt} test replies in the four required groups (correct, incorrect, malformed, ambiguous) and {n_pytest} checks; all pass. "
        "When I broke the parser on purpose, 11 and 3 tests failed, so the tests do detect mistakes.") + r"""

\section{Choosing the Group Size}
""" + T("GRPO learns from differences inside a group. If all answers get the same reward, the group has no signal. I drew 1,024 answers from the pretrained model on the same 128 calibration questions in each setting, with a 3-token cap and the same prompt and temperature.") + r"""

\begin{table}[t]
\centering\small
\begin{tabular}{@{}lrr@{}}
\toprule
\textbf{Measure} & \textbf{2 groups of 4} & \textbf{1 group of 8} \\
\midrule
Scorable answers & """ + f"{pc(H4['scorable_rate'])} & {pc(H8['scorable_rate'])}" + r""" \\
Mixed groups & """ + f"{H4['mixed_groups']} of {H4['groups']} ({pc(H4['mixed_pct'])}) & {H8['mixed_groups']} of {H8['groups']} ({pc(H8['mixed_pct'])})" + r""" \\
Mixed groups per minute & """ + f"\\best{{{H4['mixed_per_minute']:.1f}}} & {H8['mixed_per_minute']:.1f}" + r""" \\
\bottomrule
\end{tabular}
\capline{\textbf{Table 1.} Calibration on the pretrained model (1,024 answers per setting). Bold: the better rate.}
\end{table}

""" + T(f"Groups of 4 gave more mixed groups per minute, and five repeated draws with other seeds agreed with the headline draw under a decision rule that I wrote before the run. I chose groups of {G} (8 questions \u00d7 4 answers per step).") + "\n\n" + fig("calibration", "\\textbf{Figure 1.} Calibration. Bars: headline run. Dots: the five replicates. Dark bar: the chosen setting.") + r"""
\section{Training}
""" + T(f"One run of 200 GRPO steps, seed {meta['seed']}, learning rate 5e-6, no KL term, three-token completions, 32 answers per step. Each epoch is a seeded permutation of the 480 training questions, so every question is visited about three times; the exact order is saved. "
        f"Training took {meta['training_wall_time_seconds_including_rollouts']:.0f} s including rollouts and peaked at {meta['peak_allocated_gpu_memory_GB']:.2f} GB of GPU memory on an NVIDIA A16. "
        f"The same pipeline also ran on a Tesla T4 in float16 with the same headline ({t4['t4_float16']['base'][1]} to {t4['t4_float16']['adapter'][1]} correct).") + "\n\n" + fig("training", "\\textbf{Figure 2.} Training curves (grey: each step; colour: average of the last 10 steps).") + r"""
\section{Held-Out Results}
\begin{table}[t]
\centering\small
\begin{tabular}{@{}lrrr@{}}
\toprule
\textbf{Measure (of 240)} & \textbf{Base} & \textbf{Adapter} & \textbf{Change} \\
\midrule
Scorable replies & """ + f"{b['scorable']} & {a['scorable']} & +{a['scorable'] - b['scorable']}" + r""" \\
Correct replies & """ + f"{b['correct']} & \\best{{{a['correct']}}} & +{a['correct'] - b['correct']}" + r""" \\
Accuracy & """ + f"{pc(ev['accuracy_base'])} & \\best{{{pc(ev['accuracy_adapter'])}}} & +{100 * (ev['accuracy_adapter'] - ev['accuracy_base']):.1f} pts" + r""" \\
\midrule
Wrong $\to$ right & & & """ + f"{ev['incorrect_to_correct']}" + r""" \\
Right $\to$ wrong & & & """ + f"{ev['correct_to_incorrect']}" + r""" \\
\bottomrule
\end{tabular}
\capline{\textbf{Table 2.} Base model and adapter on the same 240 held-out questions (same prompts, greedy decoding, same verifier).}
\end{table}

""" + T(f"The adapter gains {ev['incorrect_to_correct'] - ev['correct_to_incorrect']} net correct answers (exact McNemar test, p < 1e-7). "
        f"The reason is mostly format. The base model often starts a sentence (\u201cThe most likely\u201d) that the cap cuts off, which scores 0. {imp_inv} of the {len(imp)} improvements are such cases, and on the {len(scor)} questions the base model already answered, correct answers moved only from {base_on_scor} to {ada_on_scor}.") + r"""

\paragraph{Example.} """ + T(f"For case `{ec['case_id']}` (findings: {'; '.join(ec['findings'])}; reference {ec['answer']}, {ec['target']}), the base model replied \u201c{base_rows[ei]['completion']}\u201d (reward 0) and the adapter replied \u201c{ada_rows[ei]['completion'].split('.')[0]}\u201d (reward 1).") + "\n\n" + fig("heldout", "\\textbf{Figure 3.} Held-out comparison.") + r"""
\section{Why Tied Rewards Teach Nothing}
""" + T(f"GRPO subtracts the group's mean reward from each answer (and divides by the group's spread). If all answers in a group get 0, or all get 1, every answer equals the mean, the relative reward is 0 for each, and that group adds nothing to the update. "
        f"For the pretrained model only {pc(H4['mixed_pct'], 0)} of calibration groups were mixed; {pc(H4['all_zero_groups'] / H4['groups'], 0)} were all-zero and {pc(H4['all_correct_groups'] / H4['groups'], 0)} all-correct. "
        f"The mixed groups came mostly from format: the same prompt sometimes gave a letter and sometimes a cut-off sentence, so the first thing GRPO could learn was to give a letter. After training the groups become more uniform, so less signal remains.") + r"""

\section{Extra Experiments}
""" + T(f"Seeds: three seeds with groups of 4 end at {min(g4v)}\u2013{max(g4v)} correct, so the main run is not a lucky seed. Format-free test: when I remove the format and let the model pick among A, B, C in all three option orders, the base model and the adapter score {fc('main', 'natural')['base']} and {fc('main', 'natural')['adapter']} of 720, so the adapter did not learn diagnosis. "
        f"Larger models already answer cleanly, so training changes little. Changing the learning rate or the reward scaling stays within noise, a lower rate or a KL penalty learns less (Table 3). "
        f"Trained on English only, the adapter also lifts a machine-translated Chinese version of the test, but both models get {zh['base']['format_free_argmax_correct']} of 240 when the format is removed.") + r"""

\begin{table}[t]
\centering\small
\begin{tabular}{@{}lrrr@{}}
\toprule
\textbf{Run} & \textbf{Base} & \textbf{Adapter} & \textbf{Change} \\
\midrule
\blk{Model size (same recipe)}
""" + "".join(f"\\hspace{{0.6em}}Qwen3-{n} & {lp(k)['base_correct']} & {lp(k)['adapter_correct']} & {(lp(k)['adapter_correct'] - lp(k)['base_correct']) or 0:+d} \\\\\n" for n, k in (("0.6B", "q06b_g4_s660"), ("1.7B (main)", "main"), ("4B", "q4b_g4_s660"), ("8B", "q8b_g4_s660"), ("14B", "q14b_g4_s660"))) + r"""\midrule
\blk{Training change (Qwen3-1.7B)}
""" + "".join(f"\\hspace{{0.6em}}{n} & {lp(k)['base_correct']} & {lp(k)['adapter_correct']} & {(lp(k)['adapter_correct'] - lp(k)['base_correct']) or 0:+d} \\\\\n" for n, k in (("Learning rate 1e-5", "abl_lr1e5"), ("Learning rate 2e-6", "abl_lr2e6"), ("No std scaling", "abl_noscale"), ("KL penalty 0.04", "abl_kl004"))) + r"""\midrule
\blk{Chinese prompts (Qwen3-1.7B)}
\hspace{0.6em}Translated test & """ + f"{zh['base']['correct']} & {zh['adapter']['correct']} & {zh['adapter']['correct'] - zh['base']['correct']:+d}" + r""" \\
\bottomrule
\end{tabular}
\capline{\textbf{Table 3.} Extra runs, correct answers of 240 (one run each).}
\end{table}

""" + fig("extra", "\\textbf{Figure 4.} Left: three seeds per group size (dots) against the base model. Right: results by model size; the black line is what the base model gets once the format is removed.") + r"""
\section{Limitation and Follow-Up}
""" + T("The main limitation is that the reward cannot tell a wrong diagnosis from a wrong format, so the training mostly fixes the format and this says little about medical reasoning. "
        "A follow-up is to train and test with the format already fixed (for example with the answer prefilled), and to check whether a reward on the chosen diagnosis, with more than three tokens of reasoning allowed, improves held-out accuracy beyond the format-free level. "
        "The results come from single runs and a machine-translated Chinese test.") + r"""

\bibliography{references}
\bibliographystyle{acl_natbib}
\end{document}
"""
tex = tex.replace("\\textbackslash{}\\%", "\\%").replace("& +0 \\\\", "& 0 \\\\")
tex = re.sub(r"@@(\w+)@@", lambda m: "\\citep{" + m.group(1) + "}", tex)
(ROOT / "latex" / "main.tex").write_text(tex)
print("wrote latex/main.tex", len(tex.split()), "words")
