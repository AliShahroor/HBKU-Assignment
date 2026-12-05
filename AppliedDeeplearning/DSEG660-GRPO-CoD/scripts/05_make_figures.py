"""Figures for the report (PNG for the Markdown report, PDF for the PDF report).

Usage: python scripts/05_make_figures.py [--only calibration|training|heldout]
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, BLUE_L, GRAY, ORANGE = "#2a78d6", "#9cc3ef", "#b9b8b3", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def calibration():
    cal = json.load(open(RES / "calibration.json"))
    names = ["4x2", "8x1"]
    labels = ["2 groups of 4\nper case", "1 group of 8\nper case"]
    panels = [("scorable_rate", "Scorable answers (%)", 100, "{:.1f}"),
              ("mixed_pct", "Mixed groups (% of groups)", 100, "{:.1f}"),
              ("mixed_per_minute", "Mixed groups per sampling minute", 1, "{:.1f}")]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        for i, n in enumerate(names):
            head = cal["headline"][n][key] * scale
            reps = [r["settings"][n][key] * scale for r in cal["replicates"]]
            ax.bar(i, head, width=0.55, color=BLUE if n == cal["chosen_setting"] else BLUE_L, edgecolor=SURF, linewidth=2)
            ax.scatter([i + (j - (len(reps) - 1) / 2) * 0.06 for j in range(len(reps))], reps, s=14, color=INK2, zorder=3)
            ax.text(i, head / 2, fmt.format(head), ha="center", va="center", color="white" if n == cal["chosen_setting"] else INK,
                    fontweight="bold", fontsize=10)
        ax.set_xticks(range(2), labels, fontsize=8.5); ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_ylim(0, max(ax.get_ylim()[1], 1) * 1.05)
    axes[0].set_ylim(0, 100)
    fig.text(0.01, -0.04, "Bars: headline run (seed 660). Dots: the five replicate runs (seeds 660-664). Dark bar: the chosen setting.",
             fontsize=8, color=INK2)
    fig.tight_layout(); save(fig, "calibration")


def training():
    meta = json.load(open(RES / "train_meta.json"))
    steps = [json.loads(l) for l in open(RES / "grpo_train_steps.jsonl")]
    x = np.arange(1, len(steps) + 1)
    reward = np.array([s["mean_reward"] for s in steps])
    mixed = np.array([s["mixed_groups"] / s["groups"] for s in steps])
    scor = np.array([s["scorable_rate"] for s in steps])

    def smooth(v, w=10):                      # trailing average over the last (up to) 10 steps
        return np.array([v[max(0, i - w + 1):i + 1].mean() for i in range(len(v))])

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    for ax, v, title, col in ((axes[0], reward, "Mean reward per step", BLUE),
                              (axes[1], scor, "Scorable answers per step", BLUE),
                              (axes[2], mixed, "Mixed groups per step (share of 8)", ORANGE)):
        ax.plot(x, v, color=GRAY, lw=0.8, label="each step")
        ax.plot(x, smooth(v), color=col, lw=2, label="average of last 10 steps")
        ax.set_title(title, fontsize=9.5, loc="left", color=INK); ax.set_xlabel("GRPO step")
        ax.set_ylim(0, 1.02); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); save(fig, "training")


def heldout():
    s = json.load(open(RES / "heldout_summary.json"))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    cats = ["Scorable answers", "Correct answers"]
    base = [s["base"]["scorable"], s["base"]["correct"]]; ada = [s["adapter"]["scorable"], s["adapter"]["correct"]]
    xs = np.arange(2); w = 0.36
    ax.bar(xs - w / 2, base, w, color=GRAY, edgecolor=SURF, linewidth=2, label="base model")
    ax.bar(xs + w / 2, ada, w, color=BLUE, edgecolor=SURF, linewidth=2, label="with GRPO adapter")
    for i in range(2):
        ax.text(xs[i] - w / 2, base[i] / 2, str(base[i]), ha="center", va="center", fontweight="bold", color=INK)
        ax.text(xs[i] + w / 2, ada[i] / 2, str(ada[i]), ha="center", va="center", fontweight="bold", color="white")
    ax.set_xticks(xs, cats); ax.set_ylim(0, 240); ax.set_ylabel("of 240 held-out cases")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(fontsize=8, loc="upper right", ncol=1)
    ax = axes[1]
    parts = [("correct both", s["correct_both"], BLUE_L), ("incorrect to correct", s["incorrect_to_correct"], BLUE),
             ("correct to incorrect", s["correct_to_incorrect"], ORANGE), ("incorrect both", s["incorrect_both"], GRAY)]
    left = 0
    for name, v, col in parts:
        ax.barh(0, v, left=left, color=col, edgecolor=SURF, linewidth=2)
        if v >= 12:
            ax.text(left + v / 2, 0, str(v), ha="center", va="center", fontweight="bold", color=INK if col in (BLUE_L, GRAY) else "white")
        left += v
    ax.set_xlim(0, 240); ax.set_yticks([]); ax.set_xlabel("held-out cases (n = 240)"); ax.spines["left"].set_visible(False)
    ax.set_title("What happened to each case", fontsize=9.5, loc="left", color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
    ax.legend(handles, [f"{n} ({v})" for n, v, _ in parts], fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=2)
    fig.tight_layout(); save(fig, "heldout")


def extra():
    s = json.load(open(RES / "extra" / "summary.json"))
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    arms = [("group 4\n8 cases per step", ["main", "g4_s661", "g4_s662"], BLUE), ("group 8\n4 cases per step", ["g8_s660", "g8_s661", "g8_s662"], BLUE_L)]
    for i, (lab, keys, col) in enumerate(arms):
        vals = [s[k]["lab_protocol"]["adapter_correct"] for k in keys]
        ax.bar(i, np.mean(vals), width=0.55, color=col, edgecolor=SURF, linewidth=2)
        ax.scatter(i + np.array([-0.08, 0, 0.08]), vals, s=18, color=INK2, zorder=3)
        ax.text(i, 8, f"mean {np.mean(vals):.1f}", ha="center", va="bottom", fontweight="bold", color="white" if col == BLUE else INK, fontsize=9.5)
    base = s["main"]["lab_protocol"]["base_correct"]
    ax.axhline(base, color=INK, lw=1.1, ls=(0, (4, 2)))
    ax.text(1.42, base + 2, f"base model {base}", ha="right", fontsize=8.5, color=INK)
    ax.set_xticks(range(2), [a[0] for a in arms], fontsize=8.5); ax.set_ylim(0, 150); ax.set_xlim(-0.5, 1.5)
    ax.set_title("Held-out correct of 240, three seeds each", fontsize=9.5, loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax = axes[1]
    models = [("Qwen3-0.6B", "q06b_g4_s660"), ("Qwen3-1.7B", "main"), ("Qwen3-4B", "q4b_g4_s660"), ("Qwen3-8B", "q8b_g4_s660"), ("Qwen3-14B", "q14b_g4_s660")]
    w = 0.34
    for i, (name, key) in enumerate(models):
        v = s[key]; lp = v["lab_protocol"]; free = v["forced_choice_all_rotations_of_720"]["natural"]["base"] / 3
        ax.bar(i - w / 2, lp["base_correct"], w, color=GRAY, edgecolor=SURF, linewidth=2)
        ax.bar(i + w / 2, lp["adapter_correct"], w, color=BLUE, edgecolor=SURF, linewidth=2)
        ax.text(i - w / 2, lp["base_correct"] / 2, str(lp["base_correct"]), ha="center", va="center", fontweight="bold", color=INK, fontsize=9)
        ax.text(i + w / 2, lp["adapter_correct"] / 2, str(lp["adapter_correct"]), ha="center", va="center", fontweight="bold", color="white", fontsize=9)
        ax.plot([i - w - 0.04, i + w + 0.04], [free, free], color=INK, lw=2.2, zorder=4)
    ax.plot([], [], color=INK, lw=2.2, label="base model, format-free (forced choice)")
    ax.bar(0, 0, color=GRAY, label="base, lab protocol"); ax.bar(0, 0, color=BLUE, label="with GRPO adapter, lab protocol")
    ax.set_xticks(range(len(models)), [m[0].replace("Qwen3-", "") for m in models], fontsize=9); ax.set_ylim(0, 215)
    ax.set_title("Held-out correct of 240, by model size", fontsize=9.5, loc="left", color=INK)
    ax.legend(fontsize=7.4, loc="upper left", ncol=1); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout(); save(fig, "extra")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None); a = ap.parse_args()
    for name, fn in (("calibration", calibration), ("training", training), ("heldout", heldout), ("extra", extra)):
        if a.only in (None, name):
            fn(); print("wrote", name)
