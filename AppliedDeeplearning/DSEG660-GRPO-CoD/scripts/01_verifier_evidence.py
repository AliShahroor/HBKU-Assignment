"""Run the verifier on every test reply and write the evidence table (results/verifier_tests.md and .json)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
from cod_common import parse_choice, reward
from verifier_cases import CASES, expected_reward

rows, ok_all = [], True
for cat, ref, text, exp_choice, exp_status, note in CASES:
    choice, status = parse_choice(text)
    r = reward(text, ref)
    ok = (choice, status) == (exp_choice, exp_status) and r == expected_reward(cat)
    ok_all &= ok
    rows.append({"category": cat, "reference": ref, "completion": text, "parsed_choice": choice, "status": status,
                 "reward": r, "expected_reward": expected_reward(cat), "pass": ok, "note": note})
json.dump(rows, open(ROOT / "results" / "verifier_tests.json", "w"), indent=1)
by = {}
for r in rows: by.setdefault(r["category"], []).append(r)
lines = ["# Verifier test evidence", "",
         "Reward = 1 only when the reply contains exactly one distinct choice (A, B or C) and it equals the reference letter; otherwise 0.", "",
         "| Category | Replies | Passed | Reward-1 replies |", "|---|---|---|---|"]
for cat in ("correct", "incorrect", "malformed", "ambiguous"):
    rs = by[cat]; lines.append(f"| {cat} | {len(rs)} | {sum(r['pass'] for r in rs)} | {int(sum(r['reward'] for r in rs))} |")
lines += ["", f"**All {len(rows)} replies behave as expected: {ok_all}**", "",
          "| # | Category | Reference | Reply (repr) | Parsed choice | Status | Reward | Pass | Note |", "|---|---|---|---|---|---|---|---|---|"]
for i, r in enumerate(rows, 1):
    rep = repr(r["completion"]).replace("|", "\\|")
    lines.append(f"| {i} | {r['category']} | {r['reference']} | `{rep}` | {r['parsed_choice']} | {r['status']} | {r['reward']:.0f} | {'yes' if r['pass'] else 'NO'} | {r['note']} |")
(ROOT / "results" / "verifier_tests.md").write_text("\n".join(lines) + "\n")
print(f"{len(rows)} replies, all pass: {ok_all}")
for cat in ("correct","incorrect","malformed","ambiguous"): print(f"  {cat}: {len(by[cat])}")
