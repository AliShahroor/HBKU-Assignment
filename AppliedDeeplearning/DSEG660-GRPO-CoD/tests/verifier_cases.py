"""Test table for the verifier: (category, reference letter, completion, expected choice, expected status, expected reward, note).

Categories (as required by the lab): correct, incorrect, malformed, ambiguous.
 * correct    : exactly one unambiguous choice and it equals the reference            -> reward 1
 * incorrect  : exactly one unambiguous choice but it differs from the reference     -> reward 0
 * malformed  : no usable choice (empty, off-topic, a letter outside A/B/C, ...)      -> reward 0
 * ambiguous  : two or more different choices, even if one of them is the reference   -> reward 0
"""

# (category, reference, completion, expected_choice, expected_status, note)
CASES = [
    # ---------------- correct
    ("correct", "B", "B", "B", "ok", "bare letter"),
    ("correct", "A", "A", "A", "ok", "bare letter A"),
    ("correct", "C", "C", "C", "ok", "bare letter C"),
    ("correct", "B", " B\n", "B", "ok", "surrounding whitespace"),
    ("correct", "B", "B.", "B", "ok", "trailing full stop"),
    ("correct", "B", "B)", "B", "ok", "trailing bracket"),
    ("correct", "B", "(B)", "B", "ok", "brackets"),
    ("correct", "B", "**B**", "B", "ok", "markdown bold"),
    ("correct", "B", "\"B\"", "B", "ok", "quotes"),
    ("correct", "B", "Answer: B", "B", "ok", "answer label"),
    ("correct", "B", "Option B", "B", "ok", "option label"),
    ("correct", "B", "The answer is B", "B", "ok", "sentence"),
    ("correct", "B", "b", "B", "ok", "lower-case single letter reply"),
    ("correct", "B", "B B", "B", "ok", "same letter repeated is still one choice"),
    ("correct", "B", "B. Paraduodenal Hernia", "B", "ok", "letter followed by the diagnosis name"),
    ("correct", "A", "Option A is correct", "A", "ok", "'A' mid-sentence is a choice, not an article"),
    ("correct", "C", "Answer:\nC", "C", "ok", "letter on its own line"),
    ("correct", "A", "A\n\n**", "A", "ok", "observed model output: letter followed by markdown"),
    ("correct", "B", "</think>\n\nB", "B", "ok", "observed model output: spurious closing think tag, then the letter"),
    # ---------------- incorrect (valid choice, wrong letter)
    ("incorrect", "B", "A", "A", "ok", "wrong letter"),
    ("incorrect", "B", "C", "C", "ok", "wrong letter"),
    ("incorrect", "B", "(A)", "A", "ok", "wrong letter in brackets"),
    ("incorrect", "B", "Answer: C", "C", "ok", "wrong letter with label"),
    ("incorrect", "A", "The answer is C", "C", "ok", "wrong letter in a sentence"),
    ("incorrect", "C", "b", "B", "ok", "wrong letter, lower case"),
    ("incorrect", "B", "C.", "C", "ok", "wrong letter with full stop"),
    # ---------------- malformed (no usable choice -> invalid -> reward 0)
    ("malformed", "B", "", None, "malformed", "empty reply"),
    ("malformed", "B", "   \n", None, "malformed", "whitespace only"),
    ("malformed", "B", "D", None, "malformed", "letter outside A/B/C"),
    ("malformed", "B", "None of the above", None, "malformed", "no letter"),
    ("malformed", "B", "The most likely", None, "malformed", "typical truncated reply"),
    ("malformed", "B", "Based on", None, "malformed", "typical truncated reply"),
    ("malformed", "B", "Answer", None, "malformed", "label without a letter"),
    ("malformed", "B", "A patient with", None, "malformed", "English article 'A', not choice A"),
    ("malformed", "A", "A diagnosis of", None, "malformed", "English article 'A', even if the reference is A"),
    ("malformed", "B", "ABC", None, "malformed", "letters glued together"),
    ("malformed", "B", "B-cell lymphoma", None, "malformed", "'B' inside a hyphenated term"),
    ("malformed", "B", "1", None, "malformed", "digit"),
    ("malformed", "A", "A is correct", None, "malformed", "documented edge case: sentence-initial 'A' + lowercase word is read as an article"),
    ("malformed", "B", None, None, "malformed", "not a string"),
    # ---------------- ambiguous (two or more different choices -> invalid -> reward 0)
    ("ambiguous", "B", "A or B", None, "ambiguous", "reference is one of the two, still 0"),
    ("ambiguous", "A", "A or B", None, "ambiguous", "reference is one of the two, still 0"),
    ("ambiguous", "B", "A, B", None, "ambiguous", "list of letters"),
    ("ambiguous", "C", "A and C", None, "ambiguous", "two letters"),
    ("ambiguous", "B", "B or C", None, "ambiguous", "two letters"),
    ("ambiguous", "B", "Both A and B", None, "ambiguous", "both"),
    ("ambiguous", "A", "A/B", None, "ambiguous", "slash"),
    ("ambiguous", "A", "A B", None, "ambiguous", "two bare letters"),
    ("ambiguous", "C", "(A) or (C)", None, "ambiguous", "brackets"),
    ("ambiguous", "B", "Option A or Option B", None, "ambiguous", "labelled"),
    ("ambiguous", "C", "A. B. C.", None, "ambiguous", "all three"),
    ("ambiguous", "B", "B. C", None, "ambiguous", "observed model output: choice B, then a word cut off at the 3-token cap that starts with C"),
]


def expected_reward(category):
    return 1.0 if category == "correct" else 0.0
