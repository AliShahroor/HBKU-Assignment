"""Verifier tests. Run with:  python -m pytest -q tests"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cod_common import parse_choice, reward  # noqa: E402
from verifier_cases import CASES, expected_reward  # noqa: E402


@pytest.mark.parametrize("category,ref,completion,choice,status,note", CASES)
def test_parse_and_reward(category, ref, completion, choice, status, note):
    got_choice, got_status = parse_choice(completion)
    assert (got_choice, got_status) == (choice, status), note
    assert reward(completion, ref) == expected_reward(category), note


def test_all_four_categories_are_covered():
    cats = {c[0] for c in CASES}
    assert cats == {"correct", "incorrect", "malformed", "ambiguous"}
    for cat in cats:
        assert sum(1 for c in CASES if c[0] == cat) >= 6


def test_invalid_replies_never_earn_reward_even_if_reference_is_mentioned():
    for ref in "ABC":
        for text in (f"{ref} or X", "", "None", "A or B or C"):
            if parse_choice(text)[1] != "ok":
                assert reward(text, ref) == 0.0


def test_reward_is_exactly_binary():
    for cat, ref, text, *_ in CASES:
        assert reward(text, ref) in (0.0, 1.0)


def test_reward_does_not_depend_on_other_letters_of_the_alphabet():
    assert reward("B", "B") == 1.0
    assert reward("B", "A") == 0.0
    assert reward("B", "C") == 0.0
