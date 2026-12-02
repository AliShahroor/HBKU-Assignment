# Verifier test evidence

Reward = 1 only when the reply contains exactly one distinct choice (A, B or C) and it equals the reference letter; otherwise 0.

| Category | Replies | Passed | Reward-1 replies |
|---|---|---|---|
| correct | 19 | 19 | 19 |
| incorrect | 7 | 7 | 0 |
| malformed | 14 | 14 | 0 |
| ambiguous | 12 | 12 | 0 |

**All 52 replies behave as expected: True**

| # | Category | Reference | Reply (repr) | Parsed choice | Status | Reward | Pass | Note |
|---|---|---|---|---|---|---|---|---|
| 1 | correct | B | `'B'` | B | ok | 1 | yes | bare letter |
| 2 | correct | A | `'A'` | A | ok | 1 | yes | bare letter A |
| 3 | correct | C | `'C'` | C | ok | 1 | yes | bare letter C |
| 4 | correct | B | `' B\n'` | B | ok | 1 | yes | surrounding whitespace |
| 5 | correct | B | `'B.'` | B | ok | 1 | yes | trailing full stop |
| 6 | correct | B | `'B)'` | B | ok | 1 | yes | trailing bracket |
| 7 | correct | B | `'(B)'` | B | ok | 1 | yes | brackets |
| 8 | correct | B | `'**B**'` | B | ok | 1 | yes | markdown bold |
| 9 | correct | B | `'"B"'` | B | ok | 1 | yes | quotes |
| 10 | correct | B | `'Answer: B'` | B | ok | 1 | yes | answer label |
| 11 | correct | B | `'Option B'` | B | ok | 1 | yes | option label |
| 12 | correct | B | `'The answer is B'` | B | ok | 1 | yes | sentence |
| 13 | correct | B | `'b'` | B | ok | 1 | yes | lower-case single letter reply |
| 14 | correct | B | `'B B'` | B | ok | 1 | yes | same letter repeated is still one choice |
| 15 | correct | B | `'B. Paraduodenal Hernia'` | B | ok | 1 | yes | letter followed by the diagnosis name |
| 16 | correct | A | `'Option A is correct'` | A | ok | 1 | yes | 'A' mid-sentence is a choice, not an article |
| 17 | correct | C | `'Answer:\nC'` | C | ok | 1 | yes | letter on its own line |
| 18 | correct | A | `'A\n\n**'` | A | ok | 1 | yes | observed model output: letter followed by markdown |
| 19 | correct | B | `'</think>\n\nB'` | B | ok | 1 | yes | observed model output: spurious closing think tag, then the letter |
| 20 | incorrect | B | `'A'` | A | ok | 0 | yes | wrong letter |
| 21 | incorrect | B | `'C'` | C | ok | 0 | yes | wrong letter |
| 22 | incorrect | B | `'(A)'` | A | ok | 0 | yes | wrong letter in brackets |
| 23 | incorrect | B | `'Answer: C'` | C | ok | 0 | yes | wrong letter with label |
| 24 | incorrect | A | `'The answer is C'` | C | ok | 0 | yes | wrong letter in a sentence |
| 25 | incorrect | C | `'b'` | B | ok | 0 | yes | wrong letter, lower case |
| 26 | incorrect | B | `'C.'` | C | ok | 0 | yes | wrong letter with full stop |
| 27 | malformed | B | `''` | None | malformed | 0 | yes | empty reply |
| 28 | malformed | B | `'   \n'` | None | malformed | 0 | yes | whitespace only |
| 29 | malformed | B | `'D'` | None | malformed | 0 | yes | letter outside A/B/C |
| 30 | malformed | B | `'None of the above'` | None | malformed | 0 | yes | no letter |
| 31 | malformed | B | `'The most likely'` | None | malformed | 0 | yes | typical truncated reply |
| 32 | malformed | B | `'Based on'` | None | malformed | 0 | yes | typical truncated reply |
| 33 | malformed | B | `'Answer'` | None | malformed | 0 | yes | label without a letter |
| 34 | malformed | B | `'A patient with'` | None | malformed | 0 | yes | English article 'A', not choice A |
| 35 | malformed | A | `'A diagnosis of'` | None | malformed | 0 | yes | English article 'A', even if the reference is A |
| 36 | malformed | B | `'ABC'` | None | malformed | 0 | yes | letters glued together |
| 37 | malformed | B | `'B-cell lymphoma'` | None | malformed | 0 | yes | 'B' inside a hyphenated term |
| 38 | malformed | B | `'1'` | None | malformed | 0 | yes | digit |
| 39 | malformed | A | `'A is correct'` | None | malformed | 0 | yes | documented edge case: sentence-initial 'A' + lowercase word is read as an article |
| 40 | malformed | B | `None` | None | malformed | 0 | yes | not a string |
| 41 | ambiguous | B | `'A or B'` | None | ambiguous | 0 | yes | reference is one of the two, still 0 |
| 42 | ambiguous | A | `'A or B'` | None | ambiguous | 0 | yes | reference is one of the two, still 0 |
| 43 | ambiguous | B | `'A, B'` | None | ambiguous | 0 | yes | list of letters |
| 44 | ambiguous | C | `'A and C'` | None | ambiguous | 0 | yes | two letters |
| 45 | ambiguous | B | `'B or C'` | None | ambiguous | 0 | yes | two letters |
| 46 | ambiguous | B | `'Both A and B'` | None | ambiguous | 0 | yes | both |
| 47 | ambiguous | A | `'A/B'` | None | ambiguous | 0 | yes | slash |
| 48 | ambiguous | A | `'A B'` | None | ambiguous | 0 | yes | two bare letters |
| 49 | ambiguous | C | `'(A) or (C)'` | None | ambiguous | 0 | yes | brackets |
| 50 | ambiguous | B | `'Option A or Option B'` | None | ambiguous | 0 | yes | labelled |
| 51 | ambiguous | C | `'A. B. C.'` | None | ambiguous | 0 | yes | all three |
| 52 | ambiguous | B | `'B. C'` | None | ambiguous | 0 | yes | observed model output: choice B, then a word cut off at the 3-token cap that starts with C |
