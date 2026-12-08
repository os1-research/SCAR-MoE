"""`distill_pool.grade`: a teacher answer is judged by the result it states, not by its verification lines."""

import pytest

from scar_moe.data.distill_pool import grade

CASES = [
    ("number", "16", "The box represents **16 chocolate bars**.\n\n*Quick check:* 8 bars make 1 kg, so 16 make 2 kg.", True),
    ("number", "5", "**Find the hours needed for $75:**\n\n5 hours\n\n## Check\n\n$15 x 5 = $75\n\n**Answer: 5 hours**", True),
    ("number", "90", "**Penn made $90 after 5 days.**", True),
    ("number", "25", "**Cost of buying 12 individually:** $27\n\n$$\\boxed{25 \\text{ cents}}$$", True),
    ("number", "7500", "$$10{,}000 - 2{,}500 = \\boxed{7{,}500 \\text{ phones}}$$\n\nSo 7,500 phones are left.", True),
    ("number", "17", "The total is **16**.\n\nCheck: 16 + 1 = 17", False),
    ("number", "16", "The answer is 16.", True),
    ("number", "16", "It is 18.", False),
    ("choice", "D", "x = 100\n\n## Check\n\n- 25% of 100 = 25\n\n**D**", True),
    ("choice", "A", "**A) 7**\n\nProfit ratio: A: 7 x 8 = 56, B: 9 x t", True),
    ("choice", "B", "A walk-in wardrobe is large. **Answer: B**", True),
    ("choice", "C", "**D) mansion**", False),
    ("choice", "E", "The correct option is E", True),
]


@pytest.mark.parametrize("check, gold, answer, expected", CASES)
def test_grade_reads_the_stated_result(check, gold, answer, expected):
    assert grade({"gold": gold, "check": check}, answer) is expected
