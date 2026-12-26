"""실행: python -m pytest ml/tests"""
import json
from pathlib import Path

import pytest

from policy.recommend import recommend, summarize

CASES = json.loads(
    (Path(__file__).resolve().parents[2] / "shared" / "policy_cases.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", CASES["summarize_cases"], ids=lambda c: c["name"])
def test_summarize(case):
    assert summarize(case["attempts"]) == case["expected"]


@pytest.mark.parametrize("case", CASES["recommend_cases"], ids=lambda c: c["name"])
def test_recommend(case):
    assert recommend(case["policy"], CASES["words"], case["summary"]) == case["expected"]
