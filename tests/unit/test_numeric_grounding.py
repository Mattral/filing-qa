"""Numeric grounding compares figures by value, not by substring.

The answers and passages below are the sample report and Gemini answers from the
Hugging Face Space. The old check read "$23,350M" as "23," (so a wrong figure
such as "$23,999M" passed) and flagged the page number in "[Source: ..., Page 1]".
"""

import pytest

from filing_qa.components.guardrails import FinancialGuardrails

PAGE_1 = (
    "Example Corp Quarterly Report\nResults of Operations\n"
    "Total revenues were 23,350 million dollars for the third quarter of 2023,\n"
    "an increase of 9 percent compared with the same quarter last year.\n"
    "Automotive revenues were the largest part of total revenues."
)
PAGE_2 = (
    "Liquidity and Capital Resources\n"
    "Operating cash flow was 3,308 million dollars for the third quarter of 2023.\n"
    "Capital expenditures were 2,460 million dollars in the same quarter.\n"
    "Cash and investments at the end of the quarter were 26,077 million dollars."
)
PASSAGES = [PAGE_1, PAGE_2]


def check(answer, passages=PASSAGES):
    return FinancialGuardrails().check_numeric_grounding(answer, passages)


@pytest.mark.parametrize(
    "answer",
    [
        "Total revenues increased by 9 percent compared with the same quarter last year, "
        "reaching $23,350M for the third quarter of 2023 "
        "[Source: example_corp_quarterly_report.pdf, Page 1].",
        "Capital expenditures were $2,460M (2,460 million dollars) for the third quarter "
        "of 2023 [Source: example_corp_quarterly_report.pdf, Page 2].",
        "Operating cash flow was $3,308M for the third quarter of 2023 "
        "[Source: example_corp_quarterly_report.pdf, Page 2].",
        "Cash and investments were $26.077 billion.",
        "Revenue was 23,350 for the quarter.",
    ],
)
def test_figures_from_the_passages_are_grounded(answer):
    assert check(answer) == (True, [])


@pytest.mark.parametrize(
    ("answer", "flagged"),
    [
        ("Total revenues were $23,999M in the third quarter of 2023.", ["$23,999M"]),
        ("Operating cash flow was $3,380M.", ["$3,380M"]),
        ("Capital expenditures were 2,640 million dollars.", ["2,640 million"]),
        ("Revenue grew 12% year over year.", ["12%"]),
    ],
)
def test_figures_not_in_the_passages_are_flagged(answer, flagged):
    assert check(answer) == (False, flagged)


def test_a_percentage_is_not_grounded_by_a_scaled_amount():
    # 9 percent must not match 9 thousand or 9 million.
    assert check("Margin was 9%.", ["Inventory was 9 thousand units."]) == (False, ["9%"])


def test_citations_years_and_small_integers_are_not_checked():
    answer = "In 2023 the company ran 3 segments [Source: report.pdf, Page 17]."
    assert check(answer, ["No figures here."]) == (True, [])


def test_tolerance_sets_how_close_a_value_must_be():
    g = FinancialGuardrails()
    assert g.check_numeric_grounding("Revenue was 23,400 million.", [PAGE_1], tolerance=0.01)[0]
    assert not g.check_numeric_grounding(
        "Revenue was 23,400 million.", [PAGE_1], tolerance=0.001
    )[0]
