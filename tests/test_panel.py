import numpy as np
import pandas as pd
import pytest

from cex.clean import HOUSEHOLD_TRAITS, household_panel, household_year, link_interviews
from cex.survey import WEIGHT_COLUMNS


def interviews(rows: list[tuple[int, int, int, float]]) -> pd.DataFrame:
    """A minimal interview table from (cuid, interview number, months since Jan 2000, total spending)."""
    df = pd.DataFrame(rows, columns=["cuid", "interview", "month", "total_annual"])
    df["newid"] = df["cuid"] * 10 + df["interview"]
    df["interview_year"] = 2000 + df["month"] // 12
    df["interview_month"] = df["month"] % 12 + 1
    for col in WEIGHT_COLUMNS:
        df[col] = 1000.0
    df["income_before_tax"] = 50_000.0
    for col in HOUSEHOLD_TRAITS:
        df[col] = 1
    df["age_ref"] = df["interview"]  # so that "latest interview" is visible
    return df.drop(columns="month")


def month(year: int, m: int) -> int:
    return (year - 2000) * 12 + m - 1


# CU 1: interviewed Aug, Nov 2023 and Feb, May 2024. Its Feb 2024 interview is in both years' data
# (2023's version records 900, 2024's re-release 1000).
# CU 2: interviewed Feb 2024 only (recall Nov 2023-Jan 2024).
# CU 3: interviewed Nov 2024 and Feb 2025.
DATA_2023 = interviews(
    [
        (1, 1, month(2023, 8), 100.0),
        (1, 2, month(2023, 11), 200.0),
        (1, 3, month(2024, 2), 900.0),
        (2, 1, month(2024, 2), 50.0),
    ]
)
DATA_2024 = interviews(
    [
        (1, 3, month(2024, 2), 1000.0),
        (1, 4, month(2024, 5), 400.0),
        (2, 1, month(2024, 2), 50.0),
        (3, 1, month(2024, 11), 70.0),
        (3, 2, month(2025, 2), 90.0),
    ]
)


def test_link_keeps_each_interview_once_from_the_later_year():
    linked = link_interviews({2023: DATA_2023, 2024: DATA_2024})
    assert linked["newid"].is_unique and len(linked) == 7
    third = linked[linked["newid"] == 13].iloc[0]
    assert third["release_year"] == 2024 and third["total_annual"] == 1000.0


def test_link_requires_the_same_columns():
    with pytest.raises(ValueError, match="groceries_annual"):
        link_interviews({2023: DATA_2023, 2024: DATA_2024.assign(groceries_annual=1.0)})


def test_panel_brings_a_households_interviews_together():
    panel = household_panel({2023: DATA_2023, 2024: DATA_2024})
    assert panel.loc[1, "interviews"] == 4
    assert panel.loc[1, "total_annual"] == pytest.approx((100 + 200 + 1000 + 400) / 4)
    assert panel.loc[1, "weight"] == pytest.approx(1000.0)  # four quarters at 1000, divided by 4
    assert panel.loc[1, "age_ref"] == 4  # traits from the latest interview


def test_panel_assigns_each_household_to_the_middle_of_its_recall_months():
    panel = household_panel({2023: DATA_2023, 2024: DATA_2024})
    # CU 1's recall months run from May 2023 to Apr 2024: the middle is in 2023 (Nov 2023 / Dec 2023).
    # CU 2's recall months are Nov 2023 to Jan 2024: Dec 2023. CU 3's are Aug 2024 to Jan 2025: Oct-Nov 2024.
    assert panel["year"].to_dict() == {1: 2023, 2: 2023, 3: 2024}


def test_households_outside_the_loaded_years_go_to_the_nearest_year_that_has_them():
    only_2024 = household_panel({2024: DATA_2024})
    assert (only_2024["year"] == 2024).all()
    assert only_2024.loc[1, "interviews"] == 2
    # With one year loaded, the panel is that year's households.
    expected = household_year(link_interviews({2024: DATA_2024}).drop(columns="release_year"))
    pd.testing.assert_frame_equal(only_2024.drop(columns="year"), expected)


def test_panel_on_synthetic_data(synthetic_year):
    panel = household_panel({2024: synthetic_year.interviews})
    single = household_year(synthetic_year.interviews)
    np.testing.assert_allclose(panel["total_annual"], single["total_annual"])
    assert (panel["year"] == 2024).all()
