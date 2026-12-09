import numpy as np
import pandas as pd
import pytest

from cex.breaks import MIN_QUARTERS, find_breaks, quarterly_log_se, quarterly_means

QUARTERS = pd.period_range("2019Q1", "2025Q1", freq="Q")


def series(**columns) -> pd.DataFrame:
    return pd.DataFrame(columns, index=pd.Index(QUARTERS, name="quarter"))


def flags(breaks: pd.DataFrame) -> dict:
    hit = breaks[breaks["flag"] != ""]
    return {(row.category, row.quarter): row.flag for row in hit.itertuples()}


def test_step_shock_and_season():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.02, len(QUARTERS))
    season = np.tile([0.15, -0.05, -0.05, -0.05], 7)[: len(QUARTERS)]  # a strong first-quarter peak
    step = np.where(QUARTERS >= pd.Period("2023Q2"), 0.4, 0.0)
    shock = np.where(QUARTERS == pd.Period("2020Q2"), -0.5, 0.0)
    means = series(
        stepped=np.exp(7 + noise + step),
        shocked=np.exp(6 + noise + shock),
        seasonal=np.exp(5 + noise + season),
    )
    found = flags(find_breaks(means))
    assert found[("stepped", "2023Q2")] == "step"
    assert found[("shocked", "2020Q2")] == "shock"
    assert found[("shocked", "2020Q3")] == "shock"  # the return is a jump too
    assert not [key for key in found if key[0] == "seasonal"]
    assert len([key for key in found if key[0] == "stepped"]) == 1


def test_noisy_categories_need_bigger_jumps():
    rng = np.random.default_rng(1)
    jump = np.where(QUARTERS >= pd.Period("2022Q1"), 0.3, 0.0)
    means = series(
        smooth=np.exp(5 + rng.normal(0, 0.02, len(QUARTERS)) + jump),
        lumpy=np.exp(5 + rng.normal(0, 0.3, len(QUARTERS)) + jump),
    )
    breaks = find_breaks(means)
    found = flags(breaks)
    assert ("smooth", "2022Q1") in found and ("lumpy", "2022Q1") not in found
    typical = breaks.groupby("category")["typical"].first()
    assert typical["lumpy"] > 5 * typical["smooth"]


def test_too_few_quarters_or_zero_spending():
    with pytest.raises(ValueError, match="at least"):
        find_breaks(series(a=np.ones(len(QUARTERS))).iloc[: MIN_QUARTERS - 1])
    with pytest.raises(ValueError, match="positive"):
        find_breaks(series(a=np.r_[0.0, np.ones(len(QUARTERS) - 1)]))


def test_quarterly_means_are_weighted_by_interview_quarter():
    df = pd.DataFrame(
        {
            "interview_year": [2024, 2024, 2024, 2025],
            "interview_month": [1, 3, 4, 2],
            "weight": [1.0, 3.0, 1.0, 2.0],
            "food_annual": [100.0, 200.0, 50.0, 80.0],
        }
    )
    means = quarterly_means(df, ["food"])
    assert [str(q) for q in means.index] == ["2024Q1", "2024Q2", "2025Q1"]
    assert means["food"].tolist() == pytest.approx([(100 + 600) / 4, 50.0, 80.0])


def test_on_synthetic_data(synthetic_year):
    means = quarterly_means(synthetic_year.interviews, ["total", "groceries"])
    assert len(means) == 5 and (means > 0).all().all()


def test_sampling_error_can_veto_a_jump():
    rng = np.random.default_rng(2)
    jump = np.where(QUARTERS >= pd.Period("2022Q1"), 0.3, 0.0)
    means = series(rare=np.exp(5 + rng.normal(0, 0.02, len(QUARTERS)) + jump))
    assert ("rare", "2022Q1") in flags(find_breaks(means))
    # The same jump, but each quarter's mean is only known to within 10%: 0.3 is about 2 standard errors of the change.
    noisy = find_breaks(means, series(rare=np.full(len(QUARTERS), 0.1)))
    assert not flags(noisy)
    assert noisy["change_se"].iloc[0] == pytest.approx(np.sqrt(2) * 0.1)


def test_quarterly_log_se_on_synthetic_data(synthetic_year):
    se = quarterly_log_se(synthetic_year.interviews, ["total", "education"])
    assert (se > 0).all().all()
    assert (se["education"] > se["total"]).all()  # a rare purchase is measured less precisely


def test_no_change_is_measured_across_a_gap_in_the_years():
    # Years 2019 and 2022-2024, as from `cex run --years 2019,2022-2024`, with the level 25% higher after the gap.
    rng = np.random.default_rng(4)
    level = np.where(QUARTERS >= pd.Period("2022Q1"), 0.25, 0.0)
    full = series(total=np.exp(7 + rng.normal(0, 0.02, len(QUARTERS)) + level))
    kept = (QUARTERS <= pd.Period("2020Q1")) | (QUARTERS >= pd.Period("2022Q1"))
    breaks = find_breaks(full[kept])
    assert not flags(breaks)
    # 2022Q1 follows a missing quarter, so it gets no row; its neighbors after the gap do.
    assert "2022Q1" not in set(breaks["quarter"]) and "2022Q2" in set(breaks["quarter"])
    assert len(breaks) == kept.sum() - 2  # every quarter but the first and the one after the gap
    assert breaks["change"].notna().all() and breaks["shift"].notna().all()
    # A real step after the gap is still found.
    step = full[kept].copy()
    step.loc[step.index >= pd.Period("2023Q2"), "total"] *= 1.5
    assert flags(find_breaks(step)) == {("total", "2023Q2"): "step"}
