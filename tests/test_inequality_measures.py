import math

import numpy as np
import pandas as pd
import pytest

from cex.clean import household_year
from cex.inequality import MEASURES, SCALES, STATISTICS, by_measurement_period, gini, inequality, percentile_ratio
from cex.survey import WEIGHT_COLUMNS


def test_gini_known_values():
    assert gini(np.full(10, 3.0), np.ones(10)) == pytest.approx(0)
    # One of n has everything: 1 - 1/n.
    assert gini(np.r_[np.zeros(9), 1.0], np.ones(10)) == pytest.approx(0.9)
    # A lognormal with sigma 1 has Gini 2 * Phi(1 / sqrt(2)) - 1 = 0.5205.
    x = np.random.default_rng(0).lognormal(0, 1, 400_000)
    assert gini(x, np.ones_like(x)) == pytest.approx(0.5205, abs=0.002)


def test_gini_weights_act_like_copies():
    assert gini(np.array([1.0, 2.0, 3.0]), np.array([2.0, 1.0, 1.0])) == pytest.approx(
        gini(np.array([1.0, 1.0, 2.0, 3.0]), np.ones(4))
    )
    # A zero weight drops the household.
    assert gini(np.array([1.0, 2.0, 100.0]), np.array([1.0, 1.0, 0.0])) == pytest.approx(
        gini(np.array([1.0, 2.0]), np.ones(2))
    )


def test_percentile_ratio():
    values = np.arange(1, 101, dtype=float)
    assert percentile_ratio(values, np.ones(100)) == pytest.approx(90 / 10, rel=0.03)


@pytest.fixture(scope="module")
def households(synthetic_year):
    return household_year(synthetic_year.interviews)


def test_inequality_table(households):
    table = inequality(households)
    assert len(table) == len(MEASURES) * len(SCALES) * len(STATISTICS)
    assert (table["se"] > 0).all()
    gini_ = table.xs("gini", level="statistic")["estimate"]
    assert ((gini_ > 0) & (gini_ < 1)).all()
    # Synthetic incomes are lognormal(11, 0.7), so the income Gini is about 2 * Phi(0.7 / sqrt 2) - 1 = 0.38.
    assert gini_[("income", "household")] == pytest.approx(0.38, abs=0.03)
    # Spending rises less than proportionally with income, so it is less unequal.
    assert gini_[("total_spending", "household")] < gini_[("income", "household")]


def test_inequality_sets_negative_income_to_zero(households):
    shifted = households.copy()
    incomes = [c for c in shifted if c.startswith("income_before_tax")]
    first = shifted.index[0]
    shifted.loc[first, incomes] = -5_000.0
    zero = shifted.copy()
    zero.loc[first, incomes] = 0.0
    pd.testing.assert_frame_equal(inequality(shifted), inequality(zero))


def test_measurement_period_comparison():
    # 400 households, each with a permanent level and independent quarterly swings around it.
    rng = np.random.default_rng(3)
    n = 400
    level = np.exp(rng.normal(10, 0.4, n))
    rows = []
    for k in range(4):
        spending = level * np.exp(rng.normal(-0.08, 0.4, n))
        rows.append(
            pd.DataFrame(
                {
                    "cuid": np.arange(n),
                    "interview_year": 2024,
                    "interview_month": 1 + 3 * k,
                    "total_annual": spending,
                    "cash_contributions_annual": 0.02 * spending,
                    "insurance_pensions_annual": 0.1 * spending,
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    for col in WEIGHT_COLUMNS:
        df[col] = 1.0 if col == "weight" else rng.choice([0.0, 2.0], len(df))
    # One household with only three interviews is left out.
    df = pd.concat([df, df[df["cuid"] == 0].iloc[:3].assign(cuid=n)], ignore_index=True)
    table = by_measurement_period(df)
    assert (table["n"] == n).all()
    total = table[table["measure"] == "total_spending"].set_index("quarters")["gini"]
    assert total[1] > total[2] > total[4]
    # A lognormal has Gini erf(sigma / 2). Averaging four quarters leaves the permanent part (sigma 0.4)
    # plus a quarter of the swings: sigma = sqrt(0.4**2 + 0.4**2 / 4), about 0.45.
    assert total[4] == pytest.approx(math.erf(np.sqrt(0.4**2 + 0.4**2 / 4) / 2), abs=0.03)
    assert (table["gini_se"] > 0).all()
