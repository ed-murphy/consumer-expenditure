"""How unequal are income and spending, and how much does the answer depend on how spending is measured?

Spending is often argued to be a better measure of well-being than income:
households borrow and save to smooth out good and bad years, so spending
tracks their long-run resources more closely. This module measures the
inequality of three things across households:

* income: income before taxes, averaged over the household's interviews;
* total spending: everything BLS counts as spending (see cex.spending);
* consumption: total spending less cash contributions and personal insurance
  and pensions. Those two are transfers to others and saving for retirement,
  not things the household consumes, and they rise steeply with income
  (expenditure elasticities near 2), so leaving them in overstates
  inequality in what households actually consume.

Each is measured per household and per equivalent person, that is divided by
the square root of family size, the scale the OECD uses to compare
households of different sizes.

Inequality is summarized by the Gini coefficient (0 when everyone has the
same, 1 when one household has everything) and by the ratio of the 90th to
the 10th percentile. Standard errors use the replicate weights, combined
across the income imputations for income (see cex.survey).

Measured inequality depends on how long a period the spending covers. One
quarter's spending, annualized, mixes a household's usual level with the
luck of the quarter (the car bought, the vacation taken), and so looks more
unequal than a year's. That is why this is best run on households linked
across years (clean.household_panel).
"""

import numpy as np
import pandas as pd

from cex.clean import income_imputations
from cex.model import weighted_quantile
from cex.survey import WEIGHT_COLUMNS, estimate_and_se

MEASURES = ["income", "total_spending", "consumption"]
NOT_CONSUMED = ["cash_contributions", "insurance_pensions"]
SCALES = ["household", "per_equivalent_person"]
STATISTICS = ["gini", "p90_p10"]


def gini(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted Gini coefficient of non-negative values.

    Twice the weighted covariance between a value and its rank in the
    distribution, divided by the mean. Zero weights (households left out of a
    replicate) drop out.
    """
    order = np.argsort(values, kind="stable")
    x, w = values[order], weights[order]
    total = w.sum()
    rank = (np.cumsum(w) - w / 2) / total  # each household's mid-point in the population, 0 to 1
    mean = w @ x / total
    return float(2 * (w * x) @ rank / (total * mean) - 1)


def percentile_ratio(values: np.ndarray, weights: np.ndarray, high: float = 0.9, low: float = 0.1) -> float:
    keep = weights > 0
    return weighted_quantile(values[keep], weights[keep], high) / weighted_quantile(values[keep], weights[keep], low)


def inequality_sample(households: pd.DataFrame) -> pd.DataFrame:
    """Households with positive total spending and complete income and family size.

    Negative incomes (business losses) are set to zero: the Gini is meant for
    values that cannot fall below zero.
    """
    incomes = [c for c in households if c.startswith("income_before_tax")]
    sample = households.dropna(subset=["family_size", "total_annual", *incomes])
    sample = sample[sample["total_annual"] > 0].copy()
    sample[incomes] = sample[incomes].clip(lower=0)
    return sample


def _values(households: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    total = households["total_annual"].to_numpy()
    consumption = total - households[[f"{c}_annual" for c in NOT_CONSUMED]].sum(axis=1).to_numpy()
    measures = {
        "income": households["income_before_tax"].to_numpy(),
        "total_spending": total,
        "consumption": consumption,
    }
    equivalent_people = np.sqrt(households["family_size"].to_numpy())
    return {
        (measure, scale): values / (equivalent_people if scale == "per_equivalent_person" else 1)
        for measure, values in measures.items()
        for scale in SCALES
    }


def inequality(households: pd.DataFrame) -> pd.DataFrame:
    """Gini coefficient and 90/10 ratio of income, total spending, and consumption.

    One row per measure, scale (household or per equivalent person), and
    statistic, with `estimate` and `se`. Income is computed once per income
    imputation; spending does not depend on the imputation.
    """
    sample = inequality_sample(households)
    keys = [(m, s, stat) for m in MEASURES for s in SCALES for stat in STATISTICS]
    draws = []
    for version in income_imputations(sample):
        values = _values(version)
        by_weight = []
        for weight in WEIGHT_COLUMNS:
            w = version[weight].to_numpy()
            row = []
            for measure, scale, statistic in keys:
                x = values[(measure, scale)]
                row.append(gini(x, w) if statistic == "gini" else percentile_ratio(x, w))
            by_weight.append(row)
        draws.append(by_weight)
    estimate, se = estimate_and_se(np.array(draws))
    index = pd.MultiIndex.from_tuples(keys, names=["measure", "scale", "statistic"])
    out = pd.DataFrame({"estimate": estimate, "se": se}, index=index)
    out["n"] = len(sample)
    return out


def by_measurement_period(interviews: pd.DataFrame, quarters: tuple[int, ...] = (1, 2, 4)) -> pd.DataFrame:
    """Gini of spending measured over 1, 2, and 4 quarters, for the same households.

    Uses the consumer units with all four interviews (link the years first:
    clean.link_interviews). For each one, spending over one quarter is each
    interview's annualized spending in turn, over two quarters the average of
    interviews 1-2 and of 3-4, and over four quarters the average of all
    four; the Gini is averaged over those choices. A CU's weight is the
    average of its interview weights. Only the length of the period differs,
    so the gap between the rows is inequality that comes from quarter-to-quarter
    swings rather than from differences between households.
    """
    counts = interviews.groupby("cuid").size()
    full = interviews[interviews["cuid"].isin(counts.index[counts == 4])]
    full = full.sort_values(["cuid", "interview_year", "interview_month"])
    order = full.groupby("cuid").cumcount()
    weights = full.groupby("cuid")[WEIGHT_COLUMNS].mean().to_numpy()
    consumed = full["total_annual"] - full[[f"{c}_annual" for c in NOT_CONSUMED]].sum(axis=1)
    rows = []
    for measure, values in [("total_spending", full["total_annual"]), ("consumption", consumed)]:
        wide = values.groupby([full["cuid"], order]).sum().unstack().clip(lower=0).to_numpy()  # CUs x 4 interviews
        for n in quarters:
            periods = [wide[:, start : start + n].mean(axis=1) for start in range(0, 4, n)]
            draws = [[np.mean([gini(p, weights[:, j]) for p in periods]) for j in range(weights.shape[1])]]
            (estimate,), (se,) = estimate_and_se(np.array(draws)[..., None])
            rows.append({"measure": measure, "quarters": n, "gini": estimate, "gini_se": se, "n": len(wide)})
    return pd.DataFrame(rows)
