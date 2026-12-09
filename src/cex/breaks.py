"""Find quarters where a spending category jumps and stays changed: likely survey changes, not behavior.

Spending rebuilt from the item-level records has consistent definitions (see
cex.spending), but the questionnaire itself changes. In April 2023, for
example, BLS shortened the interview and dining out started to include the
alcohol bought with the meal. No recoding undoes that, so the next best thing
is to find such breaks before reading a trend.

For each category this takes the weighted mean annualized spending per
consumer unit by interview quarter, on a log scale, and removes the usual
seasonal pattern (the average of each calendar quarter). It then flags a
quarter whose change from the previous one is unusually large for that
category:

    |change| > max(THRESHOLD_SDS x typical change, MIN_CHANGE, SAMPLING_SDS x sampling error)

The typical change is a robust standard deviation of the category's
quarter-to-quarter changes (1.4826 x their median absolute deviation, which
a few large jumps do not inflate). The sampling error is the standard error
of the change, from the replicate weights: in a rare category or a small
sample, a quarter's mean can jump by chance alone. A flagged quarter is a "step" if the level
over the following quarters stays shifted the same way, and a "shock" if it
moves back. Steps are the candidate survey changes; shocks are often real
events (spring 2020).

This finds candidates, not proof: check each one against BLS's notes on
questionnaire and processing changes.
"""

import numpy as np
import pandas as pd

from cex.survey import N_REPLICATES, REPLICATE_WEIGHT_COLUMNS

THRESHOLD_SDS = 4.0
SAMPLING_SDS = 4.0
MIN_CHANGE = 0.10  # log points, about 10%
MIN_QUARTERS = 9  # enough to estimate a seasonal pattern from at least two of each quarter
WINDOW = 4  # quarters before and after a flagged change that decide whether it persisted


def _interview_quarter(interviews: pd.DataFrame) -> pd.PeriodIndex:
    return pd.PeriodIndex.from_fields(
        year=interviews["interview_year"], quarter=(interviews["interview_month"] - 1) // 3 + 1, freq="Q"
    )


def _weighted_means(interviews: pd.DataFrame, categories: list[str], weight: str) -> pd.DataFrame:
    quarter = _interview_quarter(interviews)
    w = interviews[weight].to_numpy()
    spending = interviews[[f"{c}_annual" for c in categories]].to_numpy() * w[:, None]
    sums = pd.DataFrame(spending, columns=categories).groupby(quarter).sum()
    return sums.div(pd.Series(w).groupby(quarter).sum(), axis=0).rename_axis("quarter")


def quarterly_means(interviews: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """Weighted mean annualized spending per CU by interview quarter: one row per quarter, one column per category.

    `interviews` should hold each interview once (clean.link_interviews for
    several years). The index is the interview quarter as a pandas Period.
    """
    return _weighted_means(interviews, categories, "weight")


def quarterly_log_se(interviews: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """Standard errors of the log of `quarterly_means`, from the replicate weights, in the same layout."""
    full = np.log(quarterly_means(interviews, categories))
    squares = sum(
        (np.log(_weighted_means(interviews, categories, weight)) - full) ** 2 for weight in REPLICATE_WEIGHT_COLUMNS
    )
    return np.sqrt(squares / N_REPLICATES)


def find_breaks(means: pd.DataFrame, log_se: pd.DataFrame | None = None) -> pd.DataFrame:
    """Flag unusually large quarter-to-quarter changes in `quarterly_means`.

    `log_se` (quarterly_log_se) adds the sampling-error condition; without it
    only the category's own history decides. One row per category and quarter
    whose previous quarter is also in `means`: `change` (seasonally adjusted
    change in log spending from the previous quarter), `change_se` (its
    sampling error, treating the two quarters as independent samples, which
    overstates it a little since some households are in both), `typical` (the
    category's robust standard deviation of such changes), `shift` (average
    level over the following WINDOW quarters minus the preceding WINDOW,
    seasonally adjusted, using whichever of those quarters are present), and
    `flag`: "step", "shock", or "".

    `means` may skip quarters, as when the years run are not consecutive
    (2019 and 2022-2024, say). No change is measured across such a gap: a jump
    over two years is not a quarter's change.
    """
    if len(means) < MIN_QUARTERS:
        raise ValueError(f"Need at least {MIN_QUARTERS} quarters to separate breaks from seasons, got {len(means)}")
    if (means <= 0).any().any():
        raise ValueError("Mean spending must be positive in every quarter")
    # Every quarter from first to last, missing ones left blank, so that neighbors in the index are neighbors in time.
    quarters = pd.period_range(means.index.min(), means.index.max(), freq="Q")
    log = np.log(means).reindex(quarters)
    adjusted = log - log.groupby(log.index.quarter).transform("mean")
    if log_se is not None:
        log_se = log_se.reindex(quarters)
    rows = []
    for category in means:
        series = adjusted[category].to_numpy()
        change = np.diff(series)  # blank where either quarter is missing
        measured = ~np.isnan(change)
        typical = 1.4826 * np.median(np.abs(change[measured] - np.median(change[measured])))
        if log_se is None:
            change_se = np.zeros_like(change)
        else:
            se = log_se[category].to_numpy()
            change_se = np.sqrt(se[1:] ** 2 + se[:-1] ** 2)
        for i in np.flatnonzero(measured) + 1:
            d = change[i - 1]
            threshold = max(THRESHOLD_SDS * typical, MIN_CHANGE, SAMPLING_SDS * change_se[i - 1])
            before, after = series[max(0, i - WINDOW) : i], series[i : i + WINDOW]
            # Both windows hold at least one quarter: i - 1 and i are present, since the change was measured.
            shift = np.nanmean(after) - np.nanmean(before)
            flag = ""
            if abs(d) > threshold:
                flag = "step" if np.sign(shift) == np.sign(d) and abs(shift) > threshold / 2 else "shock"
            rows.append(
                {
                    "category": category,
                    "quarter": str(quarters[i]),
                    "change": d,
                    "change_se": change_se[i - 1],
                    "typical": typical,
                    "shift": shift,
                    "flag": flag,
                }
            )
    return pd.DataFrame(rows)
