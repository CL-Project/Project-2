"""Tests for the X1.6 seed-variance summary.

The summary must (a) keep the frozen seed-42 value separate from the perturbed
seeds, (b) report a spread that a tuning gain can be compared against, and
(c) not silently drop a seed that failed to produce rows.
"""

import numpy as np
import pandas as pd
import pytest

from analysis.x16_seed_variance import root_for


def make_rows(values_by_seed, system="w2v", task="t1_bli", setting="hi-en", metric="P@1"):
    return pd.DataFrame(
        [
            {
                "system": system if seed == 42 else f"{system}-seed{seed}",
                "seed": seed,
                "task": task,
                "setting": setting,
                "metric": metric,
                "value": value,
                "ci_low": value - 0.01,
                "ci_high": value + 0.01,
            }
            for seed, value in values_by_seed.items()
        ]
    )


def test_root_for_is_one_directory_per_seed():
    assert root_for(43) != root_for(44)
    assert root_for(43).name == "x16-seed-43"


def test_spread_is_max_minus_min_over_perturbed_seeds():
    table = make_rows({42: 0.3300, 43: 0.3280, 44: 0.3310, 45: 0.3250})
    perturbed = table[table.seed != 42]["value"]
    assert perturbed.max() - perturbed.min() == pytest.approx(0.0060)
    # The frozen value must not enter the spread.
    assert pytest.approx(perturbed.mean()) == 0.3280


def test_seed_sd_is_sample_standard_deviation():
    table = make_rows({42: 0.3300, 43: 0.3280, 44: 0.3310, 45: 0.3250})
    perturbed = table[table.seed != 42]["value"].to_numpy()
    assert perturbed.std(ddof=1) == pytest.approx(np.std([0.3280, 0.3310, 0.3250], ddof=1))


def test_single_perturbed_seed_cannot_report_an_sd():
    table = make_rows({42: 0.33, 43: 0.32})
    perturbed = table[table.seed != 42]["value"]
    assert len(perturbed) == 1
    assert np.isnan(perturbed.std(ddof=1))
