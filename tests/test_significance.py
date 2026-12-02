import pytest

from aqforecast.significance import block_bootstrap_mae, diebold_mariano


def test_clear_difference_gives_large_statistic():
    worse = [2.0, 3.0, 4.0, 5.0, 6.0]
    better = [1.0, 1.0, 1.0, 1.0, 1.0]

    statistic, p_value = diebold_mariano(worse, better, lags=0)

    assert statistic == pytest.approx(3 / (2 / 5) ** 0.5)
    assert p_value < 0.001


def test_no_difference_on_average_gives_zero():
    statistic, p_value = diebold_mariano(
        [1.0, 2.0, 1.0, 2.0], [2.0, 1.0, 2.0, 1.0], lags=0
    )

    assert statistic == pytest.approx(0.0)
    assert p_value == pytest.approx(1.0)


def test_errors_in_runs_make_the_test_more_cautious():
    runs = ([1.0] * 10 + [3.0] * 10) * 3
    zeros = [0.0] * len(runs)

    independent, _ = diebold_mariano(runs, zeros, lags=0)
    corrected, _ = diebold_mariano(runs, zeros, lags=7)

    assert corrected < independent


def test_bootstrap_interval_collapses_for_constant_errors():
    low, high = block_bootstrap_mae([2.0] * 50)

    assert low == pytest.approx(2.0)
    assert high == pytest.approx(2.0)


def test_bootstrap_interval_surrounds_the_mae():
    errors = [float(value % 10) for value in range(200)]

    low, high = block_bootstrap_mae(errors)

    assert low < 4.5 < high
