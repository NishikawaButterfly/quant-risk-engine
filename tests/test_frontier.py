from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations, pairwise
from unittest import mock

import numpy as np

from quantrisk import frontier
from quantrisk.frontier import (
    annualized_mean_returns,
    efficient_frontier,
    minimum_variance_portfolio,
)
from quantrisk.portfolio import (
    CONDITION_NUMBER_REFUSE_LIMIT,
    CONDITION_NUMBER_WARN_LIMIT,
    covariance_matrix,
)
from quantrisk.series import PriceSeries

DATES = (
    "2026-01-05",
    "2026-01-06",
    "2026-01-07",
    "2026-01-08",
    "2026-01-09",
    "2026-01-12",
    "2026-01-13",
)

# The hand-worked fixture from docs/methodology.md: the daily covariance
# matrix [[0.0004, 0.0001], [0.0001, 0.0009]] with supplied expected
# annual returns (0.05, 0.10). By hand, Sigma^-1 1 is proportional to
# (0.0008, 0.0003), so the unconstrained minimum-variance weights are
# (8/11, 3/11), and the target-0.08 frontier point is pinned by the two
# equality constraints at weights (0.4, 0.6).
SIGMA = ((0.0004, 0.0001), (0.0001, 0.0009))
MU = (0.05, 0.10)

RETURNS_A = (0.02, -0.01, -0.02, 0.02, 0.03, 0.02)
RETURNS_B = (0.03, 0.03, -0.03, 0.035, -0.01, -0.025)

# Three assets, the third with a deeply negative expected return.
SIGMA_THREE = (
    (0.0004, 0.0001, 0.00005),
    (0.0001, 0.0009, 0.0001),
    (0.00005, 0.0001, 0.0016),
)
MU_THREE = (0.05, 0.10, -0.50)

# The middle asset is highly correlated with the first but much more
# volatile, so the unconstrained minimum variance shorts it. Excluding
# it leaves exactly the two-asset hand fixture in rows/columns 0 and 2.
SIGMA_SHORT = (
    (0.0004, 0.00055, 0.0001),
    (0.00055, 0.0009, 0.0001),
    (0.0001, 0.0001, 0.0009),
)

# Expected returns for SIGMA_SHORT, chosen so the long-only and the
# unconstrained minimum-variance returns differ by hand-checkable
# amounts (see the efficient-branch boundary tests).
MU_SHORT = (0.05, 0.10, 0.10)

# The unconstrained minimum-variance return for the hand fixture:
# weights (8/11, 3/11), so mu'w = (8 x 0.05 + 3 x 0.10) / 11 = 0.7/11
# = 7/110 = 0.0636363636... Every sweep target below this value is a
# dominated portfolio; every target at or above it is efficient.
MINIMUM_VARIANCE_RETURN = 7.0 / 110.0


def series_from_returns(name: str, start: float, returns: Sequence[float]) -> PriceSeries:
    prices = [start]
    for value in returns:
        prices.append(prices[-1] * (1.0 + value))
    return PriceSeries(name=name, dates=DATES, prices=tuple(prices))


SERIES_A = series_from_returns("AAA", 100.0, RETURNS_A)
SERIES_B = series_from_returns("BBB", 50.0, RETURNS_B)


class HandTableTests(unittest.TestCase):
    def test_minimum_variance_weights_match_the_hand_derivation(self) -> None:
        # Sigma^-1 1 = (16000/7, 6000/7); normalized, (8/11, 3/11).
        weights = minimum_variance_portfolio(SIGMA)
        self.assertEqual(len(weights), 2)
        self.assertAlmostEqual(weights[0], 8.0 / 11.0, places=12)
        self.assertAlmostEqual(weights[1], 3.0 / 11.0, places=12)
        self.assertEqual(round(weights[0], 6), 0.727273)
        self.assertEqual(round(weights[1], 6), 0.272727)

    def test_long_only_solver_agrees_with_the_closed_form(self) -> None:
        # The unconstrained solution is already long-only, so the search
        # must land on the closed-form weights.
        closed = minimum_variance_portfolio(SIGMA)
        solved = minimum_variance_portfolio(SIGMA, long_only=True)
        for closed_value, solved_value in zip(closed, solved, strict=True):
            self.assertAlmostEqual(closed_value, solved_value, places=10)

    def test_frontier_point_at_the_hand_target(self) -> None:
        # Two assets and two equality constraints pin the weights:
        # w_A = (0.10 - 0.08) / (0.10 - 0.05) = 0.4, variance 0.000436.
        (point,) = efficient_frontier(MU, SIGMA, (0.08,))
        self.assertAlmostEqual(point.weights[0], 0.4, places=10)
        self.assertAlmostEqual(point.weights[1], 0.6, places=10)
        self.assertAlmostEqual(point.expected_return, 0.08, places=12)
        self.assertAlmostEqual(point.volatility, math.sqrt(0.000436 * 252), places=12)
        self.assertEqual(round(point.volatility, 6), 0.331469)

    def test_frontier_at_the_minimum_variance_return_recovers_the_minimum(self) -> None:
        # The minimum-variance portfolio returns (8*0.05 + 3*0.10)/11
        # = 7/110; targeting it must reproduce the closed form, with
        # daily variance 7/22000.
        (point,) = efficient_frontier(MU, SIGMA, (7.0 / 110.0,))
        self.assertAlmostEqual(point.weights[0], 8.0 / 11.0, places=9)
        self.assertAlmostEqual(point.weights[1], 3.0 / 11.0, places=9)
        self.assertAlmostEqual(point.volatility, math.sqrt(7.0 / 22000.0 * 252.0), places=12)
        self.assertEqual(round(point.volatility, 6), 0.283164)

    def test_annualized_mean_returns_match_the_hand_fixture(self) -> None:
        # Mean daily returns 0.01 and 0.005 times 252 — annualized to
        # 252% and 126%, absurd numbers from six days of data, which is
        # the module's own argument for never defaulting to them.
        means = annualized_mean_returns((SERIES_A, SERIES_B))
        self.assertAlmostEqual(means[0], 2.52, places=12)
        self.assertAlmostEqual(means[1], 1.26, places=12)

    def test_the_covariance_pipeline_feeds_the_frontier(self) -> None:
        # covariance_matrix over the fixture series is exactly SIGMA, so
        # the whole pipeline reproduces the hand-derived weights.
        weights = minimum_variance_portfolio(covariance_matrix((SERIES_A, SERIES_B)))
        self.assertAlmostEqual(weights[0], 8.0 / 11.0, places=12)
        self.assertAlmostEqual(weights[1], 3.0 / 11.0, places=12)


class PropertyTests(unittest.TestCase):
    def test_frontier_volatility_is_convex_in_the_target(self) -> None:
        # Volatility falls until the global minimum-variance return
        # (7/110 = 0.0636...) and rises after it: the differences change
        # sign at most once, from negative to positive.
        targets = tuple(0.05 + 0.005 * step for step in range(11))
        points = efficient_frontier(MU, SIGMA, targets)
        differences = [
            later.volatility - earlier.volatility for earlier, later in pairwise(points)
        ]
        first_rise = next(index for index, diff in enumerate(differences) if diff > 0.0)
        for diff in differences[:first_rise]:
            self.assertLessEqual(diff, 0.0)
        for diff in differences[first_rise:]:
            self.assertGreaterEqual(diff, 0.0)

    def test_the_minimum_variance_point_has_the_lowest_volatility(self) -> None:
        weights = minimum_variance_portfolio(SIGMA)
        minimum = math.sqrt(7.0 / 22000.0 * 252.0)
        targets = (*(0.05 + 0.005 * step for step in range(11)), 7.0 / 110.0)
        points = efficient_frontier(MU, SIGMA, targets)
        self.assertAlmostEqual(points[-1].volatility, minimum, places=12)
        for point in points[:-1]:
            self.assertGreaterEqual(point.volatility, points[-1].volatility)
        self.assertEqual(len(weights), len(points[-1].weights))

    def test_two_asset_frontier_weights_are_pinned_by_the_constraints(self) -> None:
        # With two assets the equality constraints leave nothing to
        # minimize: w_A = (0.10 - target) / 0.05 analytically.
        targets = (0.055, 0.07, 0.095)
        points = efficient_frontier(MU, SIGMA, targets)
        for target, point in zip(targets, points, strict=True):
            self.assertAlmostEqual(point.weights[0], (0.10 - target) / 0.05, places=9)
            self.assertAlmostEqual(point.expected_return, target, places=12)

    def test_unconstrained_targets_beyond_the_asset_range_use_leverage(self) -> None:
        # 0.05 w_A + 0.10 w_B = 0.12 with w_A + w_B = 1 needs
        # w = (-0.4, 1.4): a short position, legal without bounds.
        (point,) = efficient_frontier(MU, SIGMA, (0.12,))
        self.assertAlmostEqual(point.weights[0], -0.4, places=9)
        self.assertAlmostEqual(point.weights[1], 1.4, places=9)
        self.assertAlmostEqual(math.fsum(point.weights), 1.0, places=12)

    def test_long_only_weights_are_never_negative_and_sum_to_one(self) -> None:
        targets = (-0.4, -0.2, 0.0, 0.05, 0.09)
        points = efficient_frontier(MU_THREE, SIGMA_THREE, targets, long_only=True)
        for target, point in zip(targets, points, strict=True):
            for weight in point.weights:
                self.assertGreaterEqual(weight, 0.0)
                self.assertLessEqual(weight, 1.0 + 1e-9)
            self.assertAlmostEqual(math.fsum(point.weights), 1.0, places=9)
            self.assertAlmostEqual(point.expected_return, target, places=9)

    def test_a_deeply_negative_asset_gets_no_weight_at_high_targets(self) -> None:
        # At a target near the best asset's 0.10, holding the -50% asset
        # would only force more leverage elsewhere; long-only it drops
        # to exactly zero.
        (point,) = efficient_frontier(MU_THREE, SIGMA_THREE, (0.09,), long_only=True)
        self.assertEqual(point.weights[2], 0.0)
        self.assertAlmostEqual(point.weights[0] + point.weights[1], 1.0, places=12)

    def test_long_only_never_beats_the_unconstrained_frontier(self) -> None:
        targets = (0.0, 0.05, 0.09)
        bounded = efficient_frontier(MU_THREE, SIGMA_THREE, targets, long_only=True)
        free = efficient_frontier(MU_THREE, SIGMA_THREE, targets)
        for bounded_point, free_point in zip(bounded, free, strict=True):
            self.assertGreaterEqual(bounded_point.volatility + 1e-12, free_point.volatility)

    def test_long_only_exclusion_falls_back_to_the_remaining_assets(self) -> None:
        # Unconstrained, the correlated volatile asset is shorted.
        # Long-only it drops to zero, and what remains is exactly the
        # two-asset hand fixture — weights (8/11, 0, 3/11).
        unconstrained = minimum_variance_portfolio(SIGMA_SHORT)
        self.assertLess(unconstrained[1], 0.0)
        bounded = minimum_variance_portfolio(SIGMA_SHORT, long_only=True)
        self.assertAlmostEqual(bounded[0], 8.0 / 11.0, places=9)
        self.assertAlmostEqual(bounded[1], 0.0, places=9)
        self.assertAlmostEqual(bounded[2], 3.0 / 11.0, places=9)

    def test_equal_expected_returns_admit_their_common_value(self) -> None:
        # The return constraint is redundant, so the frontier point is
        # simply the minimum-variance portfolio.
        (point,) = efficient_frontier((0.07, 0.07), SIGMA, (0.07,))
        self.assertAlmostEqual(point.weights[0], 8.0 / 11.0, places=9)
        self.assertAlmostEqual(point.weights[1], 3.0 / 11.0, places=9)


class EfficientBranchTests(unittest.TestCase):
    def test_points_below_the_minimum_variance_return_are_flagged_dominated(self) -> None:
        # Boundary by hand: Sigma^-1 1 is proportional to
        # (0.0008, 0.0003), so the minimum-variance weights are
        # (8/11, 3/11) and the boundary return is
        # (8 x 0.05 + 3 x 0.10) / 11 = 0.7/11 = 7/110. Targets below it
        # are the dominated lower branch — for each there is a portfolio
        # with the same risk and strictly higher return — and targets at
        # or above it are the efficient frontier proper.
        targets = (0.05, 0.06, MINIMUM_VARIANCE_RETURN, 0.07, 0.08, 0.12)
        points = efficient_frontier(MU, SIGMA, targets)
        flags = tuple(point.efficient for point in points)
        self.assertEqual(flags, (False, False, True, True, True, True))

    def test_the_minimum_variance_return_is_the_boundary(self) -> None:
        # Digit for digit: 7/110 = 0.0636363636..., i.e. 0.063636 at six
        # places, and the closed-form minimum-variance portfolio attains
        # exactly that return with the supplied MU.
        self.assertEqual(round(MINIMUM_VARIANCE_RETURN, 6), 0.063636)
        weights = minimum_variance_portfolio(SIGMA)
        attained = math.fsum(w * m for w, m in zip(weights, MU, strict=True))
        self.assertAlmostEqual(attained, MINIMUM_VARIANCE_RETURN, places=12)
        # Targeting the boundary itself reproduces the minimum-variance
        # portfolio, which nothing dominates: efficient. A hair below —
        # 1e-6, far past the 1e-8 solver tolerance — the minimum-variance
        # portfolio has the same or less risk and strictly more return:
        # dominated.
        at_boundary, below = efficient_frontier(
            MU, SIGMA, (MINIMUM_VARIANCE_RETURN, MINIMUM_VARIANCE_RETURN - 1e-6)
        )
        self.assertTrue(at_boundary.efficient)
        self.assertFalse(below.efficient)

    def test_the_long_only_boundary_uses_the_long_only_minimum(self) -> None:
        # Long-only, SIGMA_SHORT's minimum-variance portfolio excludes
        # the middle asset — weights (8/11, 0, 3/11), asserted elsewhere
        # — so with MU_SHORT the long-only boundary is again
        # (8 x 0.05 + 3 x 0.10) / 11 = 7/110 = 0.063636. Unconstrained,
        # solving Sigma x = 1 by hand (in units of 1e-4: eliminate to
        # 99.5 x_A = 56) gives weights (112/79, -48/79, 15/79), whose
        # return is (112 x 0.05 - 48 x 0.10 + 15 x 0.10) / 79 = 2.3/79
        # = 0.029114. A boundary computed under the wrong constraint set
        # would call the long-only 0.06 point efficient; it is dominated.
        targets = (0.06, MINIMUM_VARIANCE_RETURN, 0.08)
        bounded = efficient_frontier(MU_SHORT, SIGMA_SHORT, targets, long_only=True)
        self.assertEqual(tuple(point.efficient for point in bounded), (False, True, True))
        # The same targets all sit above the unconstrained boundary
        # 0.029114, so unconstrained they are all efficient.
        free = efficient_frontier(MU_SHORT, SIGMA_SHORT, targets)
        self.assertEqual(tuple(point.efficient for point in free), (True, True, True))

    def test_equal_expected_returns_make_the_only_reachable_point_efficient(self) -> None:
        # With every expected return equal, the one reachable target is
        # the minimum-variance return itself: the boundary, efficient.
        (point,) = efficient_frontier((0.07, 0.07), SIGMA, (0.07,))
        self.assertTrue(point.efficient)

    def test_the_efficient_flag_matches_the_volatility_shape(self) -> None:
        # The dominated branch is exactly where volatility falls as the
        # target rises: on a grid straddling the boundary, the flag
        # flips from False to True exactly once, at the first target
        # >= 7/110.
        targets = tuple(0.05 + 0.005 * step for step in range(11))
        points = efficient_frontier(MU, SIGMA, targets)
        expected = tuple(target >= MINIMUM_VARIANCE_RETURN for target in targets)
        self.assertEqual(tuple(point.efficient for point in points), expected)
        self.assertIn(False, expected)
        self.assertIn(True, expected)


def scaled(covariance: Sequence[Sequence[float]], factor: float) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(value * factor for value in row) for row in covariance)


def solve_exactly(rows: list[list[Fraction]]) -> list[Fraction] | None:
    """Gauss-Jordan on an augmented matrix; None when it is singular."""

    size = len(rows)
    for column in range(size):
        pivot = next((row for row in range(column, size) if rows[row][column] != 0), None)
        if pivot is None:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        rows[column] = [value / rows[column][column] for value in rows[column]]
        for row in range(size):
            factor = rows[row][column]
            if row != column and factor != 0:
                rows[row] = [
                    value - factor * other
                    for value, other in zip(rows[row], rows[column], strict=True)
                ]
    return [row[size] for row in rows]


def exact_equality_minimum(
    covariance: Sequence[Sequence[float]],
    held: Sequence[int],
    constraints: Sequence[tuple[Sequence[Fraction], Fraction]],
) -> list[Fraction] | None:
    """Minimum variance over the held assets, from the Lagrange system.

    Each constraint is a row of coefficients over all assets and its
    level. The answer has one weight per asset, zero when not held.
    """

    size, extra = len(held), len(constraints)
    rows = [
        [Fraction(covariance[i][j]) for j in held]
        + [row[i] for row, _ in constraints]
        + [Fraction()]
        for i in held
    ]
    rows += [[row[i] for i in held] + [Fraction()] * extra + [level] for row, level in constraints]
    solution = solve_exactly(rows)
    if solution is None:
        return None
    weights = [Fraction()] * len(covariance)
    for index, value in zip(held, solution[:size], strict=True):
        weights[index] = value
    return weights


def exact_long_only_minimum(
    covariance: Sequence[Sequence[float]],
    expected_returns: Sequence[float] = (),
    target: float | None = None,
) -> list[Fraction]:
    """The long-only minimum, by solving every subset of held assets.

    The assets that the minimum holds solve their own system without
    bounds, so the best subset answer without a short weight is the
    minimum. A subset whose returns all equal the target needs the
    budget alone; its system with both constraints is singular.
    """

    count = len(covariance)
    budget = ([Fraction(1)] * count, Fraction(1))
    best: tuple[Fraction, list[Fraction]] | None = None
    for size in range(1, count + 1):
        for held in combinations(range(count), size):
            constraints = [budget]
            if target is not None and any(expected_returns[i] != target for i in held):
                constraints.append(
                    ([Fraction(value) for value in expected_returns], Fraction(target))
                )
            weights = exact_equality_minimum(covariance, held, constraints)
            if weights is None or min(weights) < 0:
                continue
            variance = sum(
                (weights[i] * weights[j] * Fraction(covariance[i][j]) for i in held for j in held),
                Fraction(),
            )
            if best is None or variance < best[0]:
                best = (variance, weights)
    if best is None:
        raise AssertionError("no subset of the assets reaches the target")
    return best[1]


def daily_covariance(
    volatilities: Sequence[float], correlations: Sequence[float]
) -> tuple[tuple[float, ...], ...]:
    """From annual volatilities and the correlations above the diagonal, row by row."""

    count = len(volatilities)
    covariance = [[0.0] * count for _ in range(count)]
    for i, volatility in enumerate(volatilities):
        covariance[i][i] = volatility * volatility / 252.0
    for (i, j), correlation in zip(combinations(range(count), 2), correlations, strict=True):
        value = correlation * (volatilities[i] * volatilities[j]) / 252.0
        covariance[i][j] = covariance[j][i] = value
    return tuple(tuple(row) for row in covariance)


def random_assets(
    generator: random.Random, lowest: float, highest: float, count: int = 3
) -> tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]:
    """A daily covariance with annual volatilities in the range, and returns."""

    factors = [[generator.gauss(0.0, 1.0) for _ in range(count + 1)] for _ in range(count)]
    lengths = [math.hypot(*row) for row in factors]
    volatilities = [generator.uniform(lowest, highest) / math.sqrt(252.0) for _ in range(count)]
    covariance = [[0.0] * count for _ in range(count)]
    for i in range(count):
        for j in range(i + 1):
            product = math.fsum(a * b for a, b in zip(factors[i], factors[j], strict=True))
            value = product / (lengths[i] * lengths[j]) * volatilities[i] * volatilities[j]
            covariance[i][j] = covariance[j][i] = value
    returns = tuple(round(generator.uniform(-0.05, 0.15), 4) for _ in range(count))
    return tuple(tuple(row) for row in covariance), returns


class MinimumTests(unittest.TestCase):
    """The answer is the minimum, whatever the size of the variances."""

    def assert_weights(
        self, weights: Sequence[float], expected: Sequence[Fraction | float], places: int = 9
    ) -> None:
        for weight, value in zip(weights, expected, strict=True):
            self.assertAlmostEqual(weight, float(value), places=places)

    def test_scaling_the_covariance_moves_neither_weights_nor_flags(self) -> None:
        # The documented fixture. 1e-4 means annual volatilities of 0.32%
        # and 0.48%. The targets straddle the boundary 7/110 = 0.0636...
        targets = (0.055, 0.0636, MINIMUM_VARIANCE_RETURN, 0.0637, 0.07, 0.075, 0.09)
        flags = (False, False, True, True, True, True, True)
        for factor in (1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4):
            for long_only in (False, True):
                with self.subTest(factor=factor, long_only=long_only):
                    sigma = scaled(SIGMA, factor)
                    minimum = minimum_variance_portfolio(sigma, long_only=long_only)
                    self.assert_weights(minimum, (8 / 11, 3 / 11), places=12)
                    points = efficient_frontier(MU, sigma, targets, long_only=long_only)
                    for target, point in zip(targets, points, strict=True):
                        first = (0.10 - target) / 0.05
                        self.assert_weights(point.weights, (first, 1.0 - first), places=12)
                    self.assertEqual(tuple(point.efficient for point in points), flags)

    def test_a_target_that_holds_three_assets(self) -> None:
        # Two constraints leave one free direction, (-11, 10, 1). The
        # minimum along it is (989/1427, 803/2854, 73/2854). No weight
        # is negative, so the bounds change nothing.
        for long_only in (False, True):
            with self.subTest(long_only=long_only):
                (point,) = efficient_frontier(MU_THREE, SIGMA_THREE, (0.05,), long_only=long_only)
                self.assert_weights(point.weights, (989 / 1427, 803 / 2854, 73 / 2854), places=12)

    def test_long_only_matches_every_subset_solved_exactly(self) -> None:
        generator = random.Random(58)  # noqa: S311 - reproducible fixture, not cryptography
        for lowest, highest in ((0.01, 0.03), (0.03, 0.08), (0.08, 0.40), (0.01, 0.40)):
            for case in range(40):
                covariance, returns = random_assets(generator, lowest, highest)
                minimum = exact_long_only_minimum(covariance)
                boundary = sum(
                    (w * Fraction(value) for w, value in zip(minimum, returns, strict=True)),
                    Fraction(),
                )
                # Inside the range, at an asset's own return, and at both edges.
                inside = generator.uniform(min(returns), max(returns))
                targets = (inside, *sorted(returns))
                with self.subTest(lowest=lowest, highest=highest, case=case):
                    self.assert_weights(
                        minimum_variance_portfolio(covariance, long_only=True), minimum, places=8
                    )
                    points = efficient_frontier(returns, covariance, targets, long_only=True)
                    for target, point in zip(targets, points, strict=True):
                        exact = exact_long_only_minimum(covariance, returns, target)
                        self.assert_weights(point.weights, exact, places=8)
                        self.assertEqual(point.efficient, Fraction(target) >= boundary)

    def test_six_assets_match_every_subset_solved_exactly(self) -> None:
        # With six assets the search often adds one that it has to drop
        # again, which three assets rarely need.
        generator = random.Random(6)  # noqa: S311 - reproducible fixture, not cryptography
        for case in range(20):
            covariance, returns = random_assets(generator, 0.01, 0.40, count=6)
            target = generator.uniform(min(returns), max(returns))
            with self.subTest(case=case):
                (point,) = efficient_frontier(returns, covariance, (target,), long_only=True)
                exact = exact_long_only_minimum(covariance, returns, target)
                self.assert_weights(point.weights, exact, places=8)

    def test_an_unbounded_target_matches_its_exact_linear_system(self) -> None:
        generator = random.Random(85)  # noqa: S311 - reproducible fixture, not cryptography
        for lowest, highest in ((0.01, 0.03), (0.01, 0.40)):
            for case in range(40):
                covariance, returns = random_assets(generator, lowest, highest)
                target = generator.uniform(-0.10, 0.20)
                exact = exact_equality_minimum(
                    covariance,
                    range(3),
                    [
                        ([Fraction(1)] * 3, Fraction(1)),
                        ([Fraction(value) for value in returns], Fraction(target)),
                    ],
                )
                with self.subTest(lowest=lowest, highest=highest, case=case):
                    assert exact is not None
                    (point,) = efficient_frontier(returns, covariance, (target,))
                    self.assert_weights(point.weights, exact, places=8)

    def test_a_near_cash_asset_beside_ordinary_ones(self) -> None:
        # Annual volatilities from 0.01% down to 0.0001% beside 11% to
        # 36%. A scale per asset in the linear system loses digits here.
        returns = (0.028, 0.028, 0.023, 0.021)
        for cash in (1e-4, 1e-5, 1e-6):
            covariance = daily_covariance(
                (cash, 0.11, 0.24, 0.36), (-0.07, 0.09, -0.1, 0.6, 0.6, 0.6)
            )
            for target in (0.02, 0.022, 0.026, 0.028, 0.03, 0.05):
                exact = exact_equality_minimum(
                    covariance,
                    range(4),
                    [
                        ([Fraction(1)] * 4, Fraction(1)),
                        ([Fraction(value) for value in returns], Fraction(target)),
                    ],
                )
                with self.subTest(cash=cash, target=target, long_only=False):
                    assert exact is not None
                    (point,) = efficient_frontier(returns, covariance, (target,))
                    self.assert_weights(point.weights, exact, places=12)
                if min(returns) <= target <= max(returns):
                    with self.subTest(cash=cash, target=target, long_only=True):
                        (point,) = efficient_frontier(
                            returns, covariance, (target,), long_only=True
                        )
                        exact = exact_long_only_minimum(covariance, returns, target)
                        self.assert_weights(point.weights, exact, places=12)

    def test_a_tiny_weight_in_a_volatile_asset_is_solved(self) -> None:
        # The minimum is nearly all in the assets at 0.01% or 0.02%. The
        # others hold 3e-6 to 3e-4 each. Rounding of 1e-16 in such a
        # weight, times its variance, is enough to fail the check.
        cases = (
            ((0.2, 0.0001, 0.8), (-0.7, 0.3, -0.6)),
            ((0.8, 0.4, 0.0002), (-0.2, -0.6, -0.2)),
            ((0.8, 0.4, 0.0001, 0.0001), (0.4, -0.2, 0.0, -0.1, -0.3, -0.8)),
        )
        for volatilities, correlations in cases:
            covariance = daily_covariance(volatilities, correlations)
            with self.subTest(volatilities=volatilities):
                weights = minimum_variance_portfolio(covariance, long_only=True)
                self.assert_weights(weights, exact_long_only_minimum(covariance), places=12)

    def test_an_unbounded_target_needs_no_iterative_solver(self) -> None:
        with mock.patch.object(frontier, "_solve_qp", side_effect=AssertionError("called")):
            (point,) = efficient_frontier(MU_THREE, SIGMA_THREE, (0.05,))
        self.assert_weights(point.weights, (989 / 1427, 803 / 2854, 73 / 2854), places=12)

    def test_a_feasible_answer_that_is_not_the_minimum_is_refused(self) -> None:
        # Both are portfolios that meet their constraints. The second
        # returns 0.05 without its third asset.
        with (
            mock.patch.object(frontier, "_solve_qp", return_value=np.array([0.5, 0.5])),
            self.assertRaisesRegex(ValueError, "not the minimum"),
        ):
            minimum_variance_portfolio(SIGMA, long_only=True)
        minimum = np.array(minimum_variance_portfolio(SIGMA_THREE, long_only=True))
        with (
            mock.patch.object(
                frontier, "_solve_qp", side_effect=(minimum, np.array([1.0, 0.0, 0.0]))
            ),
            self.assertRaisesRegex(ValueError, "not the minimum"),
        ):
            efficient_frontier(MU_THREE, SIGMA_THREE, (0.05,), long_only=True)

    def test_the_check_refuses_at_its_stated_tolerance(self) -> None:
        # Moving d from A to B leaves the first-order condition short by
        # 0.0003 d, against a variance of 7/22000: 0.943 d as a fraction.
        # The stated tolerance is 1e-10.
        for shift, refused in ((1e-11, False), (5e-11, False), (2e-10, True), (1e-6, True)):
            for factor in (1e-4, 1.0):
                answer = np.array([8 / 11 - shift, 3 / 11 + shift])
                with (
                    self.subTest(shift=shift, factor=factor),
                    mock.patch.object(frontier, "_solve_qp", return_value=answer),
                ):
                    if refused:
                        with self.assertRaisesRegex(ValueError, "not the minimum"):
                            minimum_variance_portfolio(scaled(SIGMA, factor), long_only=True)
                    else:
                        minimum_variance_portfolio(scaled(SIGMA, factor), long_only=True)

    def test_an_answer_that_misses_its_constraints_is_refused(self) -> None:
        cases = (
            ("_equality_minimum", False, (0.4, 0.6 + 1e-6), "weights sum to"),
            ("_equality_minimum", False, (0.41, 0.59), "missed the target"),
            ("_solve_qp", True, (0.4, 0.6 + 1e-6), "weights sum to"),
            ("_solve_qp", True, (0.41, 0.59), "missed the target"),
        )
        for name, long_only, answer, message in cases:
            with (
                self.subTest(name=name, message=message),
                mock.patch.object(frontier, name, return_value=np.array(answer)),
                mock.patch.object(
                    frontier, "_minimum_variance_weights", return_value=np.array([8 / 11, 3 / 11])
                ),
                self.assertRaisesRegex(ValueError, message),
            ):
                efficient_frontier(MU, SIGMA, (0.08,), long_only=long_only)
        with (
            mock.patch.object(frontier, "_solve_qp", return_value=np.array([1.4, -0.4])),
            self.assertRaisesRegex(ValueError, "negative long-only weight"),
        ):
            minimum_variance_portfolio(SIGMA, long_only=True)

    def test_an_edge_shared_by_two_assets_is_minimized_between_them(self) -> None:
        # At the highest return the second and third asset are the choice
        # left. Their covariance [[9, 1], [1, 16]]e-4 gives (15/23, 8/23).
        for factor in (1e-4, 1.0):
            with self.subTest(factor=factor):
                (point,) = efficient_frontier(
                    (0.05, 0.10, 0.10), scaled(SIGMA_THREE, factor), (0.10,), long_only=True
                )
                self.assertEqual(point.weights[0], 0.0)
                self.assert_weights(point.weights, (0.0, 15 / 23, 8 / 23), places=12)

    def test_an_edge_held_by_one_asset_is_that_asset(self) -> None:
        for target, expected in ((-0.50, (0.0, 0.0, 1.0)), (0.10, (0.0, 1.0, 0.0))):
            (point,) = efficient_frontier(MU_THREE, SIGMA_THREE, (target,), long_only=True)
            self.assertEqual(point.weights, expected)

    def test_equal_expected_returns_give_the_minimum_variance_portfolio(self) -> None:
        exact = exact_long_only_minimum(SIGMA_THREE)
        for factor in (1e-4, 1.0):
            for long_only in (False, True):
                with self.subTest(factor=factor, long_only=long_only):
                    (point,) = efficient_frontier(
                        (0.07, 0.07, 0.07),
                        scaled(SIGMA_THREE, factor),
                        (0.07,),
                        long_only=long_only,
                    )
                    self.assert_weights(point.weights, exact, places=12)
                    self.assertTrue(point.efficient)

    def test_a_near_singular_hedge_is_still_solved(self) -> None:
        # Volatilities 2% and 3% a day at correlation -(1 - 1e-9). The
        # hedge (0.6, 0.4) leaves a variance near 3e-13, so rounding in
        # the covariances is large beside it. It must not be refused.
        cross = -0.0006 * (1.0 - 1e-9)
        covariance = ((0.0004, cross), (cross, 0.0009))
        self.assert_weights(
            minimum_variance_portfolio(covariance, long_only=True), (0.6, 0.4), places=6
        )
        (point,) = efficient_frontier(MU, covariance, (0.08,), long_only=True)
        self.assert_weights(point.weights, (0.4, 0.6), places=12)
        self.assertIsNotNone(point.conditioning_warning)

    def test_an_indefinite_covariance_is_refused_at_a_small_scale_too(self) -> None:
        # The first-order conditions prove a minimum when the matrix is
        # positive definite. At this scale the negative eigenvalue is
        # above the absolute floor of the shared validation.
        bad = scaled(((0.0001, 0.0004), (0.0004, 0.0009)), 1e-8)
        for long_only in (False, True):
            with (
                self.subTest(long_only=long_only),
                self.assertRaisesRegex(ValueError, "not positive definite"),
            ):
                efficient_frontier(MU, bad, (0.08,), long_only=long_only)


class ValidationTests(unittest.TestCase):
    def test_covariance_must_have_at_least_two_assets(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            minimum_variance_portfolio(((0.0004,),))

    def test_covariance_must_be_square(self) -> None:
        with self.assertRaisesRegex(ValueError, "square"):
            minimum_variance_portfolio(((0.0004, 0.0001), (0.0001, 0.0009, 0.0)))

    def test_covariance_entries_must_be_finite_numbers(self) -> None:
        for bad in (math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "finite"):
                minimum_variance_portfolio(((0.0004, bad), (bad, 0.0009)))
        with self.assertRaisesRegex(ValueError, "not a number"):
            minimum_variance_portfolio(((True, 0.0001), (0.0001, 0.0009)))

    def test_covariance_must_be_symmetric(self) -> None:
        with self.assertRaisesRegex(ValueError, "symmetric"):
            minimum_variance_portfolio(((0.0004, 0.0002), (0.0001, 0.0009)))

    def test_covariance_rejects_negative_variances(self) -> None:
        with self.assertRaisesRegex(ValueError, "negative"):
            minimum_variance_portfolio(((-0.0004, 0.0001), (0.0001, 0.0009)))

    def test_singular_covariance_is_rejected(self) -> None:
        # The second row is exactly half the first: det = 0, condition
        # number infinite. The conditioning gate refuses it at entry,
        # before any solve could run.
        with self.assertRaisesRegex(ValueError, "singular"):
            minimum_variance_portfolio(((0.0004, 0.0002), (0.0002, 0.0001)))

    def test_indefinite_covariance_is_rejected_at_entry(self) -> None:
        # Eigenvalues -6.57e-5 and 1.07e-3: not a covariance matrix.
        # Formerly this reached the closed form and failed only at the
        # 1'Sigma^-1 1 > 0 guard; the eigenvalue validation now rejects
        # it before any solve, naming the offending eigenvalue.
        with self.assertRaisesRegex(ValueError, "not positive semidefinite.*smallest eigenvalue"):
            minimum_variance_portfolio(((0.0001, 0.0004), (0.0004, 0.0009)))

    def test_the_frontier_rejects_an_indefinite_covariance_at_entry(self) -> None:
        # The same eigenvalues with the off-diagonal sign flipped.
        # Formerly this survived until a portfolio variance came out
        # negative near the 0.064 target; it is now rejected before the
        # solver ever sees it. The variance guard stays in the code as
        # defense in depth.
        bad = ((0.0001, -0.0004), (-0.0004, 0.0009))
        with self.assertRaisesRegex(ValueError, "not positive semidefinite.*smallest eigenvalue"):
            efficient_frontier(MU, bad, (0.064,))

    def test_expected_returns_must_match_the_matrix(self) -> None:
        with self.assertRaisesRegex(ValueError, "3 expected returns"):
            efficient_frontier((0.05, 0.10, 0.15), SIGMA, (0.08,))
        with self.assertRaisesRegex(ValueError, "finite"):
            efficient_frontier((0.05, math.nan), SIGMA, (0.08,))

    def test_targets_must_be_finite_and_nonempty(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one target"):
            efficient_frontier(MU, SIGMA, ())
        with self.assertRaisesRegex(ValueError, "finite"):
            efficient_frontier(MU, SIGMA, (0.08, math.inf))

    def test_long_only_rejects_targets_outside_the_asset_range(self) -> None:
        for target in (0.04, 0.11):
            with self.assertRaisesRegex(ValueError, "unreachable long-only"):
                efficient_frontier(MU, SIGMA, (target,), long_only=True)

    def test_equal_expected_returns_reach_only_their_common_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "no combination"):
            efficient_frontier((0.07, 0.07), SIGMA, (0.08,))

    def test_annualized_mean_returns_requires_aligned_series(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            annualized_mean_returns((SERIES_A,))
        shorter = PriceSeries("BBB", DATES[:4], SERIES_B.prices[:4])
        with self.assertRaisesRegex(ValueError, "not on the same date grid"):
            annualized_mean_returns((SERIES_A, shorter))


# Two equal-variance assets at correlation rho have eigenvalues
# v(1 - rho) and v(1 + rho), so cond2 = (1 + rho) / (1 - rho): 2e9 at
# rho = 1 - 1e-9 (warn band) and 2e13 at rho = 1 - 1e-13 (refuse band).
NEAR_SINGULAR = (
    (0.0004, 0.0004 * (1.0 - 1e-9)),
    (0.0004 * (1.0 - 1e-9), 0.0004),
)
BEYOND_REFUSAL = (
    (0.0004, 0.0004 * (1.0 - 1e-13)),
    (0.0004 * (1.0 - 1e-13), 0.0004),
)


class ConditioningTests(unittest.TestCase):
    def test_a_well_conditioned_frontier_point_carries_its_condition_number(self) -> None:
        # SIGMA's eigenvalues are (13 +/- sqrt(29))e-4 / 2, so cond2 is
        # (13 + sqrt(29)) / (13 - sqrt(29)) = (99 + 13 sqrt(29)) / 70.
        (point,) = efficient_frontier(MU, SIGMA, (0.08,))
        expected = (99.0 + 13.0 * math.sqrt(29.0)) / 70.0
        self.assertAlmostEqual(point.condition_number, expected, places=12)
        self.assertIsNone(point.conditioning_warning)

    def test_every_point_of_one_frontier_shares_the_diagnosis(self) -> None:
        targets = (0.055, 0.07, 0.095)
        points = efficient_frontier(MU, SIGMA, targets)
        for point in points:
            self.assertEqual(point.condition_number, points[0].condition_number)
            self.assertIsNone(point.conditioning_warning)

    def test_a_near_singular_covariance_warns_but_proceeds(self) -> None:
        # cond2 = 2e9 sits above the warn limit and below the refuse
        # limit: the solve proceeds — equal variances pin the
        # minimum-variance weights at (0.5, 0.5) — and the warning is
        # carried on the result instead of being printed or dropped.
        # The loose tolerance is the warning made visible: at cond2
        # = 2e9 the solve really does return 0.5 only to ~8 digits.
        weights = minimum_variance_portfolio(NEAR_SINGULAR)
        self.assertAlmostEqual(weights[0], 0.5, places=6)
        self.assertAlmostEqual(weights[1], 0.5, places=6)
        (point,) = efficient_frontier(MU, NEAR_SINGULAR, (0.08,))
        self.assertGreater(point.condition_number, CONDITION_NUMBER_WARN_LIMIT)
        self.assertLess(point.condition_number, CONDITION_NUMBER_REFUSE_LIMIT)
        self.assertIsNotNone(point.conditioning_warning)
        self.assertIn("condition number", point.conditioning_warning or "")

    def test_an_extreme_condition_number_is_refused(self) -> None:
        # cond2 = 2e13 exceeds the refuse limit: solving would amplify
        # relative input noise by thirteen orders of magnitude, so both
        # entry points refuse instead of returning noise as weights.
        with self.assertRaisesRegex(ValueError, "condition number"):
            minimum_variance_portfolio(BEYOND_REFUSAL)
        with self.assertRaisesRegex(ValueError, "condition number"):
            efficient_frontier(MU, BEYOND_REFUSAL, (0.08,))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
