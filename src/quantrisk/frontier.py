"""Minimum-variance and efficient-frontier portfolios.

Everything here is plain Markowitz mean-variance machinery over two
caller-supplied inputs: a vector of expected *annual* returns and the
*daily* sample covariance matrix from
:func:`~quantrisk.portfolio.covariance_matrix`. Volatilities are
annualized inside with the usual 252-day convention; scaling the
objective by a positive constant never moves a minimizer, so the daily
matrix can be optimized directly and only the reported volatility needs
the factor.

Expected returns are deliberately an explicit argument, never a
default. The obvious candidate — the historical mean return, offered
here as :func:`annualized_mean_returns` — is a notoriously noisy
estimator: its standard error is the volatility divided by the square
root of the sample size, which for daily equity data is roughly the
size of the mean itself over any realistic window. Feeding historical
means into a frontier is therefore a modelling decision the caller must
make visibly, not something this module smuggles in.

The unconstrained minimum-variance portfolio has a closed form. With
the sum-to-one constraint alone, the Lagrangian condition is
``Σw = λ1``, so the weights are ``Σ⁻¹1`` rescaled to sum to one. The
implementation calls :func:`numpy.linalg.solve` on that linear system
rather than forming ``Σ⁻¹`` explicitly: an explicit inverse costs more,
loses accuracy roughly with the square of the matrix's condition
number, and is never needed when only ``Σ⁻¹1`` is wanted.

A target return without bounds is a linear system too. Two equality
constraints leave the Lagrange conditions ``Σw = λ1 + νμ``,
``1'w = 1`` and ``μ'w = target``, solved together (Boyd and
Vandenberghe, *Convex Optimization*, section 10.1.1). The matrix is
divided by its largest variance first, so the size of the variances
does not matter, and the solution is refined once.

Long-only bounds need a search for the assets to hold. An active-set
method (Nocedal and Wright, *Numerical Optimization*, section 16.5)
solves the same linear system on the held assets, drops those that
would go short, and adds assets while the first-order condition says
the variance can still fall. The answer is then checked: it must sum
to one, meet the target, hold no short position, and satisfy the
first-order condition of the minimum within
:data:`OPTIMALITY_TOLERANCE`. An answer that fails is refused.

A target-return sweep is not the efficient frontier by itself. Targets
below the minimum-variance return produce dominated portfolios — same
risk available with strictly more return — so every
:class:`FrontierPoint` carries an ``efficient`` flag separating the
efficient upper branch from the dominated lower one, with the boundary
computed under the same constraint set as the sweep.

Every covariance entering this module runs through the shared
:func:`~quantrisk.portfolio.validate_covariance` path first, so an
asymmetric or indefinite matrix is rejected at entry with its
eigenvalue named. Because both solvers pass the matrix through a
linear solve — which amplifies relative input noise by the matrix's
condition number — a matrix conditioned beyond
:data:`~quantrisk.portfolio.CONDITION_NUMBER_REFUSE_LIMIT` is refused
outright, and one beyond
:data:`~quantrisk.portfolio.CONDITION_NUMBER_WARN_LIMIT` proceeds with
a ``conditioning_warning`` carried on every resulting
:class:`FrontierPoint`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from quantrisk._validation import require_finite_numbers
from quantrisk.metrics import TRADING_DAYS_PER_YEAR
from quantrisk.portfolio import (
    CONDITION_NUMBER_REFUSE_LIMIT,
    CovarianceDiagnostics,
    _validate_aligned,
    validate_covariance,
)
from quantrisk.series import PriceSeries

#: Absolute tolerance on the weight sum and on the attained return, and
#: on the comparison behind the ``efficient`` flag. An answer past it
#: does not meet its constraints and is rejected.
SOLVER_TOLERANCE = 1e-8

#: Tolerance on the first-order condition of a long-only minimum, as a
#: fraction of the portfolio's variance. An answer within it has a
#: volatility at most about this fraction above the minimum. Being a
#: fraction, it does not depend on the size of the variances.
OPTIMALITY_TOLERANCE = 1e-10


@dataclass(frozen=True, slots=True)
class FrontierPoint:
    """One portfolio from a frontier sweep — efficient or dominated.

    ``weights`` are fractions summing to one, in asset order.
    ``expected_return`` is the annual expected return actually attained
    (equal to the requested target up to solver tolerance) and
    ``volatility`` is annualized with the 252-day convention.
    ``efficient`` is ``True`` when the point's expected return is at or
    above (within :data:`SOLVER_TOLERANCE`) the minimum-variance
    return under the sweep's own constraint set; points below it are
    the dominated lower branch — for each there is a portfolio with
    the same risk and strictly higher return — and only the
    ``efficient`` points form the efficient frontier.
    ``condition_number`` is the covariance matrix's 2-norm condition
    number and ``conditioning_warning`` its disclosure when that number
    exceeds :data:`~quantrisk.portfolio.CONDITION_NUMBER_WARN_LIMIT`
    (``None`` otherwise); both describe the input matrix, so every
    point of one :func:`efficient_frontier` call carries the same pair.
    """

    weights: tuple[float, ...]
    expected_return: float
    volatility: float
    efficient: bool
    condition_number: float
    conditioning_warning: str | None


def _solvable_covariance(
    covariance: Sequence[Sequence[float]],
) -> tuple[npt.NDArray[np.float64], CovarianceDiagnostics]:
    """Validate a covariance for use in a linear solve, or refuse.

    Runs the shared entry validation, then applies this module's
    stricter standard: a solve against a matrix with 2-norm condition
    number beyond
    :data:`~quantrisk.portfolio.CONDITION_NUMBER_REFUSE_LIMIT`
    amplifies relative input noise by that factor, so the weights it
    would produce are noise presented as precision, and refusing beats
    returning them. The matrix must also be positive definite: without
    that the first-order conditions do not prove a minimum. The shared
    validation has an absolute floor, which a small indefinite matrix
    can pass.
    """

    diagnostics = validate_covariance(covariance)
    if diagnostics.condition_number > CONDITION_NUMBER_REFUSE_LIMIT:
        raise ValueError(
            "covariance matrix is numerically singular: its 2-norm condition number "
            f"{diagnostics.condition_number:.3e} exceeds "
            f"{CONDITION_NUMBER_REFUSE_LIMIT:.0e}, so solved weights would amplify "
            "relative input noise by that factor; remove the redundant asset or "
            "shrink the covariance estimate"
        )
    if diagnostics.smallest_eigenvalue <= 0.0:
        raise ValueError(
            "covariance matrix is not positive definite: its smallest eigenvalue is "
            f"{diagnostics.smallest_eigenvalue!r}, so it has no minimum-variance portfolio"
        )
    matrix = np.array([tuple(row) for row in covariance], dtype=np.float64)
    return matrix, diagnostics


def _validate_expected_returns(
    expected_returns: Sequence[float], size: int
) -> npt.NDArray[np.float64]:
    values = tuple(expected_returns)
    if len(values) != size:
        raise ValueError(
            f"got {len(values)} expected returns for a {size}-asset covariance matrix"
        )
    return np.array(require_finite_numbers(values, "expected return"), dtype=np.float64)


def _annualized_volatility(
    matrix: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> float:
    variance = float(weights @ matrix @ weights)
    # Defense in depth: entry validation already rejects indefinite
    # matrices, so a negative variance here means a bug, not bad input.
    if variance < -SOLVER_TOLERANCE:
        raise ValueError(
            "covariance matrix is not positive semidefinite: "
            f"portfolio variance came out {variance!r}"
        )
    # Rounding can leave a zero variance infinitesimally negative.
    return math.sqrt(max(variance, 0.0) * TRADING_DAYS_PER_YEAR)


def _equality_minimum(
    matrix: npt.NDArray[np.float64], mu: npt.NDArray[np.float64], target: float
) -> npt.NDArray[np.float64]:
    """Minimize ``w'Σw`` under ``1'w = 1`` and ``μ'w = target``, without bounds.

    The Lagrange conditions are one linear system. The matrix is divided
    by its largest variance and the returns are mapped to [0, 1]. When
    every expected return is the same, the return constraint repeats the
    budget and is left out.

    A step of iterative refinement follows the solve (Higham, *Accuracy
    and Stability of Numerical Algorithms*, chapter 12). Beside a
    near-cash asset a volatile one can have a tiny weight, and its large
    variance magnifies a rounding error there.
    """

    rows = [np.ones(len(mu), dtype=np.float64)]
    levels = [1.0]
    lowest = float(mu.min())
    spread = float(mu.max()) - lowest
    if spread > 0.0:
        rows.append((mu - lowest) / spread)
        levels.append((target - lowest) / spread)
    constraints = np.array(rows)
    system = np.block(
        [
            [matrix / np.diag(matrix).max(), constraints.T],
            [constraints, np.zeros((len(rows), len(rows)))],
        ]
    )
    known = np.concatenate([np.zeros(len(mu)), levels])
    solution = np.linalg.solve(system, known)
    solution = solution + np.linalg.solve(system, known - system @ solution)
    return np.asarray(solution[: len(mu)], dtype=np.float64)


def _least_exposed_mix(
    gradient: npt.NDArray[np.float64], mu: npt.NDArray[np.float64], target: float
) -> npt.NDArray[np.float64]:
    """The long-only portfolio returning ``target`` with the lowest ``gradient'x``.

    A linear function under two equality constraints and ``x ≥ 0`` has
    its lowest value at a mix of at most two assets, one returning no
    more than the target and one no less, so trying the pairs suffices.
    """

    below = np.flatnonzero(mu <= target)
    above = np.flatnonzero(mu >= target)
    spread = mu[above][None, :] - mu[below][:, None]
    share = np.divide(
        target - mu[below][:, None], spread, out=np.zeros_like(spread), where=spread > 0.0
    )
    values = (1.0 - share) * gradient[below][:, None] + share * gradient[above][None, :]
    row, column = np.unravel_index(int(values.argmin()), values.shape)
    mix = np.zeros(len(mu), dtype=np.float64)
    mix[below[row]] = 1.0 - share[row, column]
    mix[above[column]] += share[row, column]
    return mix


def _first_order_excess(
    matrix: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    better: npt.NDArray[np.float64],
) -> float:
    """How far ``weights`` miss the first-order condition, as a variance fraction.

    ``better`` is the :func:`_least_exposed_mix` for the gradient
    ``Σw``. At the minimum no portfolio ``x`` that meets the constraints
    has ``(Σw)'x`` below ``w'Σw`` (Boyd and Vandenberghe, section
    4.2.3). The excess is that shortfall over ``w'Σw``. What rounding in
    the products can account for is taken off first: it matters in a
    near-perfect hedge, whose variance is tiny beside its covariances.
    """

    gradient = matrix @ weights
    variance = float(weights @ gradient)
    rounding = (
        4.0
        * len(weights)
        * float(np.finfo(np.float64).eps)
        * float((np.abs(matrix) @ weights).max())
    )
    return (variance - float(better @ gradient) - rounding) / variance


def _solve_qp(
    matrix: npt.NDArray[np.float64], mu: npt.NDArray[np.float64], target: float
) -> npt.NDArray[np.float64]:
    """Search for the long-only minimum of ``w'Σw`` at a target return.

    A primal active-set method. Each round moves toward the mix that
    the first-order condition prefers, then solves the equality problem
    on the held assets, stepping to the nearest bound and dropping the
    asset there for as long as the solution would short one. The
    variance falls from round to round, so no set of held assets comes
    back and the search ends. The round limit is a safeguard: the
    caller checks the answer either way.
    """

    size = len(mu)
    weights = _least_exposed_mix(np.diag(matrix), mu, target)
    for _ in range(100 + 10 * size):
        gradient = matrix @ weights
        better = _least_exposed_mix(gradient, mu, target)
        if _first_order_excess(matrix, weights, better) <= OPTIMALITY_TOLERANCE:
            break
        move = better - weights
        fall = -float(move @ gradient)
        weights = weights + min(1.0, fall / float(move @ matrix @ move)) * move
        while True:
            held = weights > 0.0
            solution = np.zeros(size, dtype=np.float64)
            solution[held] = _equality_minimum(matrix[np.ix_(held, held)], mu[held], target)
            short = np.flatnonzero(solution < 0.0)
            if not len(short):
                weights = solution
                break
            steps = weights[short] / (weights[short] - solution[short])
            weights = weights + float(steps.min()) * (solution - weights)
            weights[short[int(steps.argmin())]] = 0.0
            weights = np.maximum(weights, 0.0)
    return weights


def _check_portfolio(
    weights: npt.NDArray[np.float64], mu: npt.NDArray[np.float64], target: float
) -> None:
    """Refuse weights that miss the budget or the target return."""

    total = float(weights.sum())
    if abs(total - 1.0) > SOLVER_TOLERANCE:
        raise ValueError(f"solver weights sum to {total!r}, not 1")
    missed = float(weights @ mu) - target
    if abs(missed) > SOLVER_TOLERANCE:
        raise ValueError(f"solver missed the target return {target} by {missed!r}")


def _long_only_weights(
    matrix: npt.NDArray[np.float64], mu: npt.NDArray[np.float64], target: float
) -> npt.NDArray[np.float64]:
    """The long-only minimum at a target return, checked before it is returned."""

    weights = _solve_qp(matrix, mu, target)
    _check_portfolio(weights, mu, target)
    lowest = float(weights.min())
    if lowest < 0.0:
        raise ValueError(f"solver produced a negative long-only weight {lowest!r}")
    better = _least_exposed_mix(matrix @ weights, mu, target)
    excess = _first_order_excess(matrix, weights, better)
    if excess > OPTIMALITY_TOLERANCE:
        raise ValueError(
            "solver answer is not the minimum: it misses the first-order condition by "
            f"{excess:.3e} of its variance, above the tolerance {OPTIMALITY_TOLERANCE:.0e}"
        )
    return weights


def annualized_mean_returns(aligned_series: Sequence[PriceSeries]) -> tuple[float, ...]:
    """Mean daily simple return times 252 for each series, in input order.

    A convenience for feeding :func:`efficient_frontier`, and nothing
    more. The sample mean is a *noisy* estimator of expected return —
    its standard error is the volatility over the square root of the
    sample size, comparable to the mean itself on realistic daily
    windows — which is exactly why the frontier functions demand
    expected returns explicitly instead of defaulting to this helper.
    The series must already share one date grid, so these means describe
    the same period the covariance matrix does.
    """

    items = _validate_aligned(aligned_series)
    means = []
    for item in items:
        returns = item.simple_returns()
        means.append(sum(returns) / len(returns) * TRADING_DAYS_PER_YEAR)
    return tuple(means)


def minimum_variance_portfolio(
    covariance: Sequence[Sequence[float]], *, long_only: bool = False
) -> tuple[float, ...]:
    """Weights of the minimum-variance portfolio, in asset order.

    ``covariance`` is the daily sample covariance matrix from
    :func:`~quantrisk.portfolio.covariance_matrix`. Unconstrained, the
    answer is closed-form: minimizing ``w'Σw`` subject only to
    ``1'w = 1`` gives ``Σw = λ1``, so the weights are the solution of
    ``Σx = 1`` rescaled to sum to one. That system goes through
    :func:`numpy.linalg.solve` — never an explicit inverse, which costs
    more and amplifies conditioning error for no benefit. With
    ``long_only=True`` an active-set search minimizes the same quadratic
    under bounds, and its answer is checked against the first-order
    condition of the minimum. A singular or near-singular matrix (a
    redundant asset) has no meaningful answer and is refused at entry by
    the conditioning gate; callers wanting the diagnosis itself should
    use :func:`~quantrisk.portfolio.validate_covariance`, since this
    function's return type is the bare weights tuple.
    """

    matrix, _ = _solvable_covariance(covariance)
    weights = _minimum_variance_weights(matrix, long_only=long_only)
    return tuple(float(value) for value in weights)


def _minimum_variance_weights(
    matrix: npt.NDArray[np.float64], *, long_only: bool
) -> npt.NDArray[np.float64]:
    """Minimum-variance weights for an already-validated matrix.

    The shared core of :func:`minimum_variance_portfolio` and the
    efficient/dominated classification in :func:`efficient_frontier`:
    both need the same portfolio under the same constraint set, and
    the frontier must not validate the covariance a second time.
    """

    size = len(matrix)
    if long_only:
        # With every return at the target, only the budget is left.
        return _long_only_weights(matrix, np.zeros(size, dtype=np.float64), 0.0)
    # Defense in depth: the eigenvalue validation and the conditioning
    # gate already reject singular and indefinite matrices at entry, so
    # these two guards should be unreachable; they stay because the
    # closed form must never return weights from a solve that failed.
    try:
        base = np.linalg.solve(matrix, np.ones(size, dtype=np.float64))
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "covariance matrix is singular; the minimum-variance weights are not unique"
        ) from error
    total = float(base.sum())
    if total <= 0.0:
        raise ValueError(
            "covariance matrix is not positive definite; "
            "it cannot be a covariance matrix of non-redundant assets"
        )
    return base / total


def _check_targets_reachable(
    targets: tuple[float, ...], mu: npt.NDArray[np.float64], *, long_only: bool
) -> None:
    lowest = float(mu.min())
    highest = float(mu.max())
    for target in targets:
        if long_only and not lowest <= target <= highest:
            raise ValueError(
                f"target return {target} is unreachable long-only; asset expected "
                f"returns span [{lowest}, {highest}]"
            )
        if lowest == highest and target != lowest:
            raise ValueError(
                f"every asset has expected return {lowest}, so no combination of "
                f"weights summing to one can reach {target}"
            )


def efficient_frontier(
    expected_returns: Sequence[float],
    covariance: Sequence[Sequence[float]],
    target_returns: Sequence[float],
    *,
    long_only: bool = False,
) -> tuple[FrontierPoint, ...]:
    """The minimum-variance portfolio for each target return, in order.

    ``expected_returns`` are annual and supplied by the caller — see the
    module docstring for why there is no historical-mean default —
    while ``covariance`` is the daily matrix from
    :func:`~quantrisk.portfolio.covariance_matrix`; the reported
    volatility is annualized inside with the 252-day convention. Each
    point minimizes ``w'Σw`` under ``1'w = 1`` and ``μ'w = target``,
    from one linear system without bounds and by a checked active-set
    search with ``w ≥ 0`` when ``long_only``. Long-only, a target
    outside the range of asset expected returns is unreachable and
    rejected up front; without bounds any target is reachable through
    leverage unless every asset has the same expected return, in which
    case only that value is.

    The sweep answers every requested target, and not every requested
    target is efficient. Volatility along the returned points falls
    until the minimum-variance return and rises after it, and each
    point below that return is dominated: the minimum-variance
    portfolio carries the same or less risk with strictly more return.
    Rather than silently dropping targets the caller asked for, every
    point carries an ``efficient`` flag — ``True`` from the
    minimum-variance return upward, ``False`` on the dominated lower
    branch — computed against the minimum-variance portfolio under
    this sweep's own constraint set, since the long-only minimum can
    differ from the unconstrained one. Only the ``efficient`` points
    are the efficient frontier; plotting the full sweep under that
    name is exactly the mistake the flag exists to prevent. Every
    returned point carries the covariance's 2-norm condition number
    and, past the warn limit, its ``conditioning_warning``; past the
    refuse limit the whole call is refused at entry.
    """

    matrix, diagnostics = _solvable_covariance(covariance)
    mu = _validate_expected_returns(expected_returns, len(matrix))
    targets = require_finite_numbers(tuple(target_returns), "target return")
    if not targets:
        raise ValueError("need at least one target return")
    _check_targets_reachable(targets, mu, long_only=long_only)
    # The efficient/dominated boundary is the minimum-variance return
    # under THIS sweep's constraint set: long-only sweeps compare
    # against the long-only minimum, which can differ from the
    # unconstrained one when the latter holds short positions.
    minimum_variance_return = float(_minimum_variance_weights(matrix, long_only=long_only) @ mu)
    points = []
    for target in targets:
        if long_only:
            weights = _long_only_weights(matrix, mu, target)
        else:
            weights = _equality_minimum(matrix, mu, target)
            _check_portfolio(weights, mu, target)
        attained = float(weights @ mu)
        points.append(
            FrontierPoint(
                weights=tuple(float(value) for value in weights),
                expected_return=attained,
                volatility=_annualized_volatility(matrix, weights),
                # The boundary point IS the minimum-variance portfolio,
                # so the comparison is >= with the solver tolerance
                # absorbing the float dust of two separate solves.
                efficient=attained >= minimum_variance_return - SOLVER_TOLERANCE,
                condition_number=diagnostics.condition_number,
                conditioning_warning=diagnostics.conditioning_warning,
            )
        )
    return tuple(points)
