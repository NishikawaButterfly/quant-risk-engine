# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-27

The first release with files to install and to check. No result changes.

### Added

- `quantrisk --version` prints the version that is installed.
- Files for each release from this one on: the package, its source archive,
  the list of its dependencies (SBOM), and checksums. CI builds them from the tag
  and signs where they come from. `docs/releases.md` says how to install and
  check a release.

## [0.2.1] - 2026-12-26

Two results could be wrong: the CVaR at 90% or 80%, and a point of the
efficient frontier.

### Changed

- Long-only portfolios come from an active-set search in place of SLSQP, and a
  target return without bounds is solved from its linear system. Long-only
  weights below 1e-8 are no longer set to zero (#58).
- The frontier refuses a covariance matrix that is not positive definite (#58).
- The package metadata declares the license as the SPDX expression `MIT`
  (PEP 639). Building from source needs setuptools 77 or later (#56).

### Fixed

- CVaR at 90% and 80% could leave out a return that its rule includes. The tail
  is now the returns up to the target rank, and any tied with the last of them.
  VaR uses the same rank, so it can move in its last digits, the 95% VaR of the
  report included (#57).
- The frontier could return a portfolio that reached the target but was not the
  one of least variance, above all when the variances were small. Each long-only
  answer is now checked against the condition of the minimum (#58).

## [0.2.0] - 2026-08-10

### Changed

- `compare_to_benchmark` takes the `Portfolio` and dated `PriceSeries`, and
  checks that all of them share one date grid. It took two sequences of
  returns (#25).
- `RebalanceRecord.turnover` is now `two_sided_turnover`, which is what it
  computes (#31).
- Capture ratios compound the returns of each side. They were means of daily
  returns (#28).
- `quantrisk validate` accepts only a spec that `quantrisk run` can
  evaluate (#21).
- Booleans and non-finite numbers are refused at every public entry point, and
  so are `NaN` and `Infinity` in a spec (#20).
- The covariance matrix is checked at entry: finite, symmetric and positive
  semidefinite. The solvers refuse a condition number above 1e12 (#17, #18).
- `PolicyWindow` also refuses a price that is not a finite number, and its
  messages name the decision date (#27).
- Every ratio over a volatility uses one tolerance, `MIN_VOLATILITY` (#26).

### Added

- `condition_number`, `conditioning_warning` and `efficient` in each
  `FrontierPoint` (#18, #30).
- `provenance` in `results.json` and `report.md`: the SHA-256 of the input files
  and the versions of quantrisk, Python, NumPy and SciPy (#32).
- `bankruptcies` in a Monte Carlo result: the parametric runs whose value reached
  zero, where they stay (#23).
- The conventions for sessions, VaR and CVaR, written down with worked
  examples (#19, #29).

### Fixed

- `results.json` and `report.md` are published together, or neither is (#24).
- Monte Carlo draws are processed in blocks of 512 runs, so the largest
  simulation takes about 10 MB instead of more than 1 GB. The same seed gives
  the same values (#22).

## [0.1.0] - 2026-08-03

First tagged release.

### Added

- Validated price series, aligned on the dates that all of them share.
- Volatility, Sharpe, Sortino, drawdown, and historical and parametric VaR and
  CVaR.
- Covariance, correlation, risk contributions, the minimum-variance portfolio
  and the efficient frontier.
- Backtests that give each policy only the prices before its decision date.
- Benchmark comparison with beta, tracking error and capture ratios.
- Seeded Monte Carlo, bootstrap and parametric.
- Stress on historical windows and on one-day shocks.
- The `quantrisk` command line, with `results.json` and `report.md` that are
  byte-identical across runs.

[Unreleased]: https://github.com/NishikawaButterfly/quant-risk-engine/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/NishikawaButterfly/quant-risk-engine/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/NishikawaButterfly/quant-risk-engine/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/NishikawaButterfly/quant-risk-engine/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/NishikawaButterfly/quant-risk-engine/releases/tag/v0.1.0
