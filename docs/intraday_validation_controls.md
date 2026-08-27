# Intraday validation and execution controls

This document summarizes the final public validation controls used for intraday quantitative-ML research.

## Time-aware universe

- Use only securities eligible at the decision timestamp.
- Liquidity filters use information available before the decision point.

## Threshold calibration

- Rolling-prior thresholds use only previously matured predictions.
- Fold-calibrated thresholds are fixed using the calibration period before each test fold.

## Execution semantics

- A signal generated at event `t` cannot execute before the next tradable point.
- Order-book depth and capacity constrain executable quantity.
- Cash, concurrent positions, lot size, non-overlapping positions and exit rules are handled at account level.

## Evidence layers

Predictive metrics, cost-adjusted utility, event-account results and statistical uncertainty are reported separately.

The public repository uses synthetic data to demonstrate these controls.
