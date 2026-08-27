# Research design and evidence layers

## Layer 1: data and label validity

- A feature must be available no later than its signal date.
- A training label must be fully mature before the prediction date.
- Imputation, clipping and scaling parameters are fitted on training data only.

## Layer 2: model evidence

Prediction metrics answer whether a model contains information under a frozen split. They do not prove executable alpha.

## Layer 3: portfolio evidence

Portfolio tests must state horizon, universe, capital, benchmark, cost, liquidity, lot and rebalance assumptions. A benchmark-relative portfolio can isolate model contribution; a tradable ETF benchmark answers the investor opportunity question.

## Layer 4: forward evidence

Historical walk-forward output remains historical evidence. Deployment claims require a frozen, untouched forward ledger and actual execution monitoring.

## Status vocabulary

- `VERIFIED_ARTIFACT`: mechanically reproducible artifact exists.
- `TESTED_WITH_LIMITS`: test exists, but its scope or independence is limited.
- `REPORTED_ONLY`: useful diagnostic that cannot decide promotion.
- `PROPOSAL`: specified but not executed.
- `NOT_TESTED`: no valid test exists.
- `BLOCKED`: a required mechanical or data gate failed.
- `SUPERSEDED`: replaced by stronger later evidence.

