# Financial data quality audit

This public case is deliberately vendor-neutral and uses no licensed records.

## Failure modes

- A field changes from year-to-date to single-period semantics.
- Restated history silently changes prior values.
- An adjusted-price jump is confused with a cash-payment date.
- Publication date is replaced by fiscal-period end date.
- Missing values are filled with statistics estimated from future rows.

## Controls

1. Define a schema contract with unit, frequency, semantics and availability timestamp.
2. Require unique entity-date keys and explicit restatement policy.
3. Reconcile corporate actions against raw and adjusted prices.
4. Fit all transformations inside each training fold.
5. Store source version and content hashes.
6. Stop the pipeline when an invariant fails; never silently coerce the input.

The repository tests demonstrate the availability, maturity and train-only transformation controls with synthetic data.

