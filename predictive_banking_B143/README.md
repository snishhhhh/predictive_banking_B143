# Subscription propensity on the UCI Bank Marketing data

An end-to-end system that ranks bank customers by their likelihood of
subscribing to a term deposit, trained and evaluated under a time-based
split, and served from an artifact that carries plain arrays rather than a
pickled model.

## The finding

The dataset has no date column, but `bank-full.csv` is ordered by contact
date and its `month` column rolls over from december to january. Counting
those rollovers reconstructs a calendar spanning **2008-05-05 to
2010-11-17** across 30 months, with zero rows out of order.

Reconstructing it matters because the target drifts hard. The subscription
rate runs at 5.05% in 2008, 17.06% in 2009 and 51.60% in 2010: the bank
changed who it called. A random split mixes all three regimes into both
sides of the evaluation; a time split does not.

Evaluated honestly, the models lose. PR-AUC is reported as lift over each
partition's own base rate, because the two designs have different base
rates and the raw numbers are not comparable:

| split | base rate | heuristic | logistic regression | random forest |
|---|---|---|---|---|
| random | 11.70% | 2.11x | 3.22x | 3.59x |
| time | 40.71% | **1.35x** | 1.27x | 1.20x |

Under a random split every model beats the non-learned heuristic
comfortably. Under a time split none of them does, and the random forest —
the strongest model on the random split — falls furthest, to a test ROC-AUC
of 0.628. The system this repository ships is therefore a logistic
regression that is honestly reported as not yet beating its own baseline.

Logistic regression is shipped over the forest on evidence: McNemar on the
paired decisions gives p = 0.0014 across 1,828 discordant pairs, and a
paired bootstrap puts the lift difference at +0.095, 95% CI [0.059, 0.130].

## Running it

```bash
pip install -r requirements-dev.txt
make reports     # train, experiments, figures
make all         # lint, tests, quality gate
make serve       # API on $PORT, default 8000
make docker      # serving image
```

Training takes about a minute. `make reports` rewrites `models/artifact.json`,
`reports/metrics.json`, `reports/experiments.json` and `reports/figures/`.

## Layout

```
src/data.py          load, validate, rebuild the calendar, split by time
src/features.py      fit the encoding spec on training rows only
src/metrics.py       lift, decile gain, McNemar, paired bootstrap
src/train.py         select on validation, refit, score test once
src/experiments.py   sweeps, split comparison, slices, population audit
src/figures.py       every chart, drawn only from committed JSON
src/quality_gate.py  fails the build if committed metrics regress
serving/encode.py    the inference core, plain numpy
serving/artifact.py  artifact loading and the fallback rule
serving/app.py       FastAPI: /health, /predict, /metrics
tests/               80 tests
docs/report-outline.md  section-by-section structure for the written report
```

`models/artifact.json` and `reports/` are committed deliberately: the
quality gate checks the numbers this repository claims, and figures are
redrawn from that JSON rather than from a rerun.

## Design decisions worth knowing

**Serving shares no code with training.** `serving/` imports neither `src`
nor sklearn, pandas, scipy or matplotlib. The artifact holds coefficients,
means, scales and vocabularies, and inference is a dot product and a
sigmoid. A test parses the imports to enforce the direction, and CI
installs `requirements-serve.txt` alone and calls the API over HTTP, so the
claim is checked on a clean image rather than on a laptop.

**Evaluation and serving encode a row with the same function.** Training
imports `serving.encode`, so the two cannot drift apart. A row carrying a
category level unseen in training has that block zeroed, which makes the
model output untrustworthy for it; those rows are served by a fallback that
returns the training base rate and says so in the `path` field. 579 of 6,478
test rows (8.94%) take that path, all because september never appears in
the training window.

**The threshold comes from the cost ratio, not from validation.** Validation
sits at an 11.43% base rate and test at 40.71%, so a threshold tuned to a
metric optimum on validation does not transfer. The break-even point,
`contact_cost / subscription_value`, does not depend on the base rate. What
validation's F1 optimum would have chosen is recorded in
`reports/metrics.json` and never applied.

## Limitations

- **The economics are assumed, not measured.** `CONTACT_COST = 8` and
  `SUBSCRIPTION_VALUE = 80` in `src/train.py` are placeholders. Every profit
  figure and the shipped threshold move with them.
- **Validation covers 39 days, test covers 18 months.** Quantiles equalise
  rows, not calendar time, and contact volume collapses over the campaign.
- **Test is far from validation in regime.** Selection is therefore made in
  conditions unlike those it is judged in. This is honest — you never see
  the future — but it limits how much the selection step can be trusted.
- **The model does not beat its baseline on the time split.** Reported
  rather than hidden.
- **Reproducibility claim:** identical given the pinned versions in
  `requirements-*.txt` and recorded in the artifact. Not claimed beyond that.
- **Deployment** is wired as a gated CI stage but not pointed at a host.
