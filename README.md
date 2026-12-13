# Thinking Budget: what TabPFN-4's Thinking mode costs, and whether it pays

**In progress.** Last updated 13 Dec 2026. Final results by 29 Dec 2026.

TabPFN-4 has a "Thinking" switch: the model spends extra time searching for a better fit on your table, at one of several effort levels. This repo measures what each level costs and whether the extra compute buys better forecasts, on real tables. Entry for the Prior Labs Advent of TabPFN, door "TabPFN-4 Thinking". It is a separate project from our White Christmas entry: there, snow was the subject (a scaling study); here, snow is just one of the test tables, and the question is what Thinking costs against what it gains.

**[Results page](https://webuilddatabases.github.io/tabpfn-advent-thinking-budget/)** (also in [`docs/`](docs/), opens straight from disk)

## What we know so far

**The price depends on the effort level, not the table.** Maximum charge per Thinking fit, quoted by the TabPFN API on 12 Dec 2026, the same at every table size we tried, from 1,253 to 1,000,000 rows:

| Effort level | Time budget | Maximum charge (credits) | vs one plain call on a small table |
|---|---|---|---|
| Off (plain TabPFN-4) | seconds | 12,000 | 1× |
| micro | 5 min | 247,200 | 21× |
| mini | 15 min | 741,600 | 62× |
| low | 30 min | 1,483,200 | 124× |
| medium | 1 hour | 2,966,400 | 247× |
| high | 2 hours | 5,932,800 | 494× |

A plain call costs about 12,000 credits on a small table and about 160,000 on our 230,000-row snow table. Every forecast from a Thinking model costs about twice a plain one. A fit can stop early and is then charged less.

**Early results:**

- **Chip yield (SECOM, 1,567 rows by 590 sensors).** Micro Thinking scored slightly worse than plain: AUC 0.748 against 0.760. The fit stopped after 130 s and was charged 80,793 credits, about 7 times a plain call.
- **Snow on the ground a week ahead (NOAA, winter 2024-25 replay).** Micro Thinking won one date and lost the other: Brier 0.1005 against plain's 0.1015 on 18 Dec 2024, 0.1047 against 0.1026 on 15 Jan 2025. Lower is better.
- **More effort changed nothing on snow.** On 15 Jan 2025 a medium fit stopped itself after 19 of its 60 minutes, was charged 939,508 credits, and gave forecasts identical to the micro fit's. We are checking whether that is the search settling on the same answer or the service reusing work.
- **Fresh data matters a little.** Plain TabPFN-4 fitted on data up to the forecast date beat the same model fitted on week-old data on 5 of 6 dates, by about 1% (Brier 0.1146 against 0.1158). That is the bar a weekly Thinking refit has to clear against a plain model refitted every night. LightGBM beat plain TabPFN-4 on these dates (0.1046 fresh).

**Every result is a single run** on a single split or date. Differences this small can be noise.

## Still to run

- [ ] Every effort level up to medium on six datasets: snow, card fraud, sepsis alarms, chip yield, steel plate faults, wine quality, with repeated splits to measure noise
- [ ] Snow replay on four past-winter dates: medium and micro Thinking against plain fresh and plain week-old
- [ ] Live snow forecasts until 29 Dec
- [ ] A one-sentence rule of thumb for when to turn Thinking on, written down before the test that checks it
- [ ] Three-minute video

## Reproduce

```
pip install -r requirements.txt
export TABPFN_ACCESS_TOKEN=...
```

| Script | What it does | Credits |
|---|---|---|
| `scripts/quote.py` | Asks the API's cost estimator for a plain call, each Thinking effort level and a Thinking prediction, at five table shapes | Free |
| `scripts/fit_test.py` | SECOM, one stratified 80/20 split (seed 0): plain TabPFN-4 against micro Thinking, with time and credits. Writes `results/fit_test_result.json`. | About 100,000 |
| `scripts/snow_stale.py` | Fresh against week-old data on six winter dates. `--model lightgbm` is free, `--model quote` prices a run, `--model tabpfn4 --recent 21 --lags 0 7 --tag _r21` is the reported run. | lightgbm and quote free; reported tabpfn4 run about 1.8M |
| `scripts/snow_think.py` | A Thinking fit on the same snow context: `snow_think.py micro 2024-12-18 2025-01-15` | About 570,000 per date for micro |

SECOM (UCI, CC BY 4.0): save these two files as `data/secom.data` and `data/secom_labels.data`, then run `fit_test.py` from the folder that holds `data/`:

- https://raw.githubusercontent.com/makinarocks/awesome-industrial-machine-datasets/master/archive/semicon/secom/raw/secom.data.txt
- https://raw.githubusercontent.com/makinarocks/awesome-industrial-machine-datasets/master/archive/semicon/secom/raw/secom_labels.data.txt

The snow scripts reuse the data pipeline from our first entry, [will_it_snow_for_the_holidays_2026-](https://github.com/WeBuildDatabases/will_it_snow_for_the_holidays_2026-). Check out commit `507d20f` of that repo, so the features match ours, and build them there (`src/download.py`, then `src/build_features.py`), then run the scripts from that repo's root, for example `python ../tabpfn-advent-thinking-budget/scripts/snow_stale.py --model lightgbm`. Results are appended to this repo's `results/` folder; set `THINKING_RESULTS` to write somewhere else.

## Results files

- `results/fit_test_result.json`: the SECOM run, with fit and prediction time and credits.
- `results/snow_stale.jsonl`: one line per snow run (date, model, data lag, rows, Brier, log loss, AUC, seconds, credits). Models: `lightgbm`, `tabpfn4_r21` (plain), `think_micro_r21`, `think_medium_r21`.

## Log

- **12 Dec 2026.** Price quotes for every effort level. SECOM micro fit. Snow staleness check with LightGBM and plain TabPFN-4 on six dates. Micro Thinking on two snow dates, medium on one.

## Data

Snow: NOAA GHCN-Daily, public at https://noaa-ghcn-pds.s3.amazonaws.com (fetched by that repo's `src/download.py`). Chip yield: SECOM, UCI Machine Learning Repository (CC BY 4.0).

Code licensed under the Apache License 2.0 (see `LICENSE`). Fonts in `docs/` are Libre Caslon Text and Pinyon Script, both under the SIL Open Font License.
