# Thinking Budget: when should you flip TabPFN-4's Thinking switch?

Entry for the Prior Labs Advent of TabPFN, door "TabPFN-4 Thinking". Final results, 26 Dec 2026.

**[Results page with a cost calculator](https://webuilddatabases.github.io/tabpfn-advent-thinking-budget/)** (also in [`docs/`](docs/), opens straight from disk) · **Video:** link to be added

## The answer, in plain words

TabPFN-4 is a model that reads a table of past examples and predicts new rows. With **Thinking** on it spends extra minutes looking for a better way to read your table. You pay for those minutes in credits.

We paid for seven Thinking runs on three real tables. **None was clearly worth its price.**

> **Marzipan's rule of thumb.** Turn Thinking on only when three things are true. The job is big. A 1% better answer is worth real money. A five-minute trial has beaten the plain model twice on your own data. Otherwise leave it off. Don't buy a longer run until the five-minute one wins.

Three things we found:

1. **The price is a flat ticket.** Five minutes of Thinking costs up to 247,200 credits on a 1,500-row table and on a 230,000-row table. A plain run on a small table costs 12,000. Thinking made our small jobs 8 to 23 times dearer. It made our big snow job 3.5 times dearer.
2. **The gain was 1% at best.** One run was about 1% better than plain. Three were ties. Three were about 2% worse.
3. **Five minutes is enough.** We bought a one-hour run on snow and a 15-minute run on diamonds. Both stopped early. Both cost 2 to 4 times the five-minute run. Neither gave better answers. The one-hour run's forecasts were identical to the five-minute run's.

![Every paid Thinking run: what it cost against what it gained](docs/pay_vs_gain.png)

Each dot is one Thinking run. Further right means it cost more than leaving Thinking off on the same table. Above the line means better forecasts than plain. Dots in the shaded band are within 1% of plain. That is too close to call.

| Table | Thinking run | Cost vs plain | Result vs plain |
|---|---|---|---|
| Snow, 18 Dec 2024 | 5 minutes | 3.5× | 1.0% better |
| Snow, 15 Jan 2025 | 5 minutes | 3.5× | 2.1% worse |
| Snow, 15 Jan 2025 | 1 hour bought, stopped at 19 minutes | 7.8× | 2.1% worse (same forecasts as 5 minutes) |
| Diamond prices, split A | 5 minutes | 23× | 0.4% better (a tie) |
| Diamond prices, split B | 5 minutes | 23× | 0.2% better (a tie) |
| Diamond prices, split A | 15 minutes bought, stopped at 10 | 42× | 0.3% better (a tie) |
| Chip yield | 5 minutes bought, stopped at 2 | 7.8× | 1.6% worse (one try, could be luck) |

## What you can do tomorrow

1. Ask for a price first. `tabpfn_client.estimate_cost(...)` is free. `scripts/quote.py` shows how.
2. Run plain and five-minute Thinking on two different slices of your own data. On a small table that costs about 565,000 credits and takes about 12 minutes.
3. Keep Thinking on only if it wins both times by more than the extra credits are worth to you. The calculator on the results page does that sum.

## The three tables

- **Diamond prices** (about 54,000 stones). The job is to guess the selling price. The average miss per stone was $231.15 with Thinking off and $230.33 with five minutes of Thinking. A 15-minute run stopped at 10 minutes and missed by $230.45. A second split gave $232.07 against $231.61. Thinking was the closer guess on half the stones. A coin flip would do the same. Plain cost 12,000 credits and took 7 seconds. Five-minute Thinking cost 270,608 credits and took 6 minutes. LightGBM is a free model and missed by about $253.
- **Snow a week ahead** (NOAA weather stations). We replayed two dates from winter 2024-25 with about 44,000 yes-or-no forecasts each. Out of every 100 forecasts plain got 85.5 right on 18 Dec and 84.5 on 15 Jan. Five-minute Thinking got 85.4 and 83.9. The toss-up stations have the most to gain. Thinking got fewer of them right on both dates. Its odds were 1% closer to the truth on the first date and 2% further off on the second (Brier score). Plain cost about 160,000 credits. Five-minute Thinking cost about 570,000.
- **Chip yield** (SECOM: 1,567 chips by 590 sensors). The job is to spot the faulty chips. We ran one split. Five-minute Thinking stopped after two minutes and cost 94,000 credits. Plain cost 12,000. Thinking ranked faulty chips slightly worse (AUC 0.748 against 0.760).

## The price list

This is the top price per Thinking training run. The TabPFN service quoted it on 12 Dec 2026. It was the same at every table size we tried, from 1,253 to 1,000,000 rows. If Thinking stops early you pay for the time it used. Forecasts from a Thinking model cost about twice plain ones.

| Level | Time limit | Top price (credits) | vs one plain run on a small table |
|---|---|---|---|
| Off (plain TabPFN-4) | seconds | 12,000 | 1× |
| micro | 5 min | 247,200 | 21× |
| mini | 15 min | 741,600 | 62× |
| low | 30 min | 1,483,200 | 124× |
| medium | 1 hour | 2,966,400 | 247× |
| high | 2 hours | 5,932,800 | 494× |

## What we did not run, and why

The first plan was every level on six tables. Thinking burned credits faster than planned. A Thinking run can't be cancelled once it starts. Our account had a fixed allowance. So we stopped at three tables and seven Thinking runs. We never tried the two-hour level. Three tables can't speak for every table. That is why the rule ends with a trial on your own data. Every number here comes from a run we paid for.

We don't know why longer runs returned the same answers. The search may settle on the same model or the service may reuse earlier work.

## Reproduce

**Free and quick. No account needed.** Every forecast from every run is saved in `results/preds/`. This rebuilds every number above and the chart:

```
pip install -r requirements.txt
python scripts/analyze.py
python scripts/make_chart.py
```

**Re-running the paid experiments** needs a TabPFN account:

```
export TABPFN_ACCESS_TOKEN=...
```

| Script | What it does | Credits |
|---|---|---|
| `scripts/quote.py` | Asks the cost estimator for a plain call, each Thinking level and a Thinking prediction, at five table shapes | Free |
| `scripts/diamonds_test.py` | Diamond prices. `--effort lightgbm` (free), `off`, `micro` or `mini`; `--seed 0` or `1` picks the split; `--quote` prices a run without starting it; `--stop-above N` refuses to start if the account has used more than N credits | off 12,000; micro 270,608; mini up to 765,008 |
| `scripts/fit_test.py` | Chip yield (SECOM), one stratified 80/20 split: plain against micro Thinking | About 100,000 |
| `scripts/snow_stale.py` | Plain TabPFN-4 and LightGBM on six snow dates. `--model lightgbm` is free, `--model quote` prices a run, `--model tabpfn4 --recent 21 --lags 0 7 --tag _r21` is the reported run | About 1.8M for the reported run |
| `scripts/snow_think.py` | A Thinking run on the same snow data: `snow_think.py micro 2024-12-18 2025-01-15` | About 570,000 per date for micro |

Diamonds: save https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv as `data/diamonds.csv`.

SECOM (UCI, CC BY 4.0): save these two files as `data/secom.data` and `data/secom_labels.data`, then run `fit_test.py` from the folder that holds `data/`:

- https://raw.githubusercontent.com/makinarocks/awesome-industrial-machine-datasets/master/archive/semicon/secom/raw/secom.data.txt
- https://raw.githubusercontent.com/makinarocks/awesome-industrial-machine-datasets/master/archive/semicon/secom/raw/secom_labels.data.txt

The snow scripts reuse the data pipeline from our first entry, [will_it_snow_for_the_holidays_2026-](https://github.com/WeBuildDatabases/will_it_snow_for_the_holidays_2026-). Check out commit `507d20f` of that repo, so the features match ours, and build them there (`src/download.py`, then `src/build_features.py`), then run the scripts from that repo's root, for example `python ../tabpfn-advent-thinking-budget/scripts/snow_stale.py --model lightgbm`. Results are appended to this repo's `results/` folder; set `THINKING_RESULTS` to write somewhere else.

## Results files

- `results/summary.json`: every reported number, written by `scripts/analyze.py`.
- `results/pay_vs_gain.json`: the seven dots in the chart.
- `results/diamonds.jsonl`: one line per diamond run (level, split, average miss, time, credits).
- `results/fit_test_result.json`: the chip yield run.
- `results/snow_stale.jsonl`: one line per snow run. Models: `lightgbm`, `tabpfn4_r21` (plain), `think_micro_r21`, `think_medium_r21`.
- `results/preds/`: the saved forecasts behind all of the above.

## Small print

- "Better" and "worse" in percent compare each table's own score with Thinking on and off. Diamonds use the average dollar miss. Snow uses the Brier score. Chip yield uses AUC.
- To separate real differences from luck we re-drew the snow stations 2,000 times and the diamonds 4,000 times. Both snow differences stayed on their side of zero. All three diamond differences straddled zero. We call them ties.
- A side check on snow: plain TabPFN-4 trained on week-old data scored about 1% worse than on fresh data. That held on 5 of 6 dates. LightGBM scored better than plain TabPFN-4 on those snow dates.
- This is a separate project from our White Christmas entry. Snow was the subject there. Here it is one of three test tables.

## Data

Snow: NOAA GHCN-Daily, public at https://noaa-ghcn-pds.s3.amazonaws.com. Diamonds: the `diamonds` table from ggplot2, as copied in seaborn-data. Chip yield: SECOM, UCI Machine Learning Repository (CC BY 4.0).

Code licensed under the Apache License 2.0 (see `LICENSE`). Fonts in `docs/` are Libre Caslon Text and Pinyon Script, both under the SIL Open Font License.
