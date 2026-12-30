# Data and code for "Tighter Spreads, Thinner Order Books"

Replication package for "Tighter Spreads, Thinner Order Books: Liquidity and
Short-Term Efficiency in the Russian Stock Market after 2022" (Russian Journal of Money and Finance). [Русская версия](README.md).

Repository: <https://github.com/quantviews/efficiency-paper-2026>.

Version 2.0.0 extends the post period from 30 June to 31 December 2025: all
panels and results are recomputed, and rows for earlier dates are unchanged. It
also adds the data for the checks requested in peer review (Sections 6.1 and 7.1
of the paper, plus 6.3) and drops `net_edge_scan.csv`, which the paper did not use.
Archived version 2.0.0: [10.5281/zenodo.25791266](https://doi.org/10.5281/zenodo.25791266);
previous version 1.0.0: [10.5281/zenodo.23387914](https://doi.org/10.5281/zenodo.23387914).
When citing the data, use the DOI of the version you worked with.

One script, no setup:

```bash
pip install numpy pandas
python replicate.py --check
```

## What is here, and what is not

The raw input is the complete order and trade log of the Moscow Exchange for
2021-2025 across 60 stocks: roughly 2.4 TB of archives. It cannot be
redistributed; access is governed by the exchange's terms. Between that raw log
and every conclusion in the paper, however, there is one narrow layer - a
**ticker-day panel of 6,434 rows** - and it is here in full.

| step | where | reproduced |
|:--|:--|:--|
| order log → book → snapshots on a fixed grid | with the authors | no, data are licensed |
| snapshots → ticker-day measures | `replicate.py --example` | on a synthetic day |
| measures → tables, intervals, regressions, conclusions | `replicate.py` | in full |

The third row is most of the paper: period means, before/after differences,
confidence intervals from a block bootstrap over dates, stock fixed-effects
regressions, liquidity-tier and sector breakdowns, the post-period trend, the
trading test and the structural-break tests.

The second row is checked on a synthetic day with **known** properties: the
quote midpoint follows a random walk, the spread is constant, and the side of
each trade is drawn independently. The estimators have to recover those
properties: VR(5) of the midpoint near one, negative first-order autocorrelation
of trade prices, a Roll estimate close to the imposed spread, and VR(5) of the
micro-price below one - queue noise that the midpoint does not carry. Real book
snapshots are not included: they are derived from exchange data.

## Files

### Data

| file | rows | contents |
|:--|--:|:--|
| `data/panel_5s.csv` | 6,434 | main panel: ticker-day measures, 5 s grid |
| `data/panel_1s.csv` | 6,434 | same on a 1 s grid (Section 7.2) |
| `data/panel_wholeday.csv` | 6,434 | same over the whole trading day (Section 7.2) |
| `data/price_variable.csv` | 357 | variance decomposition of the micro-price (Table 8) |
| `data/net_edge_q15.csv` | 6,134 | trading test, 1.5-sigma entry threshold (Section 6.4) |
| `data/net_edge_q10.csv`, `q20.csv` | 6,134 | the same at 1.0 and 2.0 sigma |
| `data/ofi_horizon.csv` | 6 | OFI R² by forecast horizon (Table 12) |
| `data/panel_revision.csv` | 13,920 | peer-review checks: four samples, new liquidity measures (Sections 6.1, 6.2, 7.1) |
| `data/panel_impact.csv` | 7,079 | price impact: samples `main` and `base2020` (Section 6.1, Table 5; exploratory) |
| `data/panel_exec_cost.csv` | 7,079 | execution cost by order size and the λ weight: same ticker-days (Sections 6.1, 6.3; exploratory) |
| `data/linked_tiers.csv` | 3 | liquidity rank and tier of the linked series TCSG, FIVE, YNDX (FIXP keeps its tier from `universe.csv`) |
| `data/universe.csv` | 60 | liquidity rank, tier, sector |
| `data/example_snapshots.csv` | 6,240 | snapshot format example, synthetic |
| `data/figure_data.xlsx` | - | data behind every figure, one sheet per figure |
| `data/reference_numbers.json` | 2,880 | reference values for verification |
| `data/efficiency.yaml` | - | experiment definition: universe, periods, seed |
| `data/efficiency_revision.yaml` | - | definition of the peer-review checks, fixed before computation |
| `data/efficiency_impact.yaml` | - | definition of the exploratory price-impact computation and the expectation recorded before it |
| `data/efficiency_exec_cost.yaml` | - | definition of the execution-cost computation: order sizes, monthly Rosstat CPI, λ grid, expectations recorded before it |
| `data/revision_reference.json` | - | MOEX ISS reference: RTS index futures expiries, ticker change dates |
| `data/manifest_*.json` | - | run record: config hash, code version, omissions |

### Panel columns

`ticker`, `date`, `period` identify the stock, the trading day and the sample
period; `n_obs` is the number of book snapshots the day is computed from.

| column | measures |
|:--|:--|
| `vr5_mid`, `vr30_mid` | variance ratio of the quote midpoint at lags 5 and 30 steps |
| `vr5`, `vr30` | the same on the volume-weighted quote midpoint (micro-price) |
| `vr5_z`, `vr30_z` | heteroskedasticity-robust z (Lo and MacKinlay, 1988, M2) |
| `vr25s`, `vr25s_mid` | variance ratio at a fixed 25 s horizon |
| `ac1_mid`, `ac1_micro` | first-order autocorrelation of increments |
| `ac1_trade` | the same for trade prices, where bid-ask bounce lives |
| `roll_spread_bps` | effective spread, Roll (1984); empty when undefined |
| `quoted_spread_bps` | median quoted spread over the day, bps |
| `ofi_r2_60s`, `ofi_r2_300s` | share of future return variance explained by order-flow imbalance |
| `realized_vol_bps` | realised volatility over the day, bps |
| `turnover` | traded volume over the session, shares |

### Peer-review panel

`panel_revision.csv` has the columns of the main panel plus:

| column | contents |
|:--|:--|
| `sample` | `main` - ticker-days of the main panel; `mid` - mid-month days (10th and 20th, expiries excluded); `base2020` - second half of 2020; `linked` - linked series of renamed issuers |
| `secid` | trading code on that day (differs from `ticker` for linked series) |
| `depth_best_rub`, `depth_top5_rub`, `depth_top10_rub` | daily median volume at the best level, 5 and 10 levels on both sides, RUB |
| `depth_10bps_rub`, `depth_50bps_rub` | daily median volume within ±10 and ±50 bps of the midquote, RUB |
| `trunc_10bps`, `trunc_50bps` | share of snapshots where 50 visible levels did not cover the band (depth is a lower bound there) |
| `turnover_rub`, `amihud` | session turnover, RUB; Amihud measure, bps per RUB million |
| `bbo_chg_per_min`, `bbo_px_chg_per_min` | changes of the best quotes per minute: price or size; price only |
| `share_steps_bbo_changed` | share of 5-second intervals with at least one best-quote change |

Volume in the log is in shares, so RUB = volume × price.

### Price-impact panel

`panel_impact.csv` covers the same ticker-days of samples `main` and `base2020`; it joins
`panel_revision.csv` on `sample`, `period`, `ticker`, `date`.

| column | contents |
|:--|:--|
| `beta_ofi`, `beta_ofi_alt` | slope of the log midquote change (bps) on window OFI (RUB million), 60 s and 10 s windows (Cont, Kukanov, Stoikov, 2014) |
| `r2_ofi`, `n_windows` | R² of that regression (60 s windows) and number of windows |
| `amihud_5m`, `amihud_5m_sum` | intraday Amihud measure over 5-minute windows: mean of ratios; Σ\|ΔP\| / Σturnover (the paper uses the latter) |
| `n_amihud` | number of 5-minute windows with turnover |

### Execution-cost panel

`panel_exec_cost.csv` covers the same ticker-days of samples `main` and `base2020`;
it joins `panel_revision.csv` on `sample`, `period`, `ticker`, `date`. The order
size in a column name is in RUB million: `0p01` = 10 thousand, `5p0` = 5 million.

| column | meaning |
|:--|:--|
| `cost_nom_*` | daily median cost of a market order of a nominal size: average execution price minus midquote, bp, mean of buy and sell; the order walks the visible levels of the opposite side; snapshots in which the 50 visible levels did not fill the order enter the median as the most expensive, empty if the median falls on them |
| `cost_real_*` | the same for a size in 2021 rubles (nominal size × `cpi_ratio`) |
| `fill_nom_*`, `fill_real_*` | share of snapshots in which the 50 visible levels filled the order |
| `absvr5_l*` | \|VR(5)−1\| of w(λ) = m + λ(s/2)I, where I is the best-level volume imbalance; `l0p0` is the midquote, `l1p0` the micro-price (Section 6.3) |
| `cpi_ratio` | monthly CPI relative to the 2021 average (Rosstat); depth in 2021 rubles = depth / `cpi_ratio` |

An empty cell means "not defined", not zero. This matters for
`roll_spread_bps`: substituting zero would bias the average spread downwards.

### Code

- `replicate.py` - the whole computation. Requires `numpy` and `pandas`, plus
  `matplotlib` for `--figures`. It does not import the authors' research
  package: it is an independent implementation, which is what makes the
  agreement of the numbers informative.

```bash
python replicate.py             # tables of the paper
python replicate.py --check     # compare against published numbers
python replicate.py --example   # measures computed from book snapshots
python replicate.py --figures   # plus figures
```

## On confidence intervals

The `--check` option checks rounded point estimates and confidence limits
for the main contrasts and regressions, blocks of 1-5 dates and the
intervals used to compute δ_min. The tolerance
for p-values is four bootstrap standard errors with a minimum of 0.01.
Table 10 counts the eight stock-days common to the main and mid-month samples
once, yielding 12,857 distinct stock-days. Equation (6) includes stock fixed
effects and daily volatility. Estimates without volatility appear separately.

The equivalence bound δ_min (Section 6.2) is the edge of the 90% interval divided
by the 2021 level, i.e. a bootstrap quantile; it is compared within 0.5
percentage points.

## How the bootstrap works

**Whole dates** are resampled, not individual ticker-days. Observations within a
day share a common market shock; resampling rows would destroy that dependence
and produce intervals that are too narrow. The sample has 120 dates against
6,434 rows, so the difference matters. B = 4000 replications, seed 12345; both
are in `data/efficiency.yaml`.

Differences in means use separate draws within each period. Regressions draw
from all dates in the estimation sample. Section 7.3 uses circular blocks of
one to five consecutive sample dates, with uniformly sampled starting dates.
Blocks wrap around within each period. The last block is truncated to preserve
the number of dates in that period.

The lower bound on a bootstrap p-value is 1/(B+1): the procedure cannot return
zero, and printing "p = 0.000" would suggest an impossible event.

## Integrity

```bash
sha256sum -c CHECKSUMS.sha256
```

`VERSION.json` records the hash of the experiment configuration and the code
version the package was built with.

## Licences

Code: MIT (`LICENSE`). Data: CC BY 4.0 (`LICENSE-data`), the licence under which
the journal publishes its material. Please cite the paper (`CITATION.cff`).

## Outside the package

Checksums of the raw order-log archives are not published. Anyone who obtains
the same data from the Moscow Exchange can follow the entire pipeline from
scratch using Sections 4 and 5 of the paper together with
`data/efficiency.yaml`, but byte-level identity of the source files is not
guaranteed here.
