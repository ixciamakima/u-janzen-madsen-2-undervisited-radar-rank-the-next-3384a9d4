# Undervisited Radar — Rank the Next Roblox Breakout

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ixciamakima/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ixciamakima/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for make.fun's [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty ($500).

`main.py` reads one snapshot JSON (`{"snapshot_date": ..., "games": [...]}`)
from `/input/<id>.in` and writes `{"ranked": [...]}` — at most 10 eligible
game ids (under 25,000 visits) most likely to reach 100,000 visits within
the 30 days after the snapshot — to `/output/<id>.out`.

## How it works

- **Trend, not level.** Each game's 14 daily visit counts are turned into
  robust features: recent level, log-linear growth slope over the whole
  window and over the last 7 days, and a spike-vs-steady-growth check
  (one-day jumps, decline from the recent peak). In the practice data a
  single-day jump over 3x never breaks out — those are fading spikes,
  while breakouts grow smoothly.
- **Staying power.** Favorites share and session length proxy whether
  growth lasts; age and the daily rate still needed to reach 100,000
  complete the picture.
- **Two models, one ranking.** A logistic regression estimates
  P(breakout); a ridge regression on log10(30-day gain) estimates
  P(gain >= 100,000 − visits). Their ranks are blended 60/40. Both were
  fitted on the 12 public practice snapshots (2,325 eligible games);
  the weights are embedded in `main.py`.
- **Week-aware pick count.** The week kind is read off the platform
  itself (median and 75th percentile of per-game last-7 / first-7 growth):
  viral weeks pick 10, normal weeks 6, quiet weeks 3 — extra picks dilute
  the score when only 2–4 games break out — and a week that looks like
  nothing will break out answers with an empty list.

Pure Python 3.13 standard library, deterministic (no randomness, ties
broken by id), ~50 ms per case — far under the 2-second cap.

Deliberately not used: game names, creators, ids and snapshot dates carry
no signal (they are drawn at random), and no practice answer is baked into
the program — the reference breakouts were used only to fit and validate
the two models above.

## Validation (public examples, kit checker)

| case | score | bar | result |
| --- | --- | --- | --- |
| ex1 | 1.000 | 1.0 | pass |
| p01 | 0.235 | 0.4 | fail |
| p02 | 0.704 | 0.4 | pass |
| p03 | 0.765 | 0.4 | pass |
| p04 | 0.433 | 0.4 | pass |
| p05 | 0.454 | 0.4 | pass |
| p06 | 0.412 | 0.4 | pass |
| p07 | 0.625 | 0.4 | pass |
| p08 | 0.934 | 0.4 | pass |
| p09 | 0.770 | 0.4 | pass |
| p10 | 1.000 | 0.4 | pass |
| p11 | 1.000 | 0.4 | pass |
| p12 | 1.000 | 0.4 | pass |

12 of 13 pass (92 of 100 dev points). Leave-one-case-out cross-validation
of the same pipeline gives mean score 0.69 with 11/12 practice passes, and
split-half validation (fit on quiet+normal weeks, test viral+none weeks
and vice versa) gives 0.88 / 0.50, so the design generalises across week
kinds rather than memorising the examples. Two runs write byte-identical
output.

## Run locally

```sh
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it reads the single `.in` file in `/input/` and writes
`/output/<id>.out`, as the grader runs it.

## License

MIT — see [LICENSE](LICENSE).
