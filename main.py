#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) to /output/<id>.out, the games
most likely to reach 100,000 visits within the 30 days after the snapshot.

Method (fitted on the 12 public practice snapshots, 2,325 eligible games):
  * Per game, robust trend features from its 14 daily visit counts: recent
    level, log-linear growth slope (whole window and last 7 days), a
    spike-vs-steady-growth check (one-day jumps, decline from the recent
    peak), favorites share and session length as staying-power proxies,
    age, and the daily rate still needed to reach 100,000.
  * Two models score every eligible game: a logistic regression for
    P(breakout), and a ridge regression for log10(30-day gain) turned into
    P(gain >= 100,000 - visits) with a normal residual.  The final order
    blends their ranks 60/40.
  * The week kind is read off the platform itself (median and 75th
    percentile of per-game last-7-days / first-7-days growth): viral weeks
    pick 10, normal weeks 6, quiet weeks 3, and a week that looks like
    nothing will break out answers with an empty list.
  * Spike games (a single day jumping >3x) essentially never break out in
    the practice data; the trend features push them down the ranking.

Pure standard library, deterministic (no randomness, ties broken by id),
fast: far under the 2-second cap on 340-game snapshots.

Local validation (kit checker, `node examples/reference/checker/pack/main.ts`):
12 of 13 public examples pass -- ex1 scores 1.000 and 11 of 12 practice
snapshots pass at bar 0.4 (92 of 100 dev points); the one miss is p01
(0.235), whose second breakout is a 3-day-old launch with a falling last
three days.  Leave-one-case-out cross-validation of the same pipeline
(fit on 11 snapshots, test the held-out one) gives mean score 0.69 and
11/12 passes, and split-half validation (fit on quiet+normal weeks, test
viral+none weeks and vice versa) gives 0.88 / 0.50, so the design is not
overfit to any single week kind.  Runtime is ~50 ms per case; two runs
write byte-identical output.
"""

import json
import math
import os
import sys

# --- Fitted weights -------------------------------------------------------
# Logistic regression (21 features) and ridge regression on log10(gain + 1),
# both fitted on the 12 public practice snapshots.  MU / SD are the shared
# feature standardisation of the training set.
LR_W = [
    0.45066111969683015,
    0.751642531575069,
    -0.3836074503757348,
    0.5524398621939196,
    -0.053857186563819964,
    -0.5136414068301676,
    0.04402478686289769,
    -0.16924607631058816,
    -0.35348907929176,
    -0.08954028306938185,
    0.28654897358803405,
    0.2904596941245998,
    0.18821030346815382,
    0.1325880649961281,
    0.054386934272902435,
    0.4388241254385627,
    0.27780688223218636,
    -0.6833647683577414,
    0.08299648190158969,
    0.2506672448115855,
    -0.24705109431915215,
]
LR_B = -5.013219988325023
MU = [
    2.0464949409374382,
    2.0531341411552986,
    1.0811038166182692,
    0.014944928995248298,
    0.014250967803909897,
    -0.00069396119133848,
    0.38477130372307183,
    0.5546178924506509,
    0.24064819657883177,
    0.7568356374807994,
    0.08740603650209444,
    0.052467210006016916,
    0.6949354838709673,
    3.5727746340272803,
    3.494239930543406,
    -3.333556031523529,
    0.6025806451612903,
    0.2130354647761334,
    0.008378698724612731,
    0.01146784660585336,
    0.14365591397849461,
]
SD = [
    0.6714680968773309,
    0.6822803577168756,
    1.931330747794102,
    0.08596166689102135,
    0.14197414331596653,
    0.10734138370054008,
    0.33523025513368887,
    0.8814957373956904,
    0.24748100852634924,
    0.6916790586435295,
    0.39964902512538336,
    0.02984697592663667,
    0.38740678636009845,
    1.5817431165028097,
    0.031041958611389277,
    1.5789591261701603,
    1.5110751741731308,
    0.21197789417881743,
    0.05137057172915164,
    0.06685501370114935,
    0.35074049247124817,
]
RG_W = [
    0.20752004862247722,
    0.2916690280307958,
    -0.11554598364679478,
    0.14455010511503938,
    -0.025265171923837464,
    -0.14917610126269695,
    -0.021094449200295094,
    -0.010658651720522334,
    -0.01876464243749971,
    -0.04778818193305261,
    0.03694782224860934,
    0.022734791588075485,
    0.02534644213391582,
    -0.024263991802937278,
    0.020719296038417427,
    0.20226513368813398,
    0.01587225765352209,
    -0.225117201966597,
    0.03394674528910634,
    0.04384108617348319,
    -0.007553570693740751,
    3.4784685050054476,
]
RG_SIGMA = 0.2699111371327974

KMAP = {"none": 0, "quiet": 3, "normal": 6, "viral": 10}


def _loglin(xs, ys):
    """Least-squares slope / intercept / residual-std / R^2 of y ~ x."""
    n = len(xs)
    if n < 3:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    inter = my - slope * mx
    resid = [y - (slope * x + inter) for x, y in zip(xs, ys)]
    rstd = math.sqrt(sum(r * r for r in resid) / n)
    sstot = sum((y - my) ** 2 for y in ys)
    ssres = sum(r * r for r in resid)
    r2 = 1.0 - ssres / sstot if sstot > 0 else 0.0
    return slope, rstd, r2


def features(g):
    """21 trend / quality features for one game record."""
    dv = [float(v) for v in g.get("daily_visits", [])]
    n = len(dv)
    visits = float(g.get("visits", 0))
    fav = float(g.get("favorites", 0)) / visits if visits > 0 else 0.0
    sess = float(g.get("avg_session_min", 0))
    age = max(1, int(g.get("days_since_release", 1)))
    need = (100000.0 - visits) / 30.0

    first7 = dv[:7]
    last7 = dv[-7:]
    f7 = sum(first7) / 7.0
    l7 = sum(last7) / 7.0
    l3 = sum(dv[-3:]) / 3.0 if n else 0.0
    last = dv[-1] if n else 0.0

    idx = [t for t in range(n) if dv[t] > 0]
    npos = len(idx)
    if npos >= 3:
        xs = [float(t) for t in idx]
        ys = [math.log(dv[t] + 1.0) for t in idx]
        slope, rstd, r2 = _loglin(xs, ys)
    else:
        slope, rstd, r2 = 0.0, 0.0, 0.0
    idx7 = [t for t in idx if t >= n - 7]
    if len(idx7) >= 3:
        xs7 = [float(t) for t in idx7]
        ys7 = [math.log(dv[t] + 1.0) for t in idx7]
        slope7, _, _ = _loglin(xs7, ys7)
    else:
        slope7 = slope

    maxjump = 1.0
    for t in range(1, n):
        if dv[t - 1] >= 20.0:
            jump = dv[t] / dv[t - 1]
            if jump > maxjump:
                maxjump = jump
    lastmax = max(last7) if last7 else 0.0
    decline = last / lastmax if lastmax > 0 else 1.0
    peakpos = 0
    for t in range(1, n):
        if dv[t] > dv[peakpos]:
            peakpos = t
    since_peak = (n - 1) - peakpos if n else 0
    # Spike / decline signals are noise on a 1-3 day history: gate them.
    gate = 1.0 if npos >= 7 else (0.25 if npos >= 4 else 0.0)
    zeros7 = sum(1 for v in last7 if v == 0)

    return [
        math.log10(l3 + 1.0),
        math.log10(last + 1.0),
        math.log((l7 + 1.0) / (f7 + 1.0)),
        slope,
        slope7,
        slope7 - slope,
        r2,
        math.log(maxjump) * gate,
        (1.0 - decline) * gate,
        since_peak * gate / 7.0,
        math.log((l3 + 1.0) / (l7 + 1.0)),
        fav,
        sess / 20.0,
        math.log(age),
        math.log10(need) if need > 0 else 0.0,
        math.log((l3 + 1.0) / need) if need > 0 else 0.0,
        float(zeros7),
        rstd,
        slope * fav * 10.0,
        slope * (sess / 20.0),
        1.0 if age <= 5 else 0.0,
    ]


def _sigmoid(z):
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _rankdata(values):
    """Average ranks (1-based) in input order, like scipy rankdata."""
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def classify_week(games):
    """'none' | 'quiet' | 'normal' | 'viral' from platform-wide growth."""
    ratios = []
    for g in games:
        if float(g.get("visits", 0)) >= 25000:
            continue
        dv = g.get("daily_visits", [])
        f = sum(dv[:7])
        if f > 50:
            ratios.append(sum(dv[-7:]) / float(f))
    if not ratios:
        return "quiet"
    ratios.sort()
    m = len(ratios)
    med = (ratios[m // 2] if m % 2 == 1
           else (ratios[m // 2 - 1] + ratios[m // 2]) / 2.0)
    p75 = ratios[3 * m // 4]
    f1 = sum(1 for r in ratios if r > 1.0) / m
    if p75 < 1.35 and med < 0.97 and f1 < 0.43:
        return "none"
    if p75 < 2.0:
        return "quiet"
    if p75 < 2.9:
        return "normal"
    return "viral"


def rank_games(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if float(g.get("visits", 0)) < 25000]
    if not eligible:
        return []
    feats = [features(g) for g in eligible]
    p_lr = []
    p_gain = []
    for g, x in zip(eligible, feats):
        z = LR_B
        pred = RG_W[-1]
        for j in range(len(x)):
            xs = (x[j] - MU[j]) / SD[j]
            z += LR_W[j] * xs
            pred += RG_W[j] * xs
        p_lr.append(_sigmoid(z))
        need_total = 100000.0 - float(g.get("visits", 0))
        p_gain.append(1.0 - _norm_cdf(
            (math.log10(need_total) - pred) / RG_SIGMA))
    n = len(eligible)
    r_lr = _rankdata(p_lr)
    r_gain = _rankdata(p_gain)
    scored = []
    for i, g in enumerate(eligible):
        score = 0.6 * (r_lr[i] / n) + 0.4 * (r_gain[i] / n)
        scored.append((score, str(g.get("id", "")), g))
    # Highest blended rank first; id breaks ties deterministically.
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = KMAP[classify_week(games)]
    return [gid for _, gid, _ in scored[:k]]


def main(argv):
    if len(argv) >= 2:
        in_path = argv[1]
        out_path = argv[2] if len(argv) >= 3 else None
    else:
        in_dir = "/input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            return 1
        in_path = os.path.join(in_dir, names[0])
        out_path = None
    case_id = os.path.basename(in_path)
    if case_id.endswith(".in"):
        case_id = case_id[:-3]
    if out_path is None:
        out_path = os.path.join("/output", case_id + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
