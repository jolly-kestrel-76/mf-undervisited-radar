"""Undervisited Radar: rank the eligible Roblox games most likely to pass
100,000 total visits within 30 days of the snapshot.

Method (fitted on the 12 public practice snapshots, leave-one-case-out
mean score 0.65, 11/12 cases passed at the 0.4 bar):

* Week type is read off the established games (visits >= 25,000): the ratio
  of their total daily visits in the last 3 days to the first 3 days.
  No-breakout practice weeks score 0.85-0.88, every breakout week 0.98+.
  Below 0.93 we answer with an empty list.
* Each eligible game gets a predicted 30-day gain: base level (mean of its
  last 3 non-zero daily counts) times 30 times exp(predicted log
  multiplier).  The log multiplier is a small ridge regression on robust
  features of the 14-day series: log-linear growth slope (spike days
  excluded, shrunk when only a few days of history exist), recent
  7-day slope, fit residual (smoothness), favourites share, session
  length, log level, week ratio, last-day jump and spike size.  New
  launches (<= 4 non-zero days) use a separate, simpler regression
  (their slope over the few days they have, favourites share and
  session length carry the signal; a one-day spike is discounted).
* Games are ranked by predicted gain / visits still needed to reach
  100,000.  Only games with a ratio above 0.35 are listed, and the list
  is capped by week type: 3 picks in a quiet week (ratio < 1.0),
  5 in a normal week, 10 in a viral week (ratio >= 1.2).  Short lists
  matter: in a quiet week a long list of mostly-wrong picks dilutes
  the score more than the extra picks can ever add.

Standard library only.  Reads /input/<id>.in, writes /output/<id>.out.
Deterministic: no randomness, ties broken by game id.
"""

import json
import math
import os
import sys

# Ridge fits on log(30-day gain / (30 * base level)), practice snapshots.
# New launches: [const, slope, favr, sess/10, logbase, age<=1, week_ratio]
B_NEW = [-0.8194790323587864, 4.400763558478924, 1.7692710880882523,
         0.384487039767828, -0.18501958342236458, 0.44410712756312243,
         1.1250001601339819]
# Established games: [const, slope, slope7, resid, favr, sess/10,
#                     logbase, week_ratio, lastjump, spike]
B_EST = [-0.22854427997934373, 7.8257215313766295, 0.25163241765597344,
         0.039976857683410534, 0.7917246365454275, 0.0834834246848188,
         -0.01179261716656795, 0.3169422032058787, -0.14191774338359708,
         -0.5183519880354824]

GATE = 0.93          # week-ratio below this: answer with an empty list
THRESHOLD = 0.35     # minimum predicted-gain / needed-visits ratio
TARGET = 100000
ELIGIBLE_BELOW = 25000


def _slope(xs, ys):
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(game, week_ratio):
    d = game.get("daily_visits") or []
    nz = [v for v in d if v > 0]
    n_nz = len(nz)
    if n_nz:
        base = sum(nz[-3:]) / min(3, n_nz)
        med = sorted(nz)[n_nz // 2]
    else:
        base = 0.0
        med = 0
    cap = 3 * max(1, med)
    xs, ys = [], []
    for i, v in enumerate(d):
        if 0 < v <= cap:
            xs.append(i)
            ys.append(math.log(v))
    slope = _slope(xs, ys)
    if 0 < n_nz < 14:
        slope *= n_nz / (n_nz + 3.0)
    xs7, ys7 = [], []
    for i in range(7, len(d)):
        v = d[i]
        if 0 < v <= cap:
            xs7.append(i)
            ys7.append(math.log(v))
    slope7 = _slope(xs7, ys7)
    resid = 0.0
    if len(xs) >= 4:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        a = my - slope * mx
        resid = math.sqrt(
            sum((y - (a + slope * x)) ** 2 for x, y in zip(xs, ys)) / len(xs))
    spike = (max(nz) / max(1, med)) if nz else 0.0
    last = nz[-1] if nz else 0
    if len(nz) > 1:
        prev = sorted(nz[:-1])[len(nz[:-1]) // 2]
    else:
        prev = last
    lastjump = last / max(1, prev)
    visits = game.get("visits", 0)
    favr = game.get("favorites", 0) / max(1, visits)
    sess = game.get("avg_session_min", 0) or 0
    age = game.get("days_since_release", 1) or 1
    return {
        "base": base,
        "slope": slope,
        "slope7": slope7,
        "resid": resid,
        "spike": spike,
        "lastjump": lastjump,
        "favr": favr,
        "sess": sess,
        "age": age,
        "nz": n_nz,
        "visits": visits,
        "logbase": math.log(max(1.0, base)),
        "wr": week_ratio,
    }


def _predicted_ratio(f):
    if f["nz"] <= 4:
        x = [1.0, f["slope"], f["favr"], f["sess"] / 10.0, f["logbase"],
             1.0 if f["age"] <= 1 else 0.0, f["wr"]]
        pred = sum(b * v for b, v in zip(B_NEW, x))
    else:
        x = [1.0, f["slope"], f["slope7"], f["resid"], f["favr"],
             f["sess"] / 10.0, f["logbase"], f["wr"],
             min(2.0, math.log(max(1.0, f["lastjump"]))),
             min(3.0, math.log(max(1.0, f["spike"])))]
        pred = sum(b * v for b, v in zip(B_EST, x))
    pred = max(-8.0, min(8.0, pred))
    gain = 30.0 * f["base"] * math.exp(pred)
    need = TARGET - f["visits"]
    if need <= 0:
        return 0.0
    return gain / need


def _week_ratio(games):
    est = [g for g in games if g.get("visits", 0) >= ELIGIBLE_BELOW]
    pool = est if est else games
    n = 0
    for g in pool:
        n = max(n, len(g.get("daily_visits") or []))
    if n < 2:
        return 1.0
    first = [0] * n
    for g in pool:
        dv = g.get("daily_visits") or []
        for i, v in enumerate(dv):
            first[i] += v
    k = min(3, n // 2) or 1
    early = sum(first[:k])
    late = sum(first[-k:])
    if early <= 0:
        return 1.0
    return late / early


def rank(snapshot):
    games = snapshot.get("games") or []
    wr = _week_ratio(games)
    if wr < GATE:
        return []
    scored = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= ELIGIBLE_BELOW:
            continue
        f = _features(g, wr)
        if f["base"] <= 0:
            continue
        scored.append((_predicted_ratio(f), str(g.get("id"))))
    scored.sort(key=lambda s: (-s[0], s[1]))
    if wr >= 1.2:
        cap = 10
    elif wr >= 1.0:
        cap = 5
    else:
        cap = 3
    return [gid for ratio, gid in scored if ratio > THRESHOLD][:cap]


def _find_case():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    # The grader mounts the case at /input and expects the answer at
    # /output; under the local process driver those mounts are host
    # directories named by MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if names:
        cid = names[0][:-3]
        return os.path.join(in_dir, names[0]), os.path.join(out_dir, cid + ".out")
    # Local fallback: a .in file next to the script or in the cwd.
    for d in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        for n in sorted(os.listdir(d)):
            if n.endswith(".in"):
                cid = n[:-3]
                return os.path.join(d, n), os.path.join(d, cid + ".out")
    raise SystemExit("no input case found")


def main():
    in_path, out_path = _find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
