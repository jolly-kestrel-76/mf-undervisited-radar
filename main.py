"""Undervisited Radar: pick the small Roblox games most likely to break out.

For one snapshot of game records this program writes a ranked list of at
most 10 eligible games (total visits under 25,000) that it expects to pass
100,000 total visits within 30 days of the snapshot, likeliest first.  An
empty list is the answer when no breakout is expected.

How it works
------------
1.  Week gauge.  The established games (25,000+ visits) show what kind of
    week it is: the ratio of their combined daily visits over the last
    three days to the first three days runs 0.85-0.88 in the practice
    weeks where nothing broke out and 0.98 or more in every week with
    breakouts.  Under 0.93 the program answers with an empty list, which
    is the only answer that scores in a no-breakout week.
2.  Gain model.  Each eligible game gets a forecast of its next 30 days
    of visits: recent level (mean of its last three non-zero daily
    counts) times 30 times exp(a fitted log multiplier).  The multiplier
    comes from a ridge regression over robust summaries of the 14-day
    series: a log-linear growth slope with one-day spikes trimmed and
    thin histories shrunk, the last week's own slope, the scatter around
    the fit, the favourites share, the session length, the log level,
    the week gauge, the last day's jump against the typical day and the
    biggest day's spike over the median day.  Games with at most four
    live days (fresh launches) use a second, smaller regression over
    the same momentum family - both slopes, favourites share, session
    length, log level, the gauge, the last day's jump and the spike -
    because a launch's last week is nearly all the history it has, and
    leaving that slope out (as an earlier version of this entry did)
    under-forecast every fast-climbing launch in the practice weeks.
    Both regressions were fitted here on the 12 public practice
    snapshots; leave-one-week-out refits pass 11 of the 12 at the 0.4
    bar (mean score 0.63), so the rule is not memorising one week.
3.  Shortlist.  Games are ordered by forecast gain divided by the visits
    they still need to reach 100,000; only ratios above 0.40 are kept.
    The list is capped by the week gauge - 3 names in a quiet week, 7 in
    a normal week, 10 in a viral week - because every wrong pick dilutes
    the score, and in a quiet week a long list costs more than its extra
    picks can earn.

Standard library only, no randomness: repeated runs write identical
bytes, and ties are broken by game id.  Input comes from
$MAKEFUN_INPUT_DIR/<id>.in (default /input), the answer goes to
$MAKEFUN_OUTPUT_DIR/<id>.out (default /output).
"""

import json
import math
import os
import sys

TARGET = 100000        # visits a breakout must reach within 30 days
CAP_VISITS = 25000     # eligibility: total visits below this
GATE = 0.93            # week gauge under this -> empty list
MIN_RATIO = 0.40       # keep picks with forecast gain / needed > this

# Ridge coefficients fitted on the 12 practice snapshots (lambda = 2).
# Fresh launches, features:
#   [1, growth, growth (last 7d), favourites share, session/10,
#    log level, age<=1, gauge, log last-day jump, log spike]
W_NEW = [-0.7663099687883774, 0.7618580371332893, 1.397305246876727,
         0.37861728212725887, 0.4022991279765909, -0.17399657805237298,
         0.5638269165068618, 0.9367541669974754, 0.9055477847544525,
         0.45419258436720245]
# Established games, features:
#   [1, growth, growth (last 7d), scatter, favourites share, session/10,
#    log level, gauge, log last-day jump, log spike]
W_EST = [-0.3870054027072554, 6.460975515752699, 0.6107077000727235,
         0.490034859423482, 0.5362322349288731, 0.09069248397239867,
         -0.010289884934258087, 0.38720881631904536, -0.07103302499798426,
         -0.5370237798259443]


def lin_slope(pts):
    """Least-squares slope of (x, y) points; 0.0 when degenerate."""
    n = len(pts)
    if n < 3:
        return 0.0
    sx = sum(p[0] for p in pts) / n
    sy = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - sx) ** 2 for p in pts)
    if sxx <= 0:
        return 0.0
    return sum((p[0] - sx) * (p[1] - sy) for p in pts) / sxx


def game_features(g, wr):
    """Feature dict for one game. wr = platform week ratio."""
    daily = g.get("daily_visits") or []
    live = [v for v in daily if v > 0]
    n_live = len(live)
    if n_live:
        recent = live[-3:]
        level = sum(recent) / len(recent)
        ordered = sorted(live)
        middle = ordered[n_live // 2]
    else:
        level = 0.0
        middle = 0
    ceiling = 3.0 * max(1, middle)
    pts = [(i, math.log(v)) for i, v in enumerate(daily)
           if 0 < v <= ceiling]
    growth = lin_slope(pts)
    if 0 < n_live < len(daily):
        growth *= n_live / (n_live + 3.0)  # shrink thin histories
    pts7 = [(i, math.log(daily[i])) for i in range(7, len(daily))
            if 0 < daily[i] <= ceiling]
    growth7 = lin_slope(pts7)
    scatter = 0.0
    if len(pts) >= 4:
        sx = sum(p[0] for p in pts) / len(pts)
        sy = sum(p[1] for p in pts) / len(pts)
        off = sy - growth * sx
        scatter = math.sqrt(
            sum((y - (off + growth * x)) ** 2 for x, y in pts) / len(pts))
    peak = (max(live) / max(1, middle)) if live else 0.0
    tail = live[-1] if live else 0
    if len(live) > 1:
        rest = sorted(live[:-1])
        typical = rest[len(rest) // 2]
    else:
        typical = tail
    jump = tail / max(1, typical)
    visits = g.get("visits", 0)
    return {
        "level": level,
        "growth": growth,
        "growth7": growth7,
        "scatter": scatter,
        "peak": peak,
        "jump": jump,
        "favshare": g.get("favorites", 0) / max(1, visits),
        "session": g.get("avg_session_min", 0) or 0,
        "age": g.get("days_since_release", 1) or 1,
        "n_live": n_live,
        "visits": visits,
        "loglevel": math.log(max(1.0, level)),
        "wr": wr,
    }


def week_ratio(games):
    """Platform drift: last-3-days vs first-3-days daily visits of the
    established games."""
    big = [g for g in games if g.get("visits", 0) >= CAP_VISITS]
    pool = big if big else games
    width = max((len(g.get("daily_visits") or []) for g in pool),
                default=0)
    if width < 2:
        return 1.0
    totals = [0] * width
    for g in pool:
        for i, v in enumerate(g.get("daily_visits") or []):
            totals[i] += v
    k = max(1, min(3, width // 2))
    head = sum(totals[:k])
    if head <= 0:
        return 1.0
    return sum(totals[-k:]) / head


def design_new(f):
    return [1.0, f["growth"], f["growth7"], f["favshare"],
            f["session"] / 10.0, f["loglevel"],
            1.0 if f["age"] <= 1 else 0.0, f["wr"],
            min(2.0, math.log(max(1.0, f["jump"]))),
            min(3.0, math.log(max(1.0, f["peak"])))]


def design_est(f):
    return [1.0, f["growth"], f["growth7"], f["scatter"], f["favshare"],
            f["session"] / 10.0, f["loglevel"], f["wr"],
            min(2.0, math.log(max(1.0, f["jump"]))),
            min(3.0, math.log(max(1.0, f["peak"])))]


def forecast_ratio(f):
    """Forecast 30-day gain divided by the visits still needed."""
    if f["n_live"] <= 4:
        x, w = design_new(f), W_NEW
    else:
        x, w = design_est(f), W_EST
    log_mult = sum(b * v for b, v in zip(w, x))
    log_mult = max(-8.0, min(8.0, log_mult))
    gain = 30.0 * f["level"] * math.exp(log_mult)
    need = TARGET - f["visits"]
    if need <= 0:
        return 0.0
    return gain / need


def rank(snapshot):
    games = snapshot.get("games") or []
    wr = week_ratio(games)
    if wr < GATE:
        return []
    cand = []
    for g in games:
        if g.get("visits", 0) >= CAP_VISITS:
            continue
        f = game_features(g, wr)
        if f["level"] <= 0:
            continue
        cand.append((forecast_ratio(f), str(g.get("id"))))
    cand.sort(key=lambda t: (-t[0], t[1]))
    if wr >= 1.2:
        cap = 10
    elif wr >= 1.0:
        cap = 7
    else:
        cap = 3
    return [gid for ratio, gid in cand if ratio > MIN_RATIO][:cap]


def find_case():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if names:
        cid = names[0][:-3]
        return (os.path.join(in_dir, names[0]),
                os.path.join(out_dir, cid + ".out"))
    for d in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        for n in sorted(os.listdir(d)):
            if n.endswith(".in"):
                cid = n[:-3]
                return os.path.join(d, n), os.path.join(d, cid + ".out")
    raise SystemExit("no input case found")


def main():
    in_path, out_path = find_case()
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
