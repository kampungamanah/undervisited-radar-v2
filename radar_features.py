"""Feature extraction for one game record, plus the platform drift estimate.

Everything is computed from the snapshot alone: the 14 daily counts, total
visits, favorites, session length and age.  Slopes are least-squares fits on
log daily visits, so a slope of 0.1 means roughly +10% per day.
"""

import math
import statistics


def _slope(points, weights=None):
    """Weighted least-squares slope of (day, log visits) points."""
    if len(points) < 2:
        return 0.0
    if weights is None:
        weights = [1.0] * len(points)
    total_w = sum(weights)
    mean_x = sum(w * x for w, (x, _y) in zip(weights, points)) / total_w
    mean_y = sum(w * y for w, (_x, y) in zip(weights, points)) / total_w
    denom = sum(w * (x - mean_x) ** 2 for w, (x, _y) in zip(weights, points))
    if denom <= 0:
        return 0.0
    return sum(w * (x - mean_x) * (y - mean_y)
               for w, (x, y) in zip(weights, points)) / denom


def _log_points(daily):
    return [(i, math.log(v + 1)) for i, v in enumerate(daily) if v > 0]


def platform_drift(games):
    """Median daily log-slope of established games (>= 25k visits).

    Established titles are not breakout candidates, so their shared slope is
    a clean read on the week itself: strongly negative in a week where
    nothing breaks out, near zero in a normal week, clearly positive when
    the whole platform is surging.
    """
    slopes = [_slope(_log_points(g["daily_visits"]))
              for g in games if g["visits"] >= 25000]
    return statistics.median(slopes) if slopes else 0.0


def _projection(level, growth, drift, retention, visits):
    """Log of projected 30-day total over the 100k bar.

    Growth decays geometrically toward the platform drift: a hot game keeps
    most of its edge for a while, then cools to whatever the week is doing.
    """
    total = float(visits)
    current = level
    for t in range(30):
        current += drift + (growth - drift) * (retention ** t)
        total += math.exp(min(current, 15.0))
    return max(-3.0, min(3.0, math.log(total / 100000.0)))


def game_features(game, drift):
    """The 27 model features for one eligible game, in model order."""
    daily = game["daily_visits"]
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    values = [v for _i, v in nonzero]
    logs = [math.log(v + 1) for v in values]
    history = len(values)

    last3 = logs[-3:]
    level = sum(last3) / len(last3) if last3 else 0.0
    median_log = statistics.median(logs) if logs else 0.0
    damped = (sum(min(x, median_log + 0.9) for x in last3) / len(last3)
              if last3 else 0.0)

    slope14 = _slope(_log_points(daily))
    slope7 = _slope([(i, math.log(v + 1)) for i, v in nonzero[-7:]])
    slope_weighted = _slope(
        _log_points(daily),
        [0.85 ** (len(daily) - 1 - i) for i, _v in nonzero])

    jump = (math.log((values[-1] + 1) / (values[-2] + 1))
            if len(values) >= 2 else 0.0)
    previous = values[-8:-1] if len(values) > 1 else values
    spike = (math.log((max(values[-3:]) + 1) / (statistics.median(previous) + 1))
             if previous else 0.0)

    ups = [1 if values[i] > values[i - 1] else 0
           for i in range(max(1, len(values) - 7), len(values))]
    consistency = sum(ups) / len(ups) if ups else 0.5

    if history >= 10:
        floor_growth = math.log((min(values[-7:]) + 1)
                                / (min(values[:7]) + 1)) / 7.0
    else:
        floor_growth = slope14

    age = game["days_since_release"]
    visits = game["visits"]
    needed_per_day = max(1, 100000 - visits) / 30.0
    headroom = math.log(needed_per_day / math.exp(level))
    fav_ratio = game["favorites"] / max(1, visits)
    log_session = math.log1p(game["avg_session_min"])

    growth = slope7 if history >= 4 else max(slope14, 0.05)
    proj94 = _projection(level, growth, drift, 0.94, visits)
    proj96 = _projection(level, growth, drift, 0.96, visits)
    proj98 = _projection(level, growth, drift, 0.98, visits)

    launch = 1.0 if age <= 2 else 0.0
    young = 1.0 if age <= 5 else 0.0

    return [
        level,
        damped,
        slope14 * 10,
        slope7 * 10,
        slope_weighted * 10,
        jump,
        spike,
        consistency,
        floor_growth * 10,
        math.log1p(age),
        history / 14.0,
        headroom,
        math.log(visits + 1),
        fav_ratio * 10,
        log_session,
        fav_ratio * 10 * slope7 * 10,
        log_session * slope7 * 10,
        proj94,
        proj96,
        proj98,
        drift * 50,
        launch,
        launch * level,
        young * slope7 * 10,
        max(0.0, slope7) * level,
        (1.0 - consistency) * max(0.0, spike),
        drift * 50 * slope7 * 10,
    ]
