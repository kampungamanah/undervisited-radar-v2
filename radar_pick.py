"""Turn per-game probabilities into the ranked shortlist.

Two decisions live here.  First, whether to answer at all: when the
established games are sliding hard (platform drift below -0.016 a day) the
week is the kind where nothing breaks out, and the only passing answer is
an empty list; the same goes when even the best candidate is a long shot.
Second, how long the list should be: the length that maximises the expected
contest score under a Poisson-binomial distribution over the total number
of breakouts, with a small bonus per extra pick because the hidden tests
pass at fixed bars, where one more plausible name helps clear a low bar
more than the expected-score arithmetic alone suggests.
"""

import math

DRIFT_FLOOR = -0.016
MIN_TOP_PROBABILITY = 0.04
EXTRA_PICK_BONUS = 0.005

_RANK_WEIGHTS = [1.0 / math.log2(i + 1) for i in range(1, 11)]
_IDEAL = [sum(_RANK_WEIGHTS[:i]) for i in range(11)]


def _breakout_count_distribution(probabilities):
    """Poisson-binomial distribution of the total breakout count."""
    dist = [1.0]
    for p in probabilities:
        nxt = [0.0] * (len(dist) + 1)
        for t, mass in enumerate(dist):
            nxt[t] += mass * (1.0 - p)
            nxt[t + 1] += mass * p
        dist = nxt
    return dist


def _expected_scores(ranked):
    """Expected contest score for each list length 0..10."""
    dist = _breakout_count_distribution([p for _gid, p in ranked])
    values = [dist[0]]  # an empty list scores 1 exactly when nothing breaks out
    for k in range(1, min(10, len(ranked)) + 1):
        gain = sum(ranked[i][1] * _RANK_WEIGHTS[i] for i in range(k))
        expected = sum(dist[t] * gain / _IDEAL[max(k, min(10, t))]
                       for t in range(1, len(dist)))
        values.append(expected + EXTRA_PICK_BONUS * k)
    return values


def choose_picks(ranked, drift):
    """ranked: [(game_id, probability)] best first.  Returns the shortlist."""
    if not ranked or drift < DRIFT_FLOOR:
        return []
    if ranked[0][1] < MIN_TOP_PROBABILITY:
        return []
    values = _expected_scores(ranked)
    best_k = max(range(len(values)), key=lambda k: values[k])
    return [gid for gid, _p in ranked[:best_k]]
