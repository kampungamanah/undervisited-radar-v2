"""Logistic breakout model fitted on the 12 public practice snapshots.

Weights come from ridge-regularised logistic regression (penalty 20) over
every eligible game in the practice set, with features standardised by the
means and scales below.  Leave-one-snapshot-out validation of the whole
pipeline (this model plus the list-length rule) averages a contest score of
about 0.61 across the 12 practice weeks, including the three empty weeks.
"""

import math

INTERCEPT = -5.1784

# (weight, mean, scale) per feature, in radar_features.game_features order:
# level, damped level, slope14, slope7, recency slope, last-day jump, spike,
# rising consistency, weekly floor growth, log age, history share, headroom,
# log visits, favorites ratio, log session, favorites x slope, session x
# slope, 30-day projections at retention .94/.96/.98, platform drift, launch
# flag, launch x level, young x slope, positive slope x level, inconsistent
# spike, drift x slope.
PARAMS = [
    (0.3311, 4.7118, 1.5312),
    (0.4434, 4.6417, 1.4762),
    (0.1788, 0.1599, 1.0018),
    (-0.0070, 0.1529, 1.5101),
    (0.0862, 0.1691, 1.0433),
    (0.0054, 0.0283, 0.4881),
    (-0.2086, 0.2929, 0.6717),
    (0.2313, 0.4611, 0.2024),
    (0.3861, 0.0663, 0.9110),
    (-0.1498, 3.6517, 1.4809),
    (0.1008, 0.8523, 0.2877),
    (-0.3144, 3.3340, 1.5618),
    (-0.0484, 8.0603, 1.3150),
    (0.3360, 0.5247, 0.2985),
    (0.3225, 2.5577, 0.5574),
    (-0.0062, 0.0996, 0.9034),
    (0.0067, 0.4310, 4.0326),
    (0.2015, -1.8375, 1.4115),
    (0.2188, -1.7658, 1.5152),
    (0.2567, -1.6754, 1.6345),
    (0.5233, -0.0563, 0.9254),
    (-0.0255, 0.0563, 0.2306),
    (-0.0077, 0.3241, 1.3481),
    (-0.3725, 0.0022, 0.6632),
    (-0.1861, 0.3152, 0.7016),
    (-0.3401, 0.1505, 0.3390),
    (0.1616, 0.2521, 1.4047),
]


def breakout_probability(features):
    """Probability that this game passes 100k visits within 30 days."""
    logit = INTERCEPT
    for value, (weight, mean, scale) in zip(features, PARAMS):
        logit += weight * (value - mean) / scale
    logit = max(-30.0, min(30.0, logit))
    return 1.0 / (1.0 + math.exp(-logit))
