"""Undervisited Radar entry: rank sub-25k games likeliest to pass 100k.

Reads each snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out.  Deterministic, standard library only, and fast: a few
hundred games of arithmetic per snapshot.
"""

import glob
import json
import os

from radar_features import game_features, platform_drift
from radar_model import breakout_probability
from radar_pick import choose_picks


def rank_snapshot(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    scored = []
    for game in games:
        if game["visits"] >= 25000:
            continue
        probability = breakout_probability(game_features(game, drift))
        scored.append((game["id"], probability))
    # Explicit id tie-break: identical probabilities must order identically
    # on every run, whatever order the snapshot listed the games in.
    scored.sort(key=lambda item: (-item[1], item[0]))
    return choose_picks(scored, drift)


def main():
    os.makedirs("/output", exist_ok=True)
    for in_path in sorted(glob.glob("/input/*.in")):
        with open(in_path, "r", encoding="utf-8-sig") as handle:
            snapshot = json.load(handle)
        answer = {"ranked": rank_snapshot(snapshot)}
        name = os.path.basename(in_path)[:-3] + ".out"
        with open(os.path.join("/output", name), "w", encoding="utf-8") as handle:
            json.dump(answer, handle)
            handle.write("\n")


if __name__ == "__main__":
    main()
