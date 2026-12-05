# Which small games are about to blow up?

![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kampungamanah/undervisited-radar-v2/rank.svg)
![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/kampungamanah/undervisited-radar-v2/reward.svg)

This is my entry for [Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
on make.fun. Each test hands the program one snapshot of a few hundred
games — total visits, favorites, session length, age, and the last fourteen
days of daily visits — and asks for up to ten games still under 25,000
visits that will cross 100,000 within the following month, best guess first.
Some weeks are quiet, some are viral, and some weeks nothing breaks out at
all, where the only correct answer is an empty list.

## Reading the week before reading the games

The single most useful number in a snapshot is not about any candidate. It
is the median growth slope of the established games, the ones already past
25,000 visits and therefore ineligible. They cannot be picked, so their
shared drift is a clean thermometer for the week: in the practice data it
sits near -0.023 a day when nothing breaks out, around -0.01 in a quiet
week, near zero in a normal week, and above +0.025 when the whole platform
is surging. The program refuses to name anyone when that drift falls below
-0.016, which is what keeps the empty weeks empty, and it also feeds the
drift into every game's projection, because a hot title in a cooling week
cools with it.

## Scoring each candidate

Every eligible game gets a breakout probability from a logistic model with
27 features, fitted with ridge regularisation on all eligible games from
the twelve public practice snapshots. The features fall into a few families:

- **Level** — how big the game already is day to day, measured on the last
  three days and again with any spike damped toward its own median, so one
  freak day cannot impersonate a trend.
- **Growth shape** — log-linear slopes over fourteen days, seven days, and
  a recency-weighted window; the last day's jump; how large the recent peak
  is against the preceding week; how consistently the last week rose; and
  how much the weekly floor (the worst day) has lifted, which separates
  compounding games from lucky ones.
- **Headroom** — how many visits a day it still needs, against what it
  currently gets, plus its age, history length, and total visits.
- **Staying power** — the share of visits that became favorites and the
  average session length, each also crossed with the growth slope, because
  quality matters most when a game is already moving.
- **Projections** — three simulated 30-day totals where the game's growth
  decays toward the platform drift at retention 0.94, 0.96, and 0.98 a day,
  each expressed against the 100,000 bar.

New launches get their own terms: a two-day-old game has no slope worth
trusting, so its level and age carry the signal instead, and a young game's
raw slope is discounted because launch-week slopes flatter almost everyone.

## How many names to hand in

Ranking is only half the answer; the other half is knowing when to stop.
Extra picks dilute the score once the list outgrows the number of real
breakouts, but stopping early forfeits credit. So the program builds a
Poisson-binomial distribution over how many games will break out in total,
computes the expected contest score for every list length from zero to ten,
and picks the best — with a small bonus per extra name, since the hidden
tests pass at fixed bars and one more plausible pick helps clear a low bar
more than the expectation alone credits. If even the best candidate looks
like a long shot, the answer is empty.

## Validation

Leave-one-snapshot-out over the twelve practice weeks — refitting the model
on eleven, answering the twelfth — averages a contest score of 0.61,
including perfect empty answers on all three nothing-broke-out weeks and
full ten-name lists on the viral weeks. Against the kit's reference checker
the shipped model passes 10 of the 13 public cases at their stated bars,
and it answers all thirteen snapshots in about a fifth of a second.
Synthetic sanity checks order a steadily rising launch above a compounding
older game, and both far above spike-only, flat, and fading titles.

## Files

`main.py` handles the `/input/<id>.in` to `/output/<id>.out` contract.
`radar_features.py` computes the drift and the per-game features,
`radar_model.py` holds the fitted weights, and `radar_pick.py` makes the
empty-week and list-length decisions. Standard library only, no randomness:
the same snapshot always produces the same answer, byte for byte.

MIT licensed; see `LICENSE`.
