"""Predict a SABRE mode from two pilot trials; replay the remaining K=20 budget."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from qta.adaptive_sabre import load, replay
from qta.validation import clustered


def features(key, runs):
    (ta, a), (tb, b) = runs[0][0], runs[1][0]
    n = int(key[1].rsplit("_", 1)[1])
    return [n, int(key[0] == "torino"), a/n, b/n, np.log(a/b), np.log(ta/tb)]


def schedule(runs, budget, prediction):
    """Try both once, then use 4:1 for a predicted gap of at least one percent."""
    if abs(prediction) < .01:
        return replay(runs[:2], budget, 1, 1)[0]
    preferred = int(prediction > 0)
    count = [0, 0]
    best, total = float("inf"), 0.
    for step in range(sum(map(len, runs[:2]))):
        arm = step if step < 2 else (1-preferred if (step-2) % 5 == 4 else preferred)
        if count[arm] == len(runs[arm]):
            arm = 1-arm
        seconds, gates = runs[arm][count[arm]]
        if total + seconds > budget:
            break
        total += seconds
        best = min(best, gates)
        count[arm] += 1
    return best


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train = load(args.data / "sabre_absorb")
    test = load(args.data / "sabre_absorb_holdout")
    family = lambda k: k[1].rsplit("_", 1)[0]
    if set(map(family, train)) & set(map(family, test)):
        raise ValueError("Overlapping families")
    X = [features(k, r) for k, r in train.items()]
    y = [np.log(min(n for _, n in a[1:]) / min(n for _, n in b[1:])) for a, b, _ in train.values()]
    model = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=5, random_state=42).fit(X, y)
    predicted = model.predict([features(k, r) for k, r in test.items()])
    rows = []
    for (key, runs), pred in zip(test.items(), predicted):
        budget = sum(t for t, _ in runs[-1])
        if sum(r[0][0] for r in runs[:2]) > budget:
            raise ValueError("Pilot trials exceed budget")
        fixed = replay(runs[:2], budget, 1, 1)[0]
        learned = schedule(runs, budget, pred)
        adaptive = replay(runs[:2], budget, 5, 1)[0]
        rows.append(dict(device=key[0], circuit=key[1], family=family(key), predicted=pred, fixed=fixed,
                         learned=learned, adaptive=adaptive, plain=min(n for _, n in runs[-1]),
                         log_ratio=np.log(learned/fixed)))
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "predictions.csv", index=False)
    report = clustered(frame, "family")
    pd.DataFrame([report]).to_csv(args.out / "clusters.csv", index=False)
    print(report)


if __name__ == "__main__":
    main()
