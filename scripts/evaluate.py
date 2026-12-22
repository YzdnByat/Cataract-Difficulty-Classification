"""Recompute paired out-of-fold macro-F1 from group-level contingency counts."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'results'


def macro(counts):
    # Last dimension contains TP, reference support and prediction support per class.
    tp, ref, pred = np.split(counts, 3, axis=-1)
    return (2 * tp / np.maximum(ref + pred, 1)).mean(axis=-1)


def evaluate(data, classes, rng, repeats=10000):
    groups = []
    for _, fold in data.groupby('outer_fold'):
        ids, index = np.unique(fold.group, return_inverse=True)
        counts = np.zeros((len(ids), 2, 3 * classes), dtype=np.int64)
        truth = fold.label.to_numpy()[:, None] == np.arange(classes)
        for j, model in enumerate(['cnn', 'swin']):
            guess = fold[model].to_numpy()[:, None] == np.arange(classes)
            rows = np.hstack([truth & guess, truth, guess]) * fold.frames.to_numpy()[:, None]
            np.add.at(counts[:, j], index, rows)
        groups.append(counts)
    scores = 100 * macro(np.concatenate(groups).sum(axis=0))
    # Sample whole groups within each fold, retaining both predictions together.
    samples = np.zeros((repeats, 2, 3 * classes), dtype=np.int64)
    for batch in samples:
        for counts in groups:
            draw = rng.integers(len(counts), size=len(counts))
            batch += counts[draw].sum(axis=0)
    cnn, swin = macro(samples).T
    interval = np.percentile(100 * (swin - cnn), [2.5, 97.5])
    return [int(data.frames.sum()), data.group.nunique(), *scores, scores[1]-scores[0], *interval]


def main():
    data = pd.read_csv(ROOT / 'paired_counts.csv')
    rng = np.random.default_rng(42)
    rows = {}
    for task, classes in [('severity', 4), ('poor_dilation', 2)]:
        subset = data[data.task == task]
        rows[task] = evaluate(subset, classes, rng)
        ref = pd.read_csv(ROOT / f'{task}_pooled_metrics.csv')
        expected = ref.sort_values('model').macro_f1.to_numpy() * 100
        np.testing.assert_allclose(rows[task][2:4], expected)
    rows['farabi'] = evaluate(data[data.farabi], 3, np.random.default_rng(42))
    table = pd.DataFrame.from_dict(rows, orient='index', columns=[
        'frames', 'groups', 'cnn_pct', 'swin_pct', 'delta_pp', 'low_pp', 'high_pp'])
    print(table.round(4).to_string())


if __name__ == '__main__':
    main()
