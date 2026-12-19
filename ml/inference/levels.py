import pandas as pd


def to_level(score):
    """Relative level of each score among the scores given (same rule as ml/common.py to_level).

    Quantile cut-offs on the positive scores: above the median 'medium', above the 80th percentile 'high',
    above the 95th 'severe'. This ranks districts against each other; it is not a probability or a warning.
    """
    s = pd.Series(score).reset_index(drop=True)
    lv = pd.Series("low", index=s.index)
    pos = s[s > 0]
    if len(pos) >= 4:
        q = pos.quantile([.5, .8, .95]).values
        lv[s > q[0]] = "medium"
        lv[s > q[1]] = "high"
        lv[s > q[2]] = "severe"
    return lv.values
