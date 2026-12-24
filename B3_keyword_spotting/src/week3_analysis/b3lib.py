# b3lib - shared, documented scoring/detection definitions for Person C streaming work.
# Every streaming metric in PersonC_Final uses ONLY these functions so that all
# operating points are comparable.
#
# SCORING DEFINITION "S1" (identical to week3 notebook cell M70, the 43-audible-event table):
#   * window_end_s[k] = END time of the k-th 1 s analysis window (hop 0.25 s).
#   * A window "fires" when score >= threshold.
#   * Episodes: firing windows are merged; a firing window starts a NEW episode only if
#     t - (start time of the previous episode) > refractory_s (default 1.0 s).
#   * Each episode is represented by its first firing window [t-1, t].
#   * An episode is a TP if [t-1, t] overlaps a not-yet-matched GT interval [a, b]
#     (t-1 <= b and t >= a); intervals are searched in time order.
#   * Episodes overlapping only already-matched intervals, or no interval, are FPs
#     (S1 does not split duplicates out; we report them separately as 'dup').
#   * Recall is over the 43 AUDIBLE intervals; the 7 digitally silent intervals are excluded
#     from both the TP pool and are not counted as FP targets (an episode overlapping a
#     silent interval only would be an FP under S1 - we report how often this happens).
#   * FP/hour = FP / (1200 s / 3600).
import numpy as np

STREAM_HOURS = 1200.0 / 3600.0


def episodes_from_scores(t_end, score, thr, refractory_s=1.0):
    fire = t_end[score >= thr]
    eps = []
    for t in fire:
        if not eps or t - eps[-1] > refractory_s:
            eps.append(float(t))
    return np.array(eps)


def score_s1(eps, intervals, event_ids, win_s=1.0, hours=STREAM_HOURS):
    """Scoring S1. Returns dict + per-episode labels ('tp', 'dup', 'fp')."""
    matched, labels, match_of = set(), [], []
    for t in eps:
        ds, de = t - win_s, t
        over = [j for j in event_ids if ds <= intervals[j, 1] and de >= intervals[j, 0]]
        new = [j for j in over if j not in matched]
        if new:
            matched.add(new[0]); labels.append('tp'); match_of.append(new[0])
        elif over:
            labels.append('dup'); match_of.append(over[0])
        else:
            labels.append('fp'); match_of.append(-1)
    tp = len(matched); n = len(event_ids)
    fp = sum(l != 'tp' for l in labels)
    dup = sum(l == 'dup' for l in labels)
    return dict(TP=tp, FN=n - tp, FP=fp, dup=dup, unmatched_FP=fp - dup,
                recall=tp / n, FP_per_h=fp / hours, episodes=len(eps)), labels, match_of, matched


def smooth(score, avg):
    if avg <= 1:
        return score
    return np.convolve(score, np.ones(avg) / avg, mode='full')[:len(score)]
