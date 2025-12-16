import numpy as np


def ensemble_score(scores_list, weights=None):
    scores_array = np.array(scores_list)
    if weights is None:
        weights = np.ones(scores_array.shape[0]) / scores_array.shape[0]
    weighted_scores = weights[:, np.newaxis] * scores_array
    combined_scores = weighted_scores.sum(axis=0)
    return combined_scores


def assess_threat(score, threshold_low=0.3, threshold_high=0.6):
    if score < threshold_low:
        return 'Low'
    elif score < threshold_high:
        return 'Medium'
    else:
        return 'High'
