
import numpy as np
try:
    from munkres import Munkres
except ModuleNotFoundError:
    from scipy.optimize import linear_sum_assignment

    class Munkres:
        def compute(self, cost):
            row_ind, col_ind = linear_sum_assignment(np.asarray(cost))
            return list(zip(row_ind.tolist(), col_ind.tolist()))

import sklearn.metrics as metrics
from sklearn.metrics import adjusted_rand_score, accuracy_score, f1_score
from sklearn.metrics.cluster import normalized_mutual_info_score 



def clustering_acc(y_true, y_pred):
    """
    Calculate clustering accuracy and f1-score.

    Parameters
    - y_true: the ground truth.
    - y_pred: the predicted clustering ids.

    Returns
    - acc: clustering accuracy.
    - f1-score: macro f1-score of clustering result.
    """
    y_true = np.asarray(y_true).copy()
    y_pred = np.asarray(y_pred).copy()
    y_true = y_true - np.min(y_true)
    l1 = list(np.unique(y_true))
    l2 = list(np.unique(y_pred))
    num_class1 = len(l1)
    num_class2 = len(l2)

    cost = np.zeros((max(num_class1, num_class2), max(num_class1, num_class2)), dtype=int)
    for i, c1 in enumerate(l1):
        mps = [i1 for i1, e1 in enumerate(y_true) if e1 == c1]
        for j, c2 in enumerate(l2):
            mps_d = [i1 for i1 in mps if y_pred[i1] == c2]
            cost[i][j] = len(mps_d)
    m = Munkres()
    cost = cost.__neg__().tolist()
    indexes = m.compute(cost)
    new_predict = np.zeros(len(y_pred))
    mapping = {}
    for row, col in indexes:
        if row < num_class1 and col < num_class2:
            mapping[l2[col]] = l1[row]
    fallback = l1[0]
    for pred_label in l2:
        ai = [ind for ind, elm in enumerate(y_pred) if elm == pred_label]
        new_predict[ai] = mapping.get(pred_label, fallback)

    acc = accuracy_score(y_true, new_predict)
    f1_macro = f1_score(y_true, new_predict, average='macro')

    return acc, f1_macro


def evaluate(y_true, y_pred):
    """
    Evaluate the clustering performance.

    Parameters
    - y_true: The ground truth
    - y_pred: The predicted label

    Return
    - acc: Clustering accuracy.
    - nmi: Normalized mutual information.
    - ari: Adjusted rand score.
    - f1: F1-score.
    """
    acc, f1 = clustering_acc(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred, average_method='arithmetic')
    ari = adjusted_rand_score(y_true, y_pred)
        
    return acc, nmi, ari, f1

