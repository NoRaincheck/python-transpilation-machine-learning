from __future__ import annotations

from ..ndlib import NdArray, array


def accuracy_score(y_true: NdArray, y_pred: NdArray) -> float:
    n = int(y_true.shape[0])
    correct = 0.0
    for i in range(n):
        if float(y_true.data.flat[i]) == float(y_pred.data.flat[i]):
            correct += 1.0
    return correct / float(n)


def mean_squared_error(y_true: NdArray, y_pred: NdArray) -> float:
    n = float(y_true.shape[0])
    total = 0.0
    for i in range(int(n)):
        d = float(y_true.data.flat[i]) - float(y_pred.data.flat[i])
        total += d * d
    return total / n


def mean_absolute_error(y_true: NdArray, y_pred: NdArray) -> float:
    n = float(y_true.shape[0])
    total = 0.0
    for i in range(int(n)):
        d = float(y_true.data.flat[i]) - float(y_pred.data.flat[i])
        total += abs(d)
    return total / n


def r2_score(y_true: NdArray, y_pred: NdArray) -> float:
    n = float(y_true.shape[0])
    mean_true = 0.0
    for i in range(int(n)):
        mean_true += float(y_true.data.flat[i])
    mean_true /= n

    ss_res = 0.0
    ss_tot = 0.0
    for i in range(int(n)):
        diff_res = float(y_true.data.flat[i]) - float(y_pred.data.flat[i])
        ss_res += diff_res * diff_res
        diff_tot = float(y_true.data.flat[i]) - mean_true
        ss_tot += diff_tot * diff_tot

    if ss_tot == 0.0:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def confusion_matrix(y_true: NdArray, y_pred: NdArray, labels: NdArray | None = None) -> NdArray:
    if labels is None:
        all_vals: list[float] = []
        for i in range(int(y_true.shape[0])):
            val = float(y_true.data.flat[i])
            found = False
            for v in all_vals:
                if v == val:
                    found = True
                    break
            if not found:
                all_vals.append(val)
        for i in range(int(y_pred.shape[0])):
            val = float(y_pred.data.flat[i])
            found = False
            for v in all_vals:
                if v == val:
                    found = True
                    break
            if not found:
                all_vals.append(val)
        labels = array(all_vals)
    else:
        all_vals = [float(labels.data.flat[i]) for i in range(int(labels.shape[0]))]

    n_classes = len(all_vals)
    n = int(y_true.shape[0])
    matrix = [[0.0] * n_classes for _ in range(n_classes)]
    for i in range(n):
        true_val = float(y_true.data.flat[i])
        pred_val = float(y_pred.data.flat[i])
        true_idx = 0
        pred_idx = 0
        for j in range(n_classes):
            if all_vals[j] == true_val:
                true_idx = j
            if all_vals[j] == pred_val:
                pred_idx = j
        matrix[true_idx][pred_idx] += 1.0

    flat = []
    for row in matrix:
        for val in row:
            flat.append(val)
    return NdArray.from_numpy(__import__("numpy").array(flat, dtype=__import__("numpy").float32).reshape((n_classes, n_classes)))


def log_loss(y_true: NdArray, y_pred: NdArray, eps: float = 1e-15) -> float:
    n = float(y_true.shape[0])
    total = 0.0
    for i in range(int(n)):
        p = float(y_pred.data.flat[i])
        y = float(y_true.data.flat[i])
        if p < eps:
            p = eps
        if p > 1.0 - eps:
            p = 1.0 - eps
        total += y * __import__("math").log(p) + (1.0 - y) * __import__("math").log(1.0 - p)
    return -total / n
