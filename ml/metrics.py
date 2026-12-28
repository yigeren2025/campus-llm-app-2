"""实验用评估指标(仅 numpy), 避免各脚本各写一份口径不一致的实现。"""
import numpy as np


def classification_metrics(y_true, y_pred, labels=None):
    """Accuracy / Macro-F1 / 每类 F1。

    labels 为 None 时，使用 y_true 与 y_pred 中出现过的类别（并集）。
    返回的 per_class_f1 以字符串类别为键，便于直接写入 JSON。
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if labels is None:
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    labels = list(labels)
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    f1s, per_class = [], {}
    for c in labels:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        f1s.append(f1)
        per_class[str(c)] = round(float(f1), 4)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class_f1": per_class,
    }


def purity(y_true, y_pred):
    """聚类纯度: 每个簇取真实标签的众数, 正确数 / 样本数。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    total = 0
    for c in np.unique(y_pred):
        vals = y_true[y_pred == c]
        if len(vals):
            _, counts = np.unique(vals, return_counts=True)
            total += int(counts.max())
    return float(total / len(y_true)) if len(y_true) else 0.0


def _entropy(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log(p)).sum())


def normalized_mutual_info(y_true, y_pred):
    """NMI(y_true; y_pred) = I / sqrt(H(y_true) H(y_pred)), 取值 [0, 1]。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ut, up = np.unique(y_true, return_inverse=True)
    vt, vp = np.unique(y_pred, return_inverse=True)
    n = len(y_true)
    if n == 0:
        return 0.0
    table = np.zeros((len(ut), len(vt)), dtype=float)
    np.add.at(table, (up, vp), 1.0)
    pi = table.sum(axis=1) / n
    pj = table.sum(axis=0) / n
    pij = table / n
    mi = 0.0
    for i in range(len(ut)):
        for j in range(len(vt)):
            if pij[i, j] > 0:
                mi += pij[i, j] * np.log(pij[i, j] / (pi[i] * pj[j]))
    hi, hj = _entropy(table.sum(axis=1)), _entropy(table.sum(axis=0))
    denom = np.sqrt(hi * hj)
    return float(mi / denom) if denom > 0 else 0.0


def mean_std(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return 0.0, 0.0
    return float(values.mean()), float(values.std(ddof=0))
