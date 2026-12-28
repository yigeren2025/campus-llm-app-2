"""数据加载与切分。所有算法只依赖 numpy，便于学生逐行读懂。"""
import csv
import os
from collections import defaultdict

import numpy as np


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": _read(os.path.join(data_dir, "context.csv")),
    }


def build_matrix(inter, n_users, n_items):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def stratified_holdout_indices(y, test_ratio=0.2, seed=2026):
    """按类别分层留出训练/测试下标，返回 (train_idx, test_idx)。

    每个类别先按配额计算测试条数，再在类别内部无放回抽样。下标始终是
    输入 y 的原始下标，返回结果升序排列。
    """
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")
    n = len(y)
    if n == 0:
        empty = np.array([], dtype=int)
        return empty, empty.copy()

    classes, counts = np.unique(y, return_counts=True)
    n_test = int(round(n * test_ratio))
    quotas = counts * test_ratio
    per_class_test = np.floor(quotas).astype(int)
    remaining = n_test - int(per_class_test.sum())
    if remaining > 0:
        order = np.argsort(-(quotas - per_class_test), kind="stable")
        per_class_test[order[:remaining]] += 1
    elif remaining < 0:
        order = np.argsort(quotas - per_class_test, kind="stable")
        for cls_i in order:
            if remaining == 0:
                break
            if per_class_test[cls_i] > 0:
                per_class_test[cls_i] -= 1
                remaining += 1
        if remaining < 0:
            raise ValueError("unable to allocate class test counts")

    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for cls, n_test_cls in zip(classes, per_class_test):
        cls_indices = np.where(y == cls)[0]
        shuffled = cls_indices[rng.permutation(len(cls_indices))]
        test_parts.append(shuffled[:n_test_cls])
        train_parts.append(shuffled[n_test_cls:])

    train_idx = np.sort(np.concatenate(train_parts)) if train_parts else np.array([], dtype=int)
    test_idx = np.sort(np.concatenate(test_parts)) if test_parts else np.array([], dtype=int)
    return train_idx, test_idx


def stratified_kfold_indices(y, n_splits=5, seed=42):
    """按类别分层的 K 折下标，返回 [(train_idx, val_idx), ...]。

    每个类别在内部打乱后切成 n_splits 份；某类不能均分时，多出来的样本
    在各折之间轮转分配，使各折总分尽量均衡，并保证下标覆盖全部样本。
    """
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    n = len(y)
    if n < n_splits:
        raise ValueError("number of samples must be at least n_splits")

    classes, counts = np.unique(y, return_counts=True)
    rng = np.random.default_rng(seed)
    fold_parts = [[] for _ in range(n_splits)]
    extra_cursor = 0
    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        shuffled = cls_indices[rng.permutation(len(cls_indices))]
        base, rem = divmod(len(cls_indices), n_splits)
        extra_folds = {
            (extra_cursor + offset) % n_splits for offset in range(rem)
        }
        extra_cursor = (extra_cursor + rem) % n_splits
        position = 0
        for fold in range(n_splits):
            take = base + (1 if fold in extra_folds else 0)
            fold_parts[fold].append(shuffled[position:position + take])
            position += take

    all_indices = np.arange(n, dtype=int)
    folds = []
    for parts in fold_parts:
        val_idx = np.sort(np.concatenate(parts)) if parts else np.array([], dtype=int)
        train_idx = np.setdiff1d(all_indices, val_idx, assume_unique=False)
        folds.append((train_idx, val_idx))
    return folds


def build_text_matrix(texts, bigrams=False):
    """字符词袋计数, 返回 X, y, vocab, labels。

    默认 bigrams=False: 只使用单字符 unigram 计数, 与旧版输出完全一致。
    bigrams=True: 在 unigram 基础上追加相邻两字符的 bigram 计数; 词表
    先放排序后的单字符, 再放排序后的二元组, 便于对照特征形状。
    文本为空时不会产生 bigram 特征。
    """
    unigrams = sorted({c for t in texts for c in t["text"]})
    feature_names = list(unigrams)
    if bigrams:
        bigram_names = {
            t["text"][j:j + 2]
            for t in texts
            for j in range(len(t["text"]) - 1)
        }
        feature_names.extend(sorted(bigram_names))
    vocab = {name: i for i, name in enumerate(feature_names)}
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        text = t["text"]
        for c in text:
            X[i, vocab[c]] += 1.0
        if bigrams:
            for j in range(len(text) - 1):
                X[i, vocab[text[j:j + 2]]] += 1.0
    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    return X, y, vocab, labels


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)
