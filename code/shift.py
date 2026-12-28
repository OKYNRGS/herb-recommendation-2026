"""训练/测试分布漂移工具：重要性权重与连续块验证。

测试集是全体记录中 user_id 最大的 20%。user_id 按症状、药材在原始文件中的首次出现顺序编号，
因此记录顺序保留了原始文件的顺序，测试集相当于文件末尾连续的一段。用随机 K 折评估时，
同一来源的相邻记录会同时出现在训练与验证中，估计偏乐观；这里改为
(1) 连续块验证：只用边界之前的记录训练，验证其后与测试集等宽的一段；
(2) 重要性加权：用无标签的测试症状估计 p_test(x)/p_train(x)，使验证分数对齐测试集的症状分布。
"""
import numpy as np


def domain_features(user_ids, features, n_symptoms):
    """域分类器输入：390 维症状 0/1 多热 + 症状数 one-hot（1..8，8 表示 8 个及以上）。"""
    n = len(user_ids)
    x = np.zeros((n, n_symptoms + 8), dtype=np.float64)
    for row, uid in enumerate(user_ids):
        x[row, list(features[uid])] = 1.0
        x[row, n_symptoms + min(len(features[uid]), 8) - 1] = 1.0
    return x


def importance_weights(train_ids, test_ids, features, n_symptoms, C=1.0, cap=12.0):
    """估计每条训练记录的密度比 w(x) = p_test(x) / p_train(x)。

    以逻辑斯蒂回归区分训练记录与测试记录（样本内拟合）。指数族倾斜的性质保证：
    加权后的训练集在每个症状、每个症状数上的边际频率与测试集一致。
    w 截断到 cap 以控制方差。返回与 train_ids 等长的数组，均值约为 N_train/N_test 的倒数归一化值。
    """
    from sklearn.linear_model import LogisticRegression
    x = np.vstack([domain_features(train_ids, features, n_symptoms),
                   domain_features(test_ids, features, n_symptoms)])
    domain = np.r_[np.zeros(len(train_ids)), np.ones(len(test_ids))]
    clf = LogisticRegression(C=C, max_iter=5000).fit(x, domain)
    p = np.clip(clf.predict_proba(x[:len(train_ids)])[:, 1], 1e-4, 1 - 1e-4)
    w = p / (1 - p) * (len(train_ids) / len(test_ids))
    return np.minimum(w, cap)


def effective_sample_size(weights):
    """重要性加权的有效样本量 (Σw)² / Σw²。"""
    weights = np.asarray(weights, dtype=np.float64)
    return float(weights.sum() ** 2 / (weights ** 2).sum())


def block_splits(train_ids, starts, width, late_start=None):
    """连续块划分：对每个起点 T，用 uid < T 的记录训练，验证 [T, T+width) 内的训练记录。

    late_start 给出时额外返回“新阶段块”：验证 [late_start, 训练集末尾)，其标签来自测试集所处的数据阶段。
    返回 [(valid_ids, fit_ids, tag)]，均为升序 ID 数组。
    """
    ids = np.array(sorted(train_ids))
    splits = []
    for start in starts:
        valid = ids[(ids >= start) & (ids < start + width)]
        splits.append((valid, ids[ids < start], f"block@{start}"))
    if late_start is not None:
        splits.append((ids[ids >= late_start], ids[ids < late_start], f"late@{late_start}"))
    return splits


def random_folds(train_ids, k=5, seed=2026):
    """随机 K 折，仅用于说明随机划分的乐观偏差。"""
    ids = np.array(sorted(train_ids), dtype=np.int64)
    np.random.default_rng(seed).shuffle(ids)
    return [(np.sort(ids[i::k]), np.sort(np.concatenate([ids[j::k] for j in range(k) if j != i]))) for i in range(k)]


def temporal_split(train_ids, ratio=0.8):
    """时间顺序划分：user_id 前 80% 训练、后 20% 验证（对照用的一种更简单的划分）。"""
    ids = np.array(sorted(train_ids), dtype=np.int64)
    cut = int(len(ids) * ratio)
    return [(ids[cut:], ids[:cut])]
