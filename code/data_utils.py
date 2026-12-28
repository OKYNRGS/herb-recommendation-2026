"""数据读取、词表对齐、症状特征构造（多热通道 + 名称语义通道）、指标与提交文件。"""
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path, columns):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != columns:
            raise ValueError(f"{path}: 表头应为 {columns}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: 文件为空或列数错误")
    return rows


def _integer(value):
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"非法编号: {value}")
    return int(value)


def _id_list(value, upper):
    ids = json.loads(value)
    if (not isinstance(ids, list) or not ids or
            any(type(i) is not int or not 0 <= i < upper for i in ids)):
        raise ValueError("symptom_ids 必须是非空、合法编号的 JSON 整数数组")
    if len(set(ids)) != len(ids):
        raise ValueError("symptom_ids 不能包含重复编号")
    return ids


def _vocabulary(path, id_column, name_column):
    values = {}
    for row in read_csv(path, [id_column, name_column]):
        idx, name = _integer(row[id_column]), row[name_column]
        if idx in values or not name.strip():
            raise ValueError("词表包含重复编号或空名称")
        values[idx] = name
    if set(values) != set(range(len(values))) or len(set(values.values())) != len(values):
        raise ValueError("词表须从0连续编号，且名称不能重复")
    return [values[i] for i in range(len(values))]


def load_dataset(data_dir):
    """读取词表、症状特征、训练交互与测试记录。

    返回 (herbs, symptoms, features, labels, test)：
    herbs/symptoms 为按 ID 排列的名称列表；features 为全部记录（训练+测试）的症状 ID 列表；
    labels 为训练记录的药材 ID 集合；test 为测试记录的症状 ID 列表。
    """
    data_dir = Path(data_dir)
    herbs = _vocabulary(data_dir / "items.csv", "item_id", "herb_name")
    symptoms = _vocabulary(data_dir / "symptoms.csv", "symptom_id", "symptom_name")
    features, labels, test = {}, {}, {}
    for filename, target in [("user_features.csv", features), ("test.csv", test)]:
        for row in read_csv(data_dir / filename, ["user_id", "symptom_ids"]):
            uid = _integer(row["user_id"])
            if uid in target:
                raise ValueError(f"{filename}: 重复 user_id {uid}")
            target[uid] = _id_list(row["symptom_ids"], len(symptoms))
    for row in read_csv(data_dir / "train_interactions.csv", ["user_id", "item_id"]):
        uid, item = _integer(row["user_id"]), _integer(row["item_id"])
        if uid not in features or uid in test or not 0 <= item < len(herbs):
            raise ValueError("训练交互包含未知用户、测试用户或非法药品")
        positive = labels.setdefault(uid, set())
        if item in positive:
            raise ValueError("train_interactions.csv 包含重复交互")
        positive.add(item)
    if set(features) != set(labels) | set(test):
        raise ValueError("全局用户必须恰好由训练交互用户和测试用户组成")
    if any(uid not in features or values != features[uid] for uid, values in test.items()):
        raise ValueError("测试症状与 user_features.csv 不一致")
    return herbs, symptoms, features, labels, test


def load_name_vectors(features_dir, symptoms=None, herbs=None):
    """读取随包提供的 BGE 名称向量并按行做 L2 归一化：症状 (390, 512)、药材 (805, 512)。

    给出词表时核对向量行与词表 ID、名称一一对应（语义通道按症状 ID 直接取对应的行）。
    """
    out = []
    for filename, id_key, name_key, names in (("symptom_bge.npz", "symptom_ids", "symptom_names", symptoms),
                                              ("herb_bge.npz", "item_ids", "herb_names", herbs)):
        with np.load(Path(features_dir) / filename, allow_pickle=False) as artifact:
            if names is not None and (artifact[id_key].tolist() != list(range(len(names))) or artifact[name_key].tolist() != list(names)):
                raise ValueError(f"{filename}: ID 或名称与词表不一致")
            matrix = artifact["vectors"].astype(np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != 512:
            raise ValueError("名称向量应为 (词表大小, 512) 矩阵")
        norm = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(matrix).all() or not np.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError("名称向量含非有限值或零向量")
        out.append(matrix / norm)
    return out[0], out[1]


def symptom_idf(train_ids, features, n_symptoms):
    """以训练记录计算症状逆频率权重 w_s = log((N+1)/(c(s)+1)) + 1。"""
    counts = symptom_counts(train_ids, features, n_symptoms)
    return np.log((len(train_ids) + 1) / (counts + 1)) + 1


def symptom_counts(train_ids, features, n_symptoms):
    """每个症状在训练记录中出现的次数。"""
    counts = np.zeros(n_symptoms, dtype=np.int64)
    for uid in train_ids:
        for sid in features[uid]:
            counts[sid] += 1
    return counts


def free_symptoms(train_ids, features, n_symptoms, min_count):
    """多热通道允许使用的症状（0/1 数组）：训练中出现次数达到 min_count 的症状（至少要求出现过）。

    min_count = 1（本方案采用）：只排除训练中从未出现的症状。这些症状的输入列从未被训练过，留在输入里只是噪声，
    它们仅通过名称语义通道进入网络。连续块验证表明：把出现次数少的症状也拿掉，对低学习率的 B、B2 配方没有益处，
    并且对最罕见症状的记录有害，所以本方案不这样做。
    """
    counts = symptom_counts(train_ids, features, n_symptoms)
    return (counts >= max(min_count, 1)).astype(np.float32)


def make_inputs(user_ids, features, idf, n_symptoms, free=None):
    """多热通道：出现症状的权重为该症状的 idf；free 给出时只保留 free 为 1 的症状。"""
    inputs = np.zeros((len(user_ids), n_symptoms), dtype=np.float32)
    for row, uid in enumerate(user_ids):
        for sid in features[uid]:
            if free is None or free[sid]:
                inputs[row, sid] = idf[sid]
    return inputs


def semantic_inputs(user_ids, features, symptom_names):
    """名称语义通道：记录中全部症状的 BGE 名称向量之和，形状 (n, 512)。

    包含训练中从未出现的症状：它们没有可训练的多热输入列，但名称向量仍能把它放到语义相近的症状旁边。
    """
    inputs = np.zeros((len(user_ids), symptom_names.shape[1]), dtype=np.float32)
    for row, uid in enumerate(user_ids):
        for sid in features[uid]:
            inputs[row] += symptom_names[sid]
    return inputs


def build_inputs(user_ids, features, idf, n_symptoms, free, symptom_names, scale):
    """网络输入 = [多热通道 ; scale × 名称语义通道]；symptom_names 为 None 时只有多热通道。"""
    multi = make_inputs(user_ids, features, idf, n_symptoms, free)
    if symptom_names is None:
        return multi
    return np.hstack([multi, scale * semantic_inputs(user_ids, features, symptom_names)]).astype(np.float32)


def multi_hot(user_ids, features, n_symptoms):
    """0/1 症状多热矩阵（不做 idf 加权），供域分类器、统计与检索模型使用。"""
    inputs = np.zeros((len(user_ids), n_symptoms), dtype=np.float32)
    for row, uid in enumerate(user_ids):
        inputs[row, list(features[uid])] = 1.0
    return inputs


def make_targets(user_ids, labels, n_items):
    """构造 0/1 药材标签矩阵。"""
    targets = np.zeros((len(user_ids), n_items), dtype=np.float32)
    for row, uid in enumerate(user_ids):
        targets[row, sorted(labels[uid])] = 1.0
    return targets


def write_submission(path, predictions):
    """写出平台提交 CSV：表头 + 每条测试记录一行，数组字段以 JSON 文本给出。"""
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "item_ids"])
        for uid, items in predictions.items():
            if len(items) != 5 or len(set(items)) != 5:
                raise ValueError("每条记录必须推荐 5 个不同中药")
            writer.writerow([uid, json.dumps(items, separators=(",", ":"))])


def f1_at_5(ranked, truth, weights=None):
    """逐记录宏平均 F1@5；给出 weights 时返回重要性加权的平均值。

    ranked 与 truth 为相同顺序的列表；每条记录 F1@5 = 2h/(5+|G|)，h 为命中数。
    """
    scores = per_record_f1(ranked, truth)
    if weights is None:
        return float(scores.mean())
    weights = np.asarray(weights, dtype=np.float64)
    return float((weights * scores).sum() / weights.sum())


def per_record_f1(ranked, truth):
    """逐记录 F1@5。"""
    return np.array([2 * len(set(r) & set(t)) / (5 + len(t)) for r, t in zip(ranked, truth)], dtype=np.float64)


def f1_from_scores(scores, truth, weights=None):
    """由 (n, 805) 的分数矩阵直接计算 F1@5：取每行最高的 5 个药，同分按 ID 升序。"""
    return f1_at_5(top5(scores), truth, weights)


def top5(scores):
    """每行取分数最高的 5 个药材 ID，同分按 ID 升序。"""
    return np.argsort(-np.asarray(scores), axis=1, kind="stable")[:, :5].tolist()


def row_zscore(scores):
    """按记录对分数做标准化，用于不同来源分数的融合。"""
    scores = np.asarray(scores, dtype=np.float64)
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)
