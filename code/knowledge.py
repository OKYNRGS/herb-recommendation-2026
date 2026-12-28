"""大模型知识表（症状 → 常用中药）的读取、打分与融合。

知识表（make_knowledge_table.py）由大模型凭中医药知识写出，有三部分：
  核对表   三个视角各写一遍、合并后再由一个核对环节删补，每对带强度（1–3）与票数（0–3）；
          核对分 = 强度 × (0.5 + 票数 / 6)，取值 0.5–3。
  原始表   三个视角各自写出的药与强度，每对带强度之和（三位专家给的强度相加，1–9）；
          原始分 = 强度之和 / 3，取值 0.33–3。
  逐组处方 对训练中从未出现过的症状组合，大模型逐组推理出的一张处方（先辨证型、再想方剂、再汇总），
          每味药带把握 1–3；处方分 = 把握。
按症状的两张表，一条记录的知识分 = 记录中全部症状的知识分之和。

融合：最终分数 = 集成分数 + 知识项，只调整训练标签中出现过的药材。知识项按记录所属的类别取：
  记录类别                          症状集在训练中的出现次数     知识项
  普通记录（不含富集症状）          0 次，且有逐组处方           LAM_N × 核对分 + LAM_REC_N × 处方分
                                    其余                         LAM_N × 核对分
  富集记录（含富集症状）            0 次                        LAM_UE × 原始分（有逐组处方时再加 LAM_REC_E × 处方分）
                                    1–30 次                     LAM_SE × 原始分
                                    31 次以上                   0（各权重的数值与依据见 train.py 和 README）
富集症状：测试集中至少 40 条记录含它且测试出现率不低于训练出现率的 2 倍，以及训练中从未出现的症状。
各权重的数值与依据见 train.py 与 README。
"""
import json
from pathlib import Path

import numpy as np

ENR_MIN_TEST, ENR_RATIO = 40, 2.0          # 测试集富集症状：测试中至少 40 条记录含它，且测试出现率 ≥ 训练出现率的 2 倍
RARE_MAX = 30                               # 症状集在训练中的出现次数不超过它，算“少见的症状集”


def _index(names):
    return {name: i for i, name in enumerate(names)}


def _checked(value, lo, hi, what):
    value = int(value)
    if not lo <= value <= hi:
        raise ValueError("知识表里的%s超出范围: %d" % (what, value))
    return value


def _table_matrix(table, symptoms, herbs, value):
    """{症状: [候选, ...]} → (症状数, 药材数) 的分数矩阵。value(候选) 给出该对的分数。"""
    symptom_index, herb_index = _index(symptoms), _index(herbs)
    score = np.zeros((len(symptoms), len(herbs)), dtype=np.float64)
    for symptom, picks in table.items():
        if symptom not in symptom_index:
            raise ValueError("知识表里有词表之外的症状: %s" % symptom)
        for pick in picks:
            herb = pick[0]
            if herb not in herb_index:
                raise ValueError("知识表里有词表之外的药: %s" % herb)
            if score[symptom_index[symptom], herb_index[herb]] != 0:
                raise ValueError("知识表里同一对重复出现: %s → %s" % (symptom, herb))
            score[symptom_index[symptom], herb_index[herb]] = value(pick, symptom, herb)
    return score


def _verified(pick, symptom, herb):                        # 核对表：[药, 票数, 强度]
    votes = _checked(pick[1], 0, 3, "票数")
    return _checked(pick[2], 1, 3, "强度") * (0.5 + votes / 6)


def _raw(pick, symptom, herb):                             # 原始表：[药, 强度之和, 专家数]
    total, experts = _checked(pick[1], 1, 9, "强度之和"), _checked(pick[2], 1, 3, "专家数")
    if total > 3 * experts:
        raise ValueError("知识表里 %s → %s 的强度之和大于专家数 × 3" % (symptom, herb))
    return total / 3


def load_knowledge_tables(path, symptoms, herbs):
    """读取知识表，返回 (核对分矩阵, 原始分矩阵, 逐组处方)。
    逐组处方是 {症状 ID 升序元组: 把握之和的向量}，向量长度为药材数。"""
    tables = json.loads(Path(path).read_text(encoding="utf-8"))
    symptom_index, herb_index = _index(symptoms), _index(herbs)
    prescriptions = {}
    for key, picks in tables["record_prescriptions"].items():
        ids = tuple(sorted(symptom_index[name] for name in key.split("+")))
        if len(set(ids)) != len(ids):
            raise ValueError("逐组处方里有重复的症状: %s" % key)
        vector = np.zeros(len(herbs), dtype=np.float64)
        for pick in picks:
            herb = pick[0]
            if herb not in herb_index:
                raise ValueError("逐组处方里有词表之外的药: %s" % herb)
            vector[herb_index[herb]] = _checked(pick[1], 1, 3, "把握")
        if tuple(ids) in prescriptions:
            raise ValueError("逐组处方里有重复的症状组合: %s" % key)
        prescriptions[ids] = vector
    return (_table_matrix(tables["forward"], symptoms, herbs, _verified),
            _table_matrix(tables["lens_forward"], symptoms, herbs, _raw), prescriptions)


def record_scores(score, user_ids, features):
    """每条记录的知识分：记录中全部症状的知识分之和，形状 (记录数, 药材数)。"""
    out = np.zeros((len(user_ids), score.shape[1]), dtype=np.float64)
    for row, uid in enumerate(user_ids):
        for sid in features[uid]:
            out[row] += score[sid]
    return out


def enriched_symptoms(train_ids, test_ids, features, n_symptoms):
    """测试集里被富集的症状（只用症状、不用标签）：测试中至少 ENR_MIN_TEST 条记录含它，且
    测试出现率 / 训练出现率不低于 ENR_RATIO；训练中从未出现的症状也算在内。返回长度为症状数的 0/1 数组。"""
    count = np.zeros((2, n_symptoms), dtype=np.float64)
    for row, ids in enumerate((train_ids, test_ids)):
        for uid in ids:
            for sid in features[uid]:
                count[row, sid] += 1
    rate = (count[1] / len(test_ids)) / np.maximum(count[0] / len(train_ids), 1e-12)
    return ((count[1] >= ENR_MIN_TEST) & (rate >= ENR_RATIO)) | (count[0] == 0)


def set_counts(train_ids, features):
    """训练记录中每个症状集（症状 ID 升序的元组）出现的次数。"""
    counts = {}
    for uid in train_ids:
        key = tuple(sorted(features[uid]))
        counts[key] = counts.get(key, 0) + 1
    return counts


def knowledge_term(user_ids, features, counts, enriched, score_n, score_e, prescriptions,
                   lam_n, lam_ue, lam_se, lam_rec_n, lam_rec_e):
    """每条记录的知识项（已是“权重 × 知识分”），形状 (记录数, 药材数)。规则见文件头。"""
    out = np.zeros((len(user_ids), score_n.shape[1]), dtype=np.float64)
    for row, uid in enumerate(user_ids):
        sids = features[uid]
        key = tuple(sorted(sids))
        unseen = counts.get(key, 0) == 0
        if not any(enriched[s] for s in sids):                                   # 普通记录
            out[row] = lam_n * score_n[sids].sum(axis=0)
            if unseen and key in prescriptions:
                out[row] += lam_rec_n * prescriptions[key]
        else:                                                                      # 富集记录
            lam = lam_ue if unseen else (lam_se if counts[key] <= RARE_MAX else 0.0)
            out[row] = lam * score_e[sids].sum(axis=0)
            if unseen and key in prescriptions:
                out[row] += lam_rec_e * prescriptions[key]
    return out


def rule_labels(user_ids, features, counts, enriched, prescriptions):
    """每条记录命中的规则名，共六种：
    N|unseen|prescription、N|other、E|unseen|prescription、E|unseen|none、E|1-30、E|31+。"""
    labels = []
    for uid in user_ids:
        sids = features[uid]
        key = tuple(sorted(sids))
        kind = "E" if any(enriched[s] for s in sids) else "N"
        if counts.get(key, 0) != 0:
            labels.append("%s|1-%d" % (kind, RARE_MAX) if counts[key] <= RARE_MAX else "%s|%d+" % (kind, RARE_MAX + 1))
        elif kind == "N":
            labels.append("N|unseen|prescription" if key in prescriptions else "N|other")
        else:
            labels.append("E|unseen|prescription" if key in prescriptions else "E|unseen|none")
    return np.array(labels)
