"""在四个连续块划分上为每一类记录选定融合权重，并复核采用的权重。

训练集不同时期的记录差别很大，而测试集是全时期的文档级抽样：只在最后一个划分上最优的权重，在别的划分上可能是负的。
所以三个非零的权重都要求：相对统一权重规则，在四个划分 T = 14000、18000、20259、21610 上都是正的。
结果里列出每一类的各个设置在四个划分上的增益，另记其中全部为正时平均值最大的一个（best_all_positive）；采用的设置记在 chosen 里。
  * T = 20259、21610：与 evaluate.py 相同的六成员集成（成员训练结果与 evaluate.py 共用缓存）。
  * T = 14000、18000：只用 B 族两个成员（多热输入与名称语义输入的 B 配方）作代理，每个 3 个种子。
各类别的权重互不影响，所以分别比较：比较某一类的设置时，只给这一类记录加知识项，增益是相对统一权重规则的逐记录配对差之和。
逐组处方：测试集与 T = 20259 验证段的组合在 knowledge_table.json 里；另外两个划分用的组合（record_sets2.json / record_rx2/）
只在本脚本里读取，不进入提交文件用的知识表。

输出 result/weight_selection.json，并打印每个类别各设置在四个划分上的增益（F1 分）。
用法：python code/choose_weights.py
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from data_utils import load_dataset, load_name_vectors, make_targets, per_record_f1, symptom_counts, symptom_idf, top5
from evaluate import UNIFORM_E, UNIFORM_N, member_logits, uniform_rule_scores
from knowledge import RARE_MAX, enriched_symptoms, knowledge_term, load_knowledge_tables, rule_labels, set_counts
from train import (ENSEMBLE, LAM_N, LAM_REC_E, LAM_REC_N, LAM_SE, LAM_UE, MEMBERS, SEED_OFFSET, TABLE, VIEWS, combine, view_inputs,
                   view_masks)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "作业要求" / "Herb_Recommendation_2026"
WIDTH, EXTRA, MAIN = 6753, (14000, 18000), (20259, 21610)
B_FAMILY = (("B_plain", "B_semantic"), 1.0)                  # 早期边界上的代理集成
CHOSEN = {"N|unseen|prescription": LAM_REC_N, "E|unseen|prescription": (LAM_UE, LAM_REC_E), "E|1-30": LAM_SE, "E|31+": 0.0}
GRID = {
    "N|unseen|prescription": [("逐组处方 × %.2f" % v, v) for v in (0.03, 0.05, 0.06, 0.07, 0.08, 0.1, 0.15, 0.2)],
    "E|unseen|prescription": [("原始分 × %.2f + 逐组处方 × %.2f" % v, v) for v in [(ue, re) for ue in (0.08, 0.12, 0.16) for re in (0.0, 0.02, 0.05)]],
    "E|1-30": [("原始分 × %.2f" % v, v) for v in (0.0, 0.05, 0.08, 0.12, 0.16)],
    "E|31+": [("核对分 × %.2f" % v, v) for v in (0.0, V9_E)],
}


def extra_prescriptions(raw_dir, symptoms, herbs):
    """另外两个划分用的逐组处方（record_sets2.json 与 record_rx2/），返回 {症状 ID 升序元组: 把握之和的向量}。"""
    symptom_index, herb_index = {name: i for i, name in enumerate(symptoms)}, {name: i for i, name in enumerate(herbs)}
    raw_dir = Path(raw_dir)
    sets = {row["id"]: row["symptoms"] for row in json.loads((raw_dir / "record_sets2.json").read_text(encoding="utf-8"))}
    table = {}
    for path in sorted(raw_dir.glob("record_rx2/batch_[0-9][0-9][0-9].json")):
        for row in json.loads(path.read_text(encoding="utf-8-sig"))["rows"]:
            vector = np.zeros(len(herbs), dtype=np.float64)
            for herb, value in row["herbs"]:
                vector[herb_index[str(herb).strip()]] += int(value)
            table[tuple(sorted(symptom_index[name] for name in sets[row["id"]]))] = vector
    return table


def main():
    parser = argparse.ArgumentParser(description="四个连续块划分上的权重选定")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--features-dir", type=Path, default=BASE / "features")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result")
    args = parser.parse_args()
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    herbs, symptoms, features, labels, test = load_dataset(args.data_dir)
    n_symptoms, n_items = len(symptoms), len(herbs)
    symptom_names, _ = load_name_vectors(args.features_dir, symptoms, herbs)
    train_ids, test_ids = sorted(labels), sorted(test)
    y_all = make_targets(train_ids, labels, n_items)
    score_n, score_e, prescriptions = load_knowledge_tables(args.table, symptoms, herbs)
    prescriptions.update(extra_prescriptions(ROOT / "code" / "knowledge_raw", symptoms, herbs))   # 训练段未出现的药由下面的掩码统一置 0
    enriched = enriched_symptoms(train_ids, test_ids, features, n_symptoms)
    cache_dir = args.output_dir / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(range(SEED_OFFSET, SEED_OFFSET + 3))
    result = {"protocol": "四个连续块划分（14000、18000 只用 B 族两个成员作代理）；各类别的增益是相对统一权重规则的逐记录配对差之和（F1 分）",
              "chosen": {c: (list(v) if isinstance(v, tuple) else v) for c, v in CHOSEN.items()}, "categories": {}}
    points = {c: {name: {} for name, _ in GRID[c]} for c in GRID}        # 类别 → 设置 → {T: 增益}
    counts = {c: {} for c in GRID}
    for boundary in EXTRA + MAIN:
        fit_ids = [u for u in train_ids if u < boundary]
        valid_ids = [u for u in train_ids if boundary <= u < boundary + WIDTH]
        truth = [set(labels[u]) for u in valid_ids]
        idf = symptom_idf(fit_ids, features, n_symptoms).astype(np.float32)
        free = view_masks(fit_ids, features, n_symptoms)
        ctx = {"T": boundary, "fit_ids": fit_ids, "valid_ids": valid_ids, "y_fit": y_all[:boundary], "x_fit": {}, "x_val": {}}
        for view in VIEWS:
            ctx["x_fit"][view] = view_inputs(view, fit_ids, features, idf, n_symptoms, free[view], symptom_names)
            ctx["x_val"][view] = view_inputs(view, valid_ids, features, idf, n_symptoms, free[view], symptom_names)
        members = [name for name in MEMBERS if boundary in MAIN or name in B_FAMILY[0]]
        per_seed = {}
        for name in members:
            per_seed[name] = member_logits(name, ctx, seeds, cache_dir, device)
            print("[边界 %d] %s 完成" % (boundary, name), flush=True)
        base = combine({name: value.mean(axis=0) for name, value in per_seed.items()}, [B_FAMILY] if boundary in EXTRA else ENSEMBLE)
        seen = y_all[:boundary].sum(axis=0) > 0
        set_counts_fit = set_counts(fit_ids, features)
        split_enriched = enriched | (symptom_counts(fit_ids, features, n_symptoms) == 0)
        labels_of_record = rule_labels(valid_ids, features, set_counts_fit, split_enriched, prescriptions)
        is_e = np.array([name.startswith("E") for name in labels_of_record])
        knowledge_n = np.stack([score_n[features[u]].sum(axis=0) for u in valid_ids])
        knowledge_n[:, ~seen] = 0.0
        uniform_rows = per_record_f1(top5(uniform_rule_scores(base, knowledge_n, is_e)), truth)
        for category, grid in GRID.items():
            mask = labels_of_record == category
            counts[category][boundary] = int(mask.sum())
            for name, value in grid:
                if category == "N|unseen|prescription":
                    term = knowledge_term(valid_ids, features, set_counts_fit, split_enriched, score_n, score_e, prescriptions, LAM_N, LAM_UE, LAM_SE, value, LAM_REC_E)
                elif category == "E|unseen|prescription":
                    term = knowledge_term(valid_ids, features, set_counts_fit, split_enriched, score_n, score_e, prescriptions, LAM_N, value[0], LAM_SE, LAM_REC_N, value[1])
                elif category == "E|1-30":
                    term = knowledge_term(valid_ids, features, set_counts_fit, split_enriched, score_n, score_e, prescriptions, LAM_N, LAM_UE, value, LAM_REC_N, LAM_REC_E)
                else:
                    term = np.where(np.array([name == category for name in labels_of_record])[:, None], value, 0.0) * knowledge_n
                term[:, ~seen] = 0.0
                rows = per_record_f1(top5(base + term), truth)
                points[category][name][boundary] = float((rows - uniform_rows)[mask].sum())
    boundaries = list(EXTRA + MAIN)
    for category, grid in GRID.items():
        table = {}
        for name, value in grid:
            per = [points[category][name][b] for b in boundaries]
            table[name] = {"value": (list(value) if isinstance(value, tuple) else value), "points": {str(b): round(p, 4) for b, p in zip(boundaries, per)},
                           "mean": float(np.mean(per)), "min": float(np.min(per))}
        ok = [name for name, t in table.items() if t["min"] > 0]
        chosen_name = next(name for name, value in grid if value == CHOSEN[category])
        result["categories"][category] = {"n": {str(b): counts[category][b] for b in boundaries}, "settings": table,
                                          "best_all_positive": max(ok, key=lambda name: table[name]["mean"]) if ok else None, "chosen": chosen_name}
    out = args.output_dir / "weight_selection.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for category in GRID:
        info = result["categories"][category]
        print("\n[%s] 每个划分的记录数 %s" % (category, [info["n"][str(b)] for b in boundaries]))
        for name, t in sorted(info["settings"].items(), key=lambda kv: -kv[1]["mean"]):
            print("  %-34s %s | 平均 %+.2f 最小 %+.2f%s" % (name, " ".join("%+6.2f" % t["points"][str(b)] for b in boundaries), t["mean"], t["min"],
                                                         "   ← 采用" if name == info["chosen"] else ""))
    print(f"结果已写入 {out}", flush=True)


if __name__ == "__main__":
    main()
