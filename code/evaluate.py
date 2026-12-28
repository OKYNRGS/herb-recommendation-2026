"""连续块验证：比较不融合知识的集成（基线）、统一权重的融合规则与按记录类别的融合规则，并检验“把训练中未出现的药抬进前 5 名”。

对每个边界 T：只用 uid < T 的记录训练，验证其后与测试集等宽的一段 [T, T+6753)。每个成员用相同的随机种子训练，
因此各配置之间的差值是逐记录配对差，± 后为 bootstrap 标准误。
  * 记录的类别按该划分的训练段计算：症状集在训练段出现的次数、“训练段从未出现的症状”；富集症状按真实测试集的症状定义
    （与生成提交文件时相同）。逐组处方表覆盖了 T = 20259 的验证段里全部未见症状组合（及 T = 21610 的）。
  * 统一权重规则：核对表，全部富集记录一律 λ = 0.05、其余 0.012（不看症状集出现的次数），单独实现（uniform_rule_scores）。
  * 按类别规则：见 knowledge.py 文件头。另给出逐组处方权重与富集记录权重的网格。
  * 富集症状、重要性权重都只用症状、不用标签。
  * 未见药检验：验证段里“训练段未出现、只在验证段出现”的药，就是测试集中那 130 味药的情形。试两种做法：
    (1) 把这些药的分数整体抬高 offset；(2) 知识分最高的未见药若知识分不低于 3，就直接顶替第 5 名。
    统计未见药的命中数与被挤掉的原前 5 名的命中数。
训练结果缓存在 result/eval_cache/（文件名带配置指纹，中断后重跑会跳过已完成的部分）。
用法：python code/evaluate.py [--boundaries 20259,21610] [--seeds 3]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from data_utils import (build_inputs, load_dataset, load_name_vectors, make_targets, per_record_f1, symptom_counts, symptom_idf, top5)
from knowledge import RARE_MAX, enriched_symptoms, knowledge_term, load_knowledge_tables, record_scores, rule_labels, set_counts
from neural import train_ensemble
from shift import importance_weights
from train import (BATCH_SIZE, ENSEMBLE, HIDDEN, LAM_N, LAM_REC_E, LAM_REC_N, LAM_SE, LAM_UE, LOSS, MEMBERS, RECIPES, SEED_OFFSET, TABLE,
                   VIEWS, WEIGHT_DECAY, combine, view_inputs, view_masks)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "作业要求" / "Herb_Recommendation_2026"
WIDTH = 6753
UNIFORM_E, UNIFORM_N = 0.05, 0.012                                     # 统一权重规则的权重
GRID_REC_N, GRID_REC_E = [0.0, 0.03, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2], [0.0, 0.02, 0.05]
GRID_UE, GRID_SE = [0.08, 0.12, 0.16], [0.05, 0.08, 0.12, 0.16]
UNSEEN_OFFSETS, UNSEEN_MIN_SCORE = [1.0, 2.0, 3.0], 3.0
CONFIG_HASH = hashlib.md5(json.dumps([VIEWS, RECIPES, LOSS, HIDDEN, WIDTH], sort_keys=True, default=str).encode()).hexdigest()[:8]


def member_logits(name, ctx, seeds, cache_dir, device):
    """训练（或读取缓存）一个成员在若干种子下的验证 logit，返回 (种子数, n_valid, 805)。"""
    recipe_name, view = MEMBERS[name]
    recipe = RECIPES[recipe_name]
    tag = f"T{ctx['T']}_{name}_s{len(seeds)}_from{seeds[0]}_{CONFIG_HASH}"
    path = cache_dir / f"{tag}.npz"
    if path.exists():
        with np.load(path) as artifact:
            return artifact["logits"]
    _, _, _, members = train_ensemble(
        ctx["fit_ids"], {"v": ctx["valid_ids"]}, ctx["x_fit"][view], ctx["y_fit"], {"v": ctx["x_val"][view]},
        seeds=seeds, epochs=recipe["epochs"], hidden=HIDDEN, dropout=recipe["dropout"], lr=recipe["lr"], batch_size=BATCH_SIZE,
        weight_decay=WEIGHT_DECAY, average=tuple(recipe["average"]), device=device, return_members=True, loss=LOSS[view])
    tmp = Path(str(path) + ".tmp.npz")
    np.savez(tmp, logits=members["v"])
    os.replace(tmp, path)
    return members["v"]


def mean_rows(rows, weights=None):
    """（可加权的）平均 F1@5。"""
    return float(rows.mean() if weights is None else (weights * rows).sum() / weights.sum())


def bootstrap_se(diff, weights=None, n=1000):
    """平均差的 bootstrap 标准误。"""
    rng = np.random.default_rng(2026)
    boots = []
    for _ in range(n):
        idx = rng.integers(0, len(diff), len(diff))
        boots.append(mean_rows(diff[idx], None if weights is None else weights[idx]))
    return float(np.std(boots))


def summarise(rows, diff=None, mask=None, weights=None):
    """一组记录上的 F1；给出 diff 时附上相对基线的平均差及其 bootstrap 标准误。"""
    if mask is not None:
        rows = rows[mask]
        diff = None if diff is None else diff[mask]
        weights = None if weights is None else weights[mask]
    out = {"f1": mean_rows(rows, weights), "n": int(len(rows))}
    if diff is not None:
        out.update(gain=mean_rows(diff, weights), se=bootstrap_se(diff, weights))
    return out


def uniform_rule_scores(base, knowledge_n, is_e):
    """统一权重规则：核对表，全部富集记录一律 0.05、其余 0.012，不看症状集出现的次数。knowledge_n 已按训练段出现过的药掩码。"""
    return base + np.where(is_e[:, None], UNIFORM_E, UNIFORM_N) * knowledge_n


def unseen_herbs_check(base, knowledge, truth, unseen):
    """只靠知识分把训练段未出现的药抬进前 5 名是否划算。truth 为每条记录的真值药集合，unseen 为未见药的下标。"""
    unseen_set = set(unseen.tolist())
    top = [set(row) for row in top5(base)]
    n = len(top)
    result = {"n_unseen_herbs": int(len(unseen)), "occurrences": int(sum(len(t & unseen_set) for t in truth)),
              "records_with_unseen": int(sum(bool(t & unseen_set) for t in truth)), "median_gap_to_fifth": None, "rules": {}}
    if len(unseen) == 0:                                                            # 这个划分的验证段里没有训练段未出现的药
        return result
    ranked = np.argsort(-base, axis=1, kind="stable")
    best = unseen[knowledge[:, unseen].argmax(axis=1)]                              # 知识分最高的未见药
    best_score = knowledge[np.arange(n), best]
    result["median_gap_to_fifth"] = float(np.median(base[np.arange(n), ranked[:, 4]] - base[:, unseen].max(axis=1)))   # 第 5 名比它高多少
    rules = {}
    for offset in UNSEEN_OFFSETS:                                                   # 做法一：未见药的分数整体抬高 offset
        new = [set(row) for row in top5(base + offset * np.isin(np.arange(base.shape[1]), unseen))]
        changed = [i for i in range(n) if new[i] != top[i]]
        rules["offset_%.1f" % offset] = {
            "records_changed": len(changed),
            "unseen_hits": sum(len((new[i] - top[i]) & unseen_set & truth[i]) for i in changed),   # 新进入前 5 名且命中的未见药
            "displaced_hits": sum(len((top[i] - new[i]) & truth[i]) for i in changed)}
    fifth = [row[4] for row in top5(base)]                                          # 做法二：知识分不低于 3 的最佳未见药顶替第 5 名（它本就在前 5 名的记录不动）
    fire = [i for i in range(n) if best_score[i] >= UNSEEN_MIN_SCORE and best[i] not in top[i]]
    rules["force_top"] = {"records_changed": len(fire),
                          "unseen_hits": int(sum(best[i] in truth[i] for i in fire)),
                          "displaced_hits": int(sum(fifth[i] in truth[i] for i in fire))}
    result["rules"] = rules
    return result


def main():
    parser = argparse.ArgumentParser(description="连续块验证")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--features-dir", type=Path, default=BASE / "features")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--boundaries", default="20259,21610", help="连续块的边界（逗号分隔）")
    parser.add_argument("--seeds", type=int, default=3, help="每个成员参与比较的随机种子数")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result")
    args = parser.parse_args()
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    herbs, symptoms, features, labels, test = load_dataset(args.data_dir)
    n_symptoms, n_items = len(symptoms), len(herbs)
    symptom_names, _ = load_name_vectors(args.features_dir, symptoms, herbs)
    train_ids, test_ids = sorted(labels), sorted(test)
    y_all = make_targets(train_ids, labels, n_items)
    weights_all = importance_weights(train_ids, test_ids, features, n_symptoms)
    score_n, score_e, prescriptions = load_knowledge_tables(args.table, symptoms, herbs)
    enriched = enriched_symptoms(train_ids, test_ids, features, n_symptoms)
    cache_dir = args.output_dir / "eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    seeds = tuple(range(SEED_OFFSET, SEED_OFFSET + args.seeds))
    result = {"protocol": "连续块划分；各配置使用相同的随机种子，与不融合知识的集成逐记录配对", "seeds": args.seeds, "views": VIEWS,
              "ensemble": [[list(names), weight] for names, weight in ENSEMBLE],
              "rules": {"统一权重": {"lam_e": UNIFORM_E, "lam_n": UNIFORM_N, "table": "核对表（全部富集记录一律 0.05，不看症状集出现的次数）"},
                        "按类别": {"lam_n": LAM_N, "lam_ue": LAM_UE, "lam_se": LAM_SE, "lam_rec_n": LAM_REC_N, "lam_rec_e": LAM_REC_E,
                                 "rare_max": RARE_MAX}},
              "grid": {"lam_rec_n": GRID_REC_N, "lam_rec_e": GRID_REC_E, "lam_ue": GRID_UE, "lam_se": GRID_SE},
              "enriched_symptoms": [symptoms[s] for s in np.nonzero(enriched)[0]], "splits": {}}
    for boundary in [int(value) for value in args.boundaries.split(",")]:
        fit_ids = [u for u in train_ids if u < boundary]
        valid_ids = [u for u in train_ids if boundary <= u < boundary + WIDTH]
        truth = [set(labels[u]) for u in valid_ids]
        idf = symptom_idf(fit_ids, features, n_symptoms).astype(np.float32)
        weights = weights_all[boundary:boundary + len(valid_ids)]
        free = view_masks(fit_ids, features, n_symptoms)
        ctx = {"T": boundary, "fit_ids": fit_ids, "valid_ids": valid_ids, "y_fit": y_all[:boundary], "x_fit": {}, "x_val": {}}
        for view in VIEWS:
            ctx["x_fit"][view] = view_inputs(view, fit_ids, features, idf, n_symptoms, free[view], symptom_names)
            ctx["x_val"][view] = view_inputs(view, valid_ids, features, idf, n_symptoms, free[view], symptom_names)
        print(f"[边界 {boundary}] 训练 {len(fit_ids)} 条，验证 {len(valid_ids)} 条；每个成员 {args.seeds} 个种子", flush=True)
        per_seed = {}
        for name in MEMBERS:
            per_seed[name] = member_logits(name, ctx, seeds, cache_dir, device)
            print(f"  {name} 完成", flush=True)
        base = combine({name: value.mean(axis=0) for name, value in per_seed.items()}, ENSEMBLE)   # 先对种子平均
        base_rows = per_record_f1(top5(base), truth)
        counts = set_counts(fit_ids, features)                                                    # 症状集在训练段出现的次数
        split_enriched = enriched | (symptom_counts(fit_ids, features, n_symptoms) == 0)          # 另并入该划分的训练段从未出现的症状
        seen = y_all[:boundary].sum(axis=0) > 0                                                   # 只调整训练段出现过的药
        rules_of_record = rule_labels(valid_ids, features, counts, split_enriched, prescriptions)
        names = sorted(set(rules_of_record.tolist()))
        cats = {name: rules_of_record == name for name in names}
        is_e = np.array([name.startswith("E") for name in rules_of_record])          # 含富集症状的记录

        def scores(lam_n, lam_ue, lam_se, lam_rec_n, lam_rec_e):
            term = knowledge_term(valid_ids, features, counts, split_enriched, score_n, score_e, prescriptions,
                                  lam_n, lam_ue, lam_se, lam_rec_n, lam_rec_e)
            term[:, ~seen] = 0.0
            return base + term

        knowledge_n = record_scores(score_n, valid_ids, features)
        knowledge_n[:, ~seen] = 0.0
        configs = {"统一权重": uniform_rule_scores(base, knowledge_n, is_e),              # 不复用 knowledge_term：统一权重规则不看症状集出现的次数
                   "按类别": scores(LAM_N, LAM_UE, LAM_SE, LAM_REC_N, LAM_REC_E)}
        for rn in GRID_REC_N:
            for re_ in GRID_REC_E:
                configs["网格 逐组处方 %.2f / %.2f" % (rn, re_)] = scores(LAM_N, LAM_UE, LAM_SE, rn, re_)
        for ue in GRID_UE:
            for se in GRID_SE:
                configs["网格 富集 %.2f / %.2f" % (ue, se)] = scores(LAM_N, ue, se, LAM_REC_N, LAM_REC_E)
        split = {"n_fit": len(fit_ids), "n_valid": len(valid_ids), "n_per_rule": {c: int(m.sum()) for c, m in cats.items()},
                 "base": dict({"unweighted": summarise(base_rows), "weighted": summarise(base_rows, weights=weights)},
                              **{c: summarise(base_rows, mask=m) for c, m in cats.items()}),
                 "rules": {}, "grid": {}}
        rows_category = None
        for name, sc in configs.items():
            rows = per_record_f1(top5(sc), truth)
            if name == "按类别":
                rows_category = rows
            entry = {"unweighted": summarise(rows, rows - base_rows), "weighted": summarise(rows, rows - base_rows, weights=weights)}
            for c in names:
                entry[c] = summarise(rows, rows - base_rows, mask=cats[c])
            (split["rules"] if name in ("统一权重", "按类别") else split["grid"])[name] = entry
        for name in ("统一权重", "按类别"):                                                        # 各规则与另一条规则逐记录配对
            rows = per_record_f1(top5(configs[name]), truth)
            entry = split["rules"][name]
            entry["vs 统一权重"] = summarise(rows, rows - per_record_f1(top5(configs["统一权重"]), truth))
            entry["vs 统一权重"]["weighted"] = mean_rows(rows - per_record_f1(top5(configs["统一权重"]), truth), weights)
            for c in names:
                entry["vs 统一权重"][c] = float((rows - per_record_f1(top5(configs["统一权重"]), truth))[cats[c]].sum())
        unseen = np.array([h for h in range(n_items) if y_all[:boundary, h].sum() == 0 and y_all[boundary:boundary + len(valid_ids), h].sum() > 0])
        knowledge_any = np.stack([np.maximum(score_n, score_e)[features[u]].sum(axis=0) for u in valid_ids])   # 未见药检验用的知识分
        split["unseen_herbs"] = unseen_herbs_check(base, knowledge_any, truth, unseen)
        result["splits"][str(boundary)] = split
        uniform_rule, category_rule = split["rules"]["统一权重"], split["rules"]["按类别"]
        print("  基线 F1 %.5f（加权 %.5f）| 统一权重规则：不加权 %+.5f，加权 %+.5f | 按类别规则：不加权 %+.5f ±%.5f，加权 %+.5f，相对统一权重规则 %+.5f ±%.5f（加权 %+.5f）" % (
            split["base"]["unweighted"]["f1"], split["base"]["weighted"]["f1"], uniform_rule["unweighted"]["gain"], uniform_rule["weighted"]["gain"],
            category_rule["unweighted"]["gain"], category_rule["unweighted"]["se"], category_rule["weighted"]["gain"],
            category_rule["vs 统一权重"]["gain"], category_rule["vs 统一权重"]["se"], category_rule["vs 统一权重"]["weighted"]), flush=True)
        print("  按规则（记录数 / 统一权重规则差 / 按类别规则差，单位 1e-4）：" + "；".join(
            "%s %d / %+.1f / %+.1f" % (c, split["n_per_rule"][c], uniform_rule[c]["gain"] * 1e4, category_rule[c]["gain"] * 1e4) for c in names), flush=True)
        u = split["unseen_herbs"]
        print("  未见药：%d 味、%d 次、%d 条记录；第 5 名比最好的未见药高 %s（中位数）；%s" % (
            u["n_unseen_herbs"], u["occurrences"], u["records_with_unseen"],
            "—" if u["median_gap_to_fifth"] is None else "%.2f" % u["median_gap_to_fifth"], json.dumps(u["rules"], ensure_ascii=False)), flush=True)
    out = args.output_dir / "evaluation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out}", flush=True)


if __name__ == "__main__":
    main()
