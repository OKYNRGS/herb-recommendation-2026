"""从已保存的 result/model.pt 重新生成提交文件（不重新训练），用于核对结果可复现。

用法：python code/predict.py                              重新生成，默认写到 result/recheck/submission.csv
      python code/predict.py --compare result/submission.csv   生成后再与给定文件逐字节比较，并打印两者的 SHA-256
      python code/predict.py --base-only ...               不融合知识表，只输出集成结果（不经过知识融合）
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from data_utils import build_inputs, load_dataset, load_name_vectors, make_targets, top5, write_submission
from knowledge import ENR_MIN_TEST, ENR_RATIO, RARE_MAX, enriched_symptoms, load_knowledge_tables, set_counts
from neural import predict_ensemble
from train import TABLE, combine, file_digest, knowledge_fusion

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "作业要求" / "Herb_Recommendation_2026"


def main():
    parser = argparse.ArgumentParser(description="用保存的模型权重与知识表重新生成提交文件")
    parser.add_argument("--model", type=Path, default=ROOT / "result" / "model.pt")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--features-dir", type=Path, default=BASE / "features")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result" / "recheck")
    parser.add_argument("--compare", type=Path, default=None, help="生成后与这个文件逐字节比较")
    parser.add_argument("--base-only", action="store_true", help="不融合知识表，只输出集成结果")
    args = parser.parse_args()
    herbs, symptoms, features, labels, test = load_dataset(args.data_dir)
    checkpoint = torch.load(args.model, weights_only=False)
    symptom_names, _ = load_name_vectors(args.features_dir, symptoms, herbs)
    train_ids, test_ids = sorted(labels), sorted(test)
    logits = {}
    for name, part in checkpoint["members"].items():
        free = checkpoint["views"][part["view"]]                 # 多热通道掩码（plain 为 None）
        scale = checkpoint["view_scales"][part["view"]]           # 名称语义通道的缩放（plain 为 0）
        x_test = {"test": torch.from_numpy(build_inputs(test_ids, features, checkpoint["idf"], len(symptoms), free,
                                                         symptom_names if scale > 0 else None, scale))}
        logits[name] = predict_ensemble(part["states"], x_test, hidden=part["hidden"], dropout=part["dropout"])["test"]
    fused = combine(logits, [(tuple(names), weight) for names, weight in checkpoint["ensemble"]])
    if args.base_only:
        final = fused
    else:
        knowledge = checkpoint["knowledge"]
        if knowledge.get("table_sha256") != file_digest(args.table):
            raise ValueError("knowledge_table.json 与生成提交文件时用的不是同一张表")
        score_n, score_e, prescriptions = load_knowledge_tables(args.table, symptoms, herbs)
        seen = make_targets(train_ids, labels, len(herbs)).sum(axis=0) > 0        # 训练标签中出现过的药材
        counts = set_counts(train_ids, features)
        enriched = enriched_symptoms(train_ids, test_ids, features, len(symptoms))
        for key, value in (("rare_max", RARE_MAX), ("enr_min_test", ENR_MIN_TEST), ("enr_ratio", ENR_RATIO)):
            if knowledge.get(key) != value:
                raise ValueError("model.pt 记录的 %s 与当前代码不一致（%s ≠ %s）" % (key, knowledge.get(key), value))
        if knowledge.get("enriched_symptoms") != [symptoms[s] for s in np.nonzero(enriched)[0]]:
            raise ValueError("model.pt 记录的富集症状清单与当前数据算出的不一致")
        final, _ = knowledge_fusion(fused, score_n, score_e, prescriptions, seen, test_ids, features, counts, enriched,
                                    knowledge["lam_n"], knowledge["lam_ue"], knowledge["lam_se"],
                                    knowledge["lam_rec_n"], knowledge["lam_rec_e"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "submission.csv"
    write_submission(out, dict(zip(test_ids, top5(final))))
    print(f"提交文件已生成: {out}")
    if args.compare is not None:                                                  # 只证明 model.pt 与知识表能重新生成这个文件
        same = out.read_bytes() == Path(args.compare).read_bytes()
        print(f"与 {args.compare} 逐字节{'相同' if same else '不同'}；SHA-256 {file_digest(out)} / {file_digest(args.compare)}")
        raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
