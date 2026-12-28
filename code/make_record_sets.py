"""生成逐组处方工作流（record_workflow.js 及其复现脚本）的输入：哪些症状组合需要逐组推理，以及每批 20 组的切分文件。

一份知识只对“在参照记录里从未出现过的症状组合”才有用（模型对见过的组合有真实数据）。因此需要逐组推理的症状组合是：
  record_sets.json   (1) 测试集记录里、在全部训练记录中从未出现过的症状组合（937 组）；
                     (2) 验证用的：连续块划分 T = 20259 的验证段 [20259, 27012) 里、在训练段 [0, 20259) 中从未出现过的症状组合（850 组）。
                     其中 (1) 参与生成提交文件；(2) 只供 evaluate.py 验证。
  record_sets2.json  另外两个更早的划分 T = 14000、18000 的验证段里、在该训练段中从未出现、且不在上表中的症状组合（752 组），
                     只供 choose_weights.py 在四个划分上选定权重（record_workflow_replication.js 生成）。
每组一个编号 id；文件 rbatches/batch_XXX.json、rbatches2/batch_XXX.json 是 {"batch": 批号, "sets": [{"id", "symptoms"}]}，每批 20 组。

用法：python code/make_record_sets.py [--boundary 20259] [--extra-boundaries 14000,18000] [--raw-dir code/knowledge_raw]
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCH = 20


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_batches(out_dir, prefix, items, symptoms, where):
    """items 为按 (症状 ID 升序元组) 排好的症状组合列表；返回 (编号 → 组 的清单, 批数)。"""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    catalog = [{"id": i, "symptoms": [symptoms[s] for s in key], "where": where[key]} for i, key in enumerate(items)]
    n_batches = 0
    for start in range(0, len(items), BATCH):
        batch = {"batch": n_batches, "sets": [{"id": i, "symptoms": [symptoms[s] for s in key]}
                                               for i, key in enumerate(items) if start <= i < start + BATCH]}
        (Path(out_dir) / ("%s_%03d.json" % (prefix, n_batches))).write_text(json.dumps(batch, ensure_ascii=False), encoding="utf-8")
        n_batches += 1
    return catalog, n_batches


def main():
    parser = argparse.ArgumentParser(description="生成逐组处方工作流的输入")
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "作业要求" / "Herb_Recommendation_2026" / "data")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "code" / "knowledge_raw")
    parser.add_argument("--boundary", type=int, default=20259, help="验证用的连续块划分的边界")
    parser.add_argument("--extra-boundaries", default="14000,18000", help="选定权重用的另外两个边界")
    args = parser.parse_args()
    width = 6753
    symptoms = [row["symptom_name"] for row in sorted(read_csv(args.data_dir / "symptoms.csv"), key=lambda row: int(row["symptom_id"]))]
    test_rows = read_csv(args.data_dir / "test.csv")
    features = {int(row["user_id"]): json.loads(row["symptom_ids"]) for row in read_csv(args.data_dir / "user_features.csv")}
    train_rows = read_csv(args.data_dir / "train_interactions.csv")
    train_ids = sorted({int(row["user_id"]) for row in train_rows})
    key = lambda uid: tuple(sorted(features[uid]))
    full = {}                                                   # 症状集 → 在全部训练记录中的出现次数
    for uid in train_ids:
        full[key(uid)] = full.get(key(uid), 0) + 1
    T = args.boundary
    before = {}                                                 # 症状集 → 在训练段 [0, T) 中的出现次数
    for uid in train_ids:
        if uid < T:
            before[key(uid)] = before.get(key(uid), 0) + 1
    first = {}                                                  # 症状集 → 首次出现的训练记录
    for uid in train_ids:
        first.setdefault(key(uid), uid)
    test_unseen = {key(int(row["user_id"])) for row in test_rows if full.get(key(int(row["user_id"])), 0) == 0}
    val_unseen = {key(uid) for uid in train_ids if T <= uid < T + width and before.get(key(uid), 0) == 0}
    items = sorted(test_unseen | val_unseen, key=lambda k: (0 if k in test_unseen else 1, k))
    where = {k: [name for name, member in (("test", k in test_unseen), ("val", k in val_unseen)) if member] for k in items}
    catalog, n_batches = write_batches(args.raw_dir / "rbatches", "batch", items, symptoms, where)
    (args.raw_dir / "record_sets.json").write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    print("record_sets.json：%d 组（测试集 %d 组，验证用 %d 组），%d 批" % (len(catalog), len(test_unseen), len(val_unseen), n_batches))
    extras = sorted({int(value) for value in args.extra_boundaries.split(",") if value.strip()})
    if extras:
        have = set(items)
        group = {}
        for k, f in first.items():
            later = [t for t in extras if f >= t]
            if later and k not in have:
                group[k] = max(later)
        items2 = sorted(group, key=lambda k: (group[k], k))
        catalog2, n_batches2 = write_batches(args.raw_dir / "rbatches2", "batch", items2, symptoms, {k: ["val%d" % group[k]] for k in items2})
        (args.raw_dir / "record_sets2.json").write_text(json.dumps(catalog2, ensure_ascii=False), encoding="utf-8")
        print("record_sets2.json：%d 组（%s），%d 批" % (len(catalog2), "、".join("val%d %d 组" % (t, sum(1 for k in items2 if group[k] == t)) for t in extras), n_batches2))


if __name__ == "__main__":
    main()
