"""把大模型写出的原始结果（code/knowledge_raw/）整理成知识表 code/knowledge_table.json 和可读的 result/knowledge_table.csv。

知识表由大模型凭自身的中医药知识写出，不读取任何数据文件。生成过程见 code/knowledge_workflow.js：
  正向（症状 → 常用中药）：390 个症状分 20 批，每批由三个独立视角（方剂学、中药学主治、门诊处方）各写一遍
                          （lens_forward_XX.json），合并后再由一个核对环节删去不对症的、补上遗漏的（forward_XX.json）；
  反向（中药 → 所治症状）：训练中出现不超过 5 次的 168 味药和训练中未出现的 130 味药，分 15 批，
                          由两个视角各写一遍，合并后核对（reverse_XX.json）。
正向表因此有两种打分：
  核对表 forward         [药, 票数, 强度]：票数 = 几位专家选了它（核对环节补上的为 0），强度 1 可用 / 2 常用 / 3 要药；
                        核对分 = 强度 × (0.5 + 票数 / 6)。
  原始表 lens_forward    [药, 强度之和, 专家数]：三位专家各自给出的强度相加（没有经过核对环节）；原始分 = 强度之和 / 3。
融合打分两张表都用（knowledge.py）；反向表只用于训练中未出现药材的检验，结论是这些药不该被抬进前 5 名。

逐组处方（症状组合 → 一张处方）见 code/record_workflow.js：对训练中从未出现过的症状组合（测试集 937 组，以及验证用的
850 组），由大模型逐组推理——先判断最可能的证型、再想对应的方剂、再汇总成一张处方，从候选药里选 8–14 味并给出把握
（3 很可能在处方里 / 2 可能 / 1 有一定可能；要求选 8–14 味，实际 8–34 味，中位数 14）。逐组的症状见 record_sets.json，
结果见 record_rx/batch_XXX.json（哪些组合需要推理、每批 20 组的切分文件由 make_record_sets.py 生成）。
整理成 record_prescriptions：{"症状A+症状B": [[药, 把握], ...]}。模型对没见过的症状组合只能把各症状的常用药平均一下，
而逐组推理能认出方剂，所以这类记录以逐组处方为主（见 README）。

用法：python code/make_knowledge_table.py
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOTE_CAP = {"forward": 3, "reverse": 2}


def knowledge_score(votes, strength, direction):
    """核对表里一对（症状, 药）的知识分：强度 × (0.5 + 票数 / (2 × 票数上限))，取值范围 0.5–3。"""
    return strength * (0.5 + votes / (2 * VOTE_CAP[direction]))


def read_vocabulary(path):
    """词表：症状 390 个、候选药 805 味（与 data/symptoms.csv、data/items.csv 逐项一致）。"""
    vocab = json.loads(Path(path).read_text(encoding="utf-8"))
    return vocab["symptoms"], vocab["herbs"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def collect_verified(raw_dir, direction, symptoms, herbs):
    """读取一个方向的核对结果，返回 {(行 ID, 候选 ID): (票数, 强度)}。
    正向表每行是一个症状、候选是药；反向表每行是一味药、候选是症状。"""
    row_key, pick_key = ("symptom", "herb") if direction == "forward" else ("herb", "symptom")
    row_names, pick_names = (symptoms, herbs) if direction == "forward" else (herbs, symptoms)
    row_index, pick_index = {name: i for i, name in enumerate(row_names)}, {name: i for i, name in enumerate(pick_names)}
    pairs = {}
    for path in sorted(Path(raw_dir).glob("%s_[0-9][0-9].json" % direction)):        # 只读 forward_00–19 / reverse_00–14
        for row in read_json(path)["rows"]:
            if row.get(row_key) not in row_index:
                raise ValueError("%s: 词表里没有 %s" % (path.name, row.get(row_key)))
            a = row_index[row[row_key]]
            for pick in row.get(pick_key + "s") or []:
                if pick.get(pick_key) not in pick_index:
                    raise ValueError("%s: 词表里没有 %s" % (path.name, pick))
                b = pick_index[pick[pick_key]]
                if (a, b) in pairs:
                    raise ValueError("%s: 重复的一对（%s, %s）" % (path.name, row[row_key], pick[pick_key]))
                votes, strength = int(pick.get("votes", 0)), int(pick.get("strength", 1))
                if votes < 0 or not 1 <= strength <= 3:
                    raise ValueError("%s: 票数或强度超出范围 %s" % (path.name, pick))
                if votes > VOTE_CAP[direction]:                     # 核对环节偶尔把票数写得比专家人数多：截到上限，并报告
                    print("  %s: %s「%s」的票数 %d 超过 %d，按 %d 计" % (path.name, row[row_key], pick[pick_key], votes, VOTE_CAP[direction], VOTE_CAP[direction]))
                    votes = VOTE_CAP[direction]
                pairs[(a, b)] = (votes, strength)
    return pairs


def collect_lens(raw_dir, symptoms, herbs):
    """读取三个视角的正向原始结果，返回 {(症状 ID, 药 ID): [强度之和, 专家数]}。"""
    symptom_index, herb_index = {name: i for i, name in enumerate(symptoms)}, {name: i for i, name in enumerate(herbs)}
    pairs = {}
    for path in sorted(Path(raw_dir).glob("lens_forward_[0-9][0-9].json")):
        for lens, rows in read_json(path)["rows"].items():
            for row in rows:
                if row.get("symptom") not in symptom_index:
                    raise ValueError("%s: 词表里没有 %s" % (path.name, row.get("symptom")))
                a = symptom_index[row["symptom"]]
                for pick in row.get("herbs") or []:
                    if pick.get("herb") not in herb_index:
                        raise ValueError("%s: 词表里没有 %s" % (path.name, pick))
                    strength = int(pick.get("strength", 2))
                    if not 1 <= strength <= 3:
                        raise ValueError("%s: 强度超出范围 %s" % (path.name, pick))
                    item = pairs.setdefault((a, herb_index[pick["herb"]]), [0, 0])
                    item[0] += strength
                    item[1] += 1
    return pairs


def collect_prescriptions(raw_dir, herbs):
    """读取逐组处方，返回 {"症状A+症状B": [[药, 把握之和], ...]}（症状按 ID 升序；药按把握降序、ID 升序）。"""
    herb_index = {name: i for i, name in enumerate(herbs)}
    sets = {row["id"]: row for row in read_json(Path(raw_dir) / "record_sets.json")}
    table = {}
    for path in sorted(Path(raw_dir).glob("record_rx/batch_[0-9][0-9][0-9].json")):
        for row in read_json(path)["rows"]:
            item = sets.get(row.get("id"))
            if item is None or not item.get("symptoms"):
                raise ValueError("%s: 组编号 %s 不在 record_sets.json 里" % (path.name, row.get("id")))
            confidence = {}
            for pick in row.get("herbs") or []:
                herb, value = str(pick[0]).strip(), int(pick[1])
                if herb not in herb_index:
                    raise ValueError("%s: 词表里没有 %s" % (path.name, pick))
                if not 1 <= value <= 3:
                    raise ValueError("%s: 把握超出范围 %s" % (path.name, pick))
                confidence[herb] = confidence.get(herb, 0) + value
            key = "+".join(item["symptoms"])
            if key in table:
                raise ValueError("%s: 症状组合重复 %s" % (path.name, key))
            table[key] = [[herb, value] for herb, value in sorted(confidence.items(), key=lambda kv: (-kv[1], herb_index[kv[0]]))]
    return table


def main():
    parser = argparse.ArgumentParser(description="整理大模型知识表")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "code" / "knowledge_raw")
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "作业要求" / "Herb_Recommendation_2026" / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "code" / "knowledge_table.json")
    parser.add_argument("--csv", type=Path, default=ROOT / "result" / "knowledge_table.csv")
    parser.add_argument("--prescription-csv", type=Path, default=ROOT / "result" / "record_prescriptions.csv",
                        help="逐组处方表的可读版")
    args = parser.parse_args()

    symptoms, herbs = read_vocabulary(args.raw_dir / "vocab.json")
    with (args.data_dir / "symptoms.csv").open(encoding="utf-8-sig", newline="") as stream:      # 词表必须与数据包一致
        data_symptoms = [row["symptom_name"] for row in sorted(csv.DictReader(stream), key=lambda row: int(row["symptom_id"]))]
    with (args.data_dir / "items.csv").open(encoding="utf-8-sig", newline="") as stream:
        data_herbs = [row["herb_name"] for row in sorted(csv.DictReader(stream), key=lambda row: int(row["item_id"]))]
    if data_symptoms != symptoms or data_herbs != herbs:
        raise ValueError("vocab.json 与数据包的 symptoms.csv / items.csv 不一致")
    train_counts = [0] * len(herbs)
    with (args.data_dir / "train_interactions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            train_counts[int(row["item_id"])] += 1

    table, counts = {}, {}
    for key, direction, row_names, pick_names in (("forward", "forward", symptoms, herbs), ("reverse", "reverse", herbs, symptoms)):
        pairs = collect_verified(args.raw_dir, direction, symptoms, herbs)
        counts[key] = len(pairs)
        grouped = {}
        for (a, b), (votes, strength) in pairs.items():
            grouped.setdefault(a, []).append((b, votes, strength))
        table[key] = {}
        for a, picks in grouped.items():
            picks.sort(key=lambda pick: (-knowledge_score(pick[1], pick[2], direction), pick[0]))
            table[key][row_names[a]] = [[pick_names[b], votes, strength] for b, votes, strength in picks]
    lens = collect_lens(args.raw_dir, symptoms, herbs)
    counts["lens_forward"] = len(lens)
    grouped = {}
    for (a, b), (total, experts) in lens.items():
        grouped.setdefault(a, []).append((b, total, experts))
    table["lens_forward"] = {}
    for a, picks in grouped.items():
        picks.sort(key=lambda pick: (-pick[1], pick[0]))
        table["lens_forward"][symptoms[a]] = [[herbs[b], total, experts] for b, total, experts in picks]
    table["record_prescriptions"] = collect_prescriptions(args.raw_dir, herbs)
    expected_sets = {"+".join(item["symptoms"]) for item in read_json(args.raw_dir / "record_sets.json")}
    if set(table["record_prescriptions"]) != expected_sets:                      # 缺了批次文件时不能静默地少处方
        raise ValueError("逐组处方没有覆盖 record_sets.json 里的全部症状组合：缺 %d 组、多 %d 组" % (
            len(expected_sets - set(table["record_prescriptions"])), len(set(table["record_prescriptions"]) - expected_sets)))
    missing = [name for name in symptoms if name not in table["forward"] or name not in table["lens_forward"]]
    if missing:
        raise ValueError("这些症状没有候选药：%s" % "、".join(missing))

    args.output.write_text(json.dumps(table, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    with (args.data_dir / "symptoms.csv").open(encoding="utf-8-sig", newline="") as stream:
        names = {int(r["symptom_id"]): r["symptom_name"] for r in csv.DictReader(stream)}
    test_keys = set()
    with (args.data_dir / "test.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            test_keys.add("+".join(names[int(s)] for s in sorted(json.loads(row["symptom_ids"]))))
    args.prescription_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.prescription_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["用途", "症状组合", "处方（把握 3 很可能 / 2 可能 / 1 有一定可能）", "味数"])
        for key, picks in table["record_prescriptions"].items():
            writer.writerow(["测试集" if key in test_keys else "验证用", key, "、".join("%s(%d)" % (herb, value) for herb, value in picks), len(picks)])
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["表", "症状 / 药", "候选（按知识分从高到低）", "个数"])
        for symptom in symptoms:
            picks = table["forward"][symptom]
            writer.writerow(["核对表：症状 → 药", symptom, "、".join("%s(%d%s)" % (herb, strength, "" if votes == 3 else "，%d票" % votes)
                                                           for herb, votes, strength in picks), len(picks)])
        for symptom in symptoms:
            picks = table["lens_forward"][symptom]
            writer.writerow(["原始表：症状 → 药", symptom, "、".join("%s(%d位专家,强度和%d)" % (herb, experts, total) for herb, total, experts in picks[:20]), len(picks)])
        for herb in sorted(table["reverse"], key=herbs.index):
            picks = table["reverse"][herb]
            note = "训练中未出现" if train_counts[herbs.index(herb)] == 0 else "训练中 %d 次" % train_counts[herbs.index(herb)]
            writer.writerow(["反向表：药 → 症状", "%s（%s）" % (herb, note), "、".join("%s(%d)" % (symptom, strength) for symptom, votes, strength in picks), len(picks)])
    print("核对表：%d 个症状，%d 对；原始表：%d 个症状，%d 对；反向表：%d 味药，%d 对；逐组处方：%d 组 → %s" % (
        len(table["forward"]), counts["forward"], len(table["lens_forward"]), counts["lens_forward"], len(table["reverse"]), counts["reverse"],
        len(table["record_prescriptions"]), args.output))


if __name__ == "__main__":
    main()
