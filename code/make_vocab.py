"""从数据包生成知识表工作流（knowledge_workflow.js）用的词表 code/knowledge_raw/vocab.json，并打印工作流的运行参数。

vocab.json 的三个字段：
  symptoms  390 个症状名，按 symptom_id 升序（symptoms.csv）
  herbs     805 味药名，按 item_id 升序（items.csv）
  rareHerbs 训练标签中出现 1–5 次的药（168 味），按 item_id 升序；训练中出现 0 次的 130 味药是 item_id 675–804
指纹：a = (a × 31 + 字符码点) mod 2^32，对拼接后的全部名称逐字符累加，初值 7。工作流让一个代理把词表读回来，
用这三个指纹核对它没有抄错任何一个名称。

用法：python code/make_vocab.py
"""
import argparse
import collections
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RARE_MAX, UNSEEN_FROM = 5, 675


def fingerprint(names):
    a = 7
    for char in "".join(names):
        a = (a * 31 + ord(char)) % 2 ** 32
    return a


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description="生成知识表工作流用的词表")
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "作业要求" / "Herb_Recommendation_2026" / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "code" / "knowledge_raw" / "vocab.json")
    args = parser.parse_args()
    symptoms = [row["symptom_name"] for row in sorted(read_rows(args.data_dir / "symptoms.csv"), key=lambda row: int(row["symptom_id"]))]
    herbs = [row["herb_name"] for row in sorted(read_rows(args.data_dir / "items.csv"), key=lambda row: int(row["item_id"]))]
    counts = collections.Counter(int(row["item_id"]) for row in read_rows(args.data_dir / "train_interactions.csv"))
    rare = [name for item_id, name in enumerate(herbs) if 0 < counts[item_id] <= RARE_MAX]
    unseen = [name for item_id, name in enumerate(herbs) if counts[item_id] == 0]
    assert len(symptoms) == 390 and len(herbs) == 805 and len(rare) == 168 and len(unseen) == 130
    assert all(counts[item_id] > 0 for item_id in range(UNSEEN_FROM)) and all(counts[item_id] == 0 for item_id in range(UNSEEN_FROM, 805))
    vocab = {"symptoms": symptoms, "herbs": herbs, "rareHerbs": rare}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print("词表已写入 %s：症状 %d 个，候选药 %d 味，其中训练中出现 1–5 次的 %d 味、未出现的 %d 味（item_id %d–%d）" % (
        args.output, len(symptoms), len(herbs), len(rare), len(unseen), UNSEEN_FROM, UNSEEN_FROM + len(unseen) - 1))
    print("工作流运行参数：" + json.dumps({"unseenFrom": UNSEEN_FROM, "fingerprints": {key: fingerprint(value) for key, value in vocab.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
