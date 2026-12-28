"""从知识表工作流的运行日志里取出三个视角的正向原始输出，写成 code/knowledge_raw/lens_forward_XX.json（原始表的来源）。

knowledge_workflow.js 里，三个视角（方剂、中药主治、门诊处方）的生成结果只作为 StructuredOutput 返回给脚本、在内存里合并，
只有核对环节把结果写进 forward_XX.json。原始表（三位专家各自给出的强度之和 / 3）要用到这三个视角的原始输出，
所以运行结束后用本脚本从日志里把它们取出来：日志的每一行是一个 JSON 对象，"started" 行给出每个调用的标签，
"result" 行给出该调用的返回值（{"rows": [{"symptom", "herbs": [{"herb", "strength"}]}]}）。
写出的文件格式：{"batch": 批号, "kind": "lens_forward", "rows": {视角名: rows}}，供 make_knowledge_table.py 读取。

用法：python code/extract_lens_forward.py <工作流运行目录>/journal.jsonl [--raw-dir code/knowledge_raw]
"""
import argparse
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LENSES = ("方剂", "中药主治", "门诊处方")


def main():
    parser = argparse.ArgumentParser(description="从工作流日志里取出三个视角的正向原始输出")
    parser.add_argument("journal", type=Path, help="knowledge_workflow.js 运行目录下的 journal.jsonl")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "code" / "knowledge_raw")
    args = parser.parse_args()
    labels, results = {}, {}
    for line in io.open(args.journal, encoding="utf-8", errors="replace"):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if entry.get("type") == "started":
            labels[entry.get("key")] = entry.get("label", "")
        elif entry.get("type") == "result":
            label = labels.get(entry.get("key"), "")
            if label.startswith("正向生成"):                     # 形如“正向生成 03·方剂”
                result = entry.get("result")
                if isinstance(result, str):
                    result = json.loads(result)
                results[label] = result["rows"]
    batches = {}
    for label, rows in results.items():
        batch, lens = label.split(" ")[1].split("·")
        batches.setdefault(int(batch), {})[lens] = rows
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for batch in sorted(batches):
        missing = [lens for lens in LENSES if lens not in batches[batch]]
        if missing:
            raise ValueError("第 %d 批缺少视角：%s" % (batch, "、".join(missing)))
        path = args.raw_dir / ("lens_forward_%02d.json" % batch)
        path.write_text(json.dumps({"batch": batch, "kind": "lens_forward", "rows": {lens: batches[batch][lens] for lens in LENSES}},
                                   ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        written += 1
    print("已写出 %d 个文件 lens_forward_XX.json（共 %d 个视角的生成结果）" % (written, len(results)))


if __name__ == "__main__":
    main()
