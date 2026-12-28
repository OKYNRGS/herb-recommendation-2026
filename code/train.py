"""多层感知机集成 + 大模型知识表融合（按记录类别定权重），在全部训练记录上训练并生成提交文件 result/submission.csv。

一、基础集成
  三种训练配方（B、B2、D）× 两种输入，每种配方、每种输入各训练若干个随机种子，共 50 个模型。两种输入是：
    plain     症状的 idf 加权多热向量（成员名以 _plain 结尾）
    semantic  多热向量（只保留训练中出现过的症状）+ 3 × 症状 BGE 名称向量之和（成员名以 _semantic 结尾）
  同一配方的两种输入成员一起对 logit 取平均，按行标准化后加权相加：
    (B_plain ∪ B_semantic) ×1.0 + (B2_plain ∪ B2_semantic) ×0.75 + (D_plain ∪ D_semantic) ×0.3
  多热成员的损失写法是逐元素求出再取平均，语义成员是整体平均：两种写法的损失值逐位相同，只是反向传播的舍入可能不同；
  各成员沿用训练时所用的写法，这样在同一软硬件环境下重复训练得到的权重逐位相同。不融合知识表时，输出就是基础集成的结果。

二、大模型知识表（make_knowledge_table.py）
  由大模型凭中医药知识写出，共三部分：
    核对表：为 390 个症状各写出常用中药（三个独立视角生成、合并后核对），核对分 = 强度 × (0.5 + 票数 / 6)；
    原始表：同上的三个视角各自给出的强度之和 / 3（没有经过核对）；
    逐组处方：对训练中从未出现过的症状组合，逐组推理出的一张处方（先辨证型、再想方剂、再汇总），处方分 = 把握（1–3）。
  按症状的两张表，一条记录的知识分 = 记录中全部症状的知识分之和。

三、融合规则（knowledge.py）
  最终分数 = 集成分数 + 知识项，只调整训练标签中出现过的药材。知识项按记录类别定：
    普通记录（不含富集症状）                      核对表 × LAM_N（0.012）
      其中症状集在训练中从未出现（有逐组处方）     再加 LAM_REC_N（0.06）× 处方分
    富集记录，症状集在训练中从未出现               原始表 × LAM_UE（0.12），有逐组处方时再加 LAM_REC_E（0.02）× 处方分
    富集记录，症状集在训练中出现 1–30 次           原始表 × LAM_SE（0.12）
    富集记录，症状集在训练中出现 31 次以上         不融合（知识项 = 0）
  每个权重都在四个连续块划分上分别选定，要求相对统一权重的规则（富集记录一律 0.05、其余 0.012）在每一个划分上都是正的（见 README）：
  训练集不同时期的记录差别很大，只在最后一个划分上最优的权重（例如逐组处方的 0.2）在别的划分上是负的。
  富集症状：测试集中至少 40 条记录含它且测试出现率不低于训练出现率的 2 倍（共 12 个），以及训练中从未出现的症状（16 个）。
  含富集症状的记录测试集占 14.0%、训练集 3.5%。
  按记录类别拆开后，知识在“训练中没出现过的症状组合”上最有用（模型只能外推），在出现次数很多的症状集上帮不上忙甚至有害
  （验证结果见 README）。

四、为什么不推荐训练中未出现的 130 味药（见 README）
  在每个验证划分里，训练段未出现、只在验证段出现的药正是这种情况。模型给它们的分数比第 5 名低约 6.8 个标准分；
  靠知识分抬进前 5 名时命中 0 次，却挤掉了原本命中的第 5 名。所以融合只调整训练中出现过的药材。

用法：python code/train.py              全部 50 个模型在本目录内从零训练（单卡约 25–30 分钟），生成 result/submission.csv 与 result/model.pt
      python code/train.py --reuse --plain-model <文件> --semantic-model <文件>
                                      先尝试从这两个文件里复用与当前配置一致的成员（一份只存三个多热输入成员，一份只存三个语义输入成员），
                                      文件不存在、读不出或与当前配置不一致的成员在本目录内训练。两种方式得到的提交文件相同。
  前一种文件不记录批大小与权重衰减，后一种也不记录学习率、轮数等，复用时只能核对成员、配方参数、种子数、
  隐层、Dropout、输入维度、多热掩码与 idf；需要严格复现时用默认的从零训练。
  每个种子训练完就写入 result/parts/（带配置指纹，原子写入），中断后重新运行会跳过配置一致的已完成种子。
  只使用数据包 Herb_Recommendation_2026 内的数据、名称向量，以及大模型自己写出的知识表。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from data_utils import (build_inputs, free_symptoms, load_dataset, load_name_vectors, make_targets, row_zscore, symptom_idf,
                        top5, write_submission)
from knowledge import ENR_MIN_TEST, ENR_RATIO, RARE_MAX, enriched_symptoms, knowledge_term, load_knowledge_tables, rule_labels, set_counts
from neural import predict_ensemble, train_ensemble

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "作业要求" / "Herb_Recommendation_2026"
TABLE = ROOT / "code" / "knowledge_table.json"
RAW = ROOT / "code" / "knowledge_raw"

HIDDEN, BATCH_SIZE, WEIGHT_DECAY = 1024, 256, 0.01
SEED_OFFSET = 2026
LAM_N, LAM_UE, LAM_SE = 0.012, 0.12, 0.12            # 知识权重：普通记录 / 富集记录且症状集未出现 / 富集记录且症状集出现 1–30 次
LAM_REC_N, LAM_REC_E = 0.06, 0.02                     # 逐组处方的权重：症状集未出现的记录上再加的处方分（普通记录 / 富集记录）
RECIPES = {  # 三个训练配方
    "B": dict(dropout=0.6, lr=3e-4, epochs=100, average=list(range(40, 101, 10)), seeds=10),
    "B2": dict(dropout=0.6, lr=1e-4, epochs=200, average=list(range(60, 201, 20)), seeds=5),
    "D": dict(dropout=0.4, lr=1e-3, epochs=100, average=list(range(60, 101, 10)), seeds=10),
}
VIEWS = {   # 输入：(多热通道保留的症状最少出现次数, 名称语义通道的缩放)
    "plain": dict(min_count=None, scale=0.0),            # 全部症状的 idf 多热
    "semantic": dict(min_count=1, scale=3.0),            # 多热（训练中出现过的症状）+ 3 × 名称语义
}
LOSS = {"plain": "none_mean", "semantic": "mean"}        # 二元交叉熵的归约写法：多热成员用 none_mean，语义成员用 mean（见 neural.py）
NAME_WIDTH = 512                                      # 名称向量的维度（features/symptom_bge.npz）
MEMBERS = {  # 成员名: (配方, 输入)
    "B_plain": ("B", "plain"), "B_semantic": ("B", "semantic"),
    "B2_plain": ("B2", "plain"), "B2_semantic": ("B2", "semantic"),
    "D_plain": ("D", "plain"), "D_semantic": ("D", "semantic"),
}
PLAIN_FAMILY_NAMES = {"B_plain": "B_lowlr3e-4", "B2_plain": "B2_lowlr1e-4", "D_plain": "D_sharp"}   # 只存三个多热输入成员的 model.pt 里用的配方名
SEMANTIC_MEMBER_NAMES = ("B_semantic", "B2_semantic", "D_semantic")                                     # 只存三个语义输入成员的 model.pt 里用的成员名
ENSEMBLE = [  # (合并后一起平均的成员, 权重)
    (("B_plain", "B_semantic"), 1.0), (("B2_plain", "B2_semantic"), 0.75), (("D_plain", "D_semantic"), 0.3),
]


def input_width(view, n_symptoms):
    """某种输入的网络输入维度。"""
    return n_symptoms + (NAME_WIDTH if VIEWS[view]["scale"] > 0 else 0)


def view_masks(fit_ids, features, n_symptoms):
    """各输入的多热通道掩码（plain 为 None，即不屏蔽任何症状）。"""
    return {view: (None if spec["min_count"] is None else free_symptoms(fit_ids, features, n_symptoms, spec["min_count"]))
            for view, spec in VIEWS.items()}


def view_inputs(view, user_ids, features, idf, n_symptoms, free, symptom_names):
    """按输入类型构造网络输入。free 为该输入的多热通道掩码（plain 为 None）。"""
    scale = VIEWS[view]["scale"]
    return build_inputs(user_ids, features, idf, n_symptoms, free, symptom_names if scale > 0 else None, scale)


def combine(logits, groups):
    """各成员组先对 logit 取平均（logits 已是各种子的平均），按行标准化后按权重求和。"""
    fused = None
    for names, weight in groups:
        z = row_zscore(np.mean([logits[name] for name in names], axis=0))
        fused = weight * z if fused is None else fused + weight * z
    return fused


def knowledge_fusion(ensemble, score_n, score_e, prescriptions, seen, user_ids, features, counts, enriched,
                     lam_n=LAM_N, lam_ue=LAM_UE, lam_se=LAM_SE, lam_rec_n=LAM_REC_N, lam_rec_e=LAM_REC_E):
    """融合：最终分数 = 集成分数 + 知识项（规则见 knowledge.py），只调整训练标签中出现过的药材（seen）。
    返回 (最终分数, 每条记录命中的规则名)。"""
    term = knowledge_term(user_ids, features, counts, enriched, score_n, score_e, prescriptions, lam_n, lam_ue, lam_se, lam_rec_n, lam_rec_e)
    term[:, ~seen] = 0.0
    return ensemble + term, rule_labels(user_ids, features, counts, enriched, prescriptions)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def raw_digest(directory=RAW):
    """知识表原始输出（knowledge_raw/ 下全部文件，含子目录）的整体 SHA-256：按相对路径排序，把“相对路径 + 各自的 SHA-256”拼接后再求一次。"""
    base = Path(directory)
    parts = ["%s:%s" % (path.relative_to(base).as_posix(), file_digest(path)) for path in sorted(base.rglob("*")) if path.is_file()]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def save_torch(obj, path):
    """先写临时文件再改名，避免中断时留下残缺文件。"""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_checkpoint(path):
    """读取 torch.save 的文件；不存在或读不出时返回 None 并说明原因。"""
    if not Path(path).exists():
        print(f"{path} 不存在", flush=True)
        return None
    try:
        return torch.load(path, weights_only=False)
    except Exception as error:
        print(f"{path} 无法读取（{type(error).__name__}），不复用", flush=True)
        return None


def seeds_of(part):
    return [seed for seed, _ in part["states"]]


def train_seed(fit_ids, x_fit, y_fit, recipe, seed, loss, device):
    """训练一个配方的一个随机种子，返回 (逐轮损失, state_dict)。各种子的训练互不影响（开始前都会重置随机数）。"""
    _, histories, states = train_ensemble(
        fit_ids, {}, x_fit, y_fit, {}, seeds=(seed,), epochs=recipe["epochs"], hidden=HIDDEN,
        dropout=recipe["dropout"], lr=recipe["lr"], batch_size=BATCH_SIZE, weight_decay=WEIGHT_DECAY,
        average=tuple(recipe["average"]), device=device, loss=loss)
    return histories[0], states[0][1]


def train_member(name, fit_ids, x_fit, y_fit, parts_dir, device):
    """逐个种子训练一个成员并缓存：每完成一个种子就写一个文件，重跑时跳过配置一致的已完成种子。"""
    recipe_name, view = MEMBERS[name]
    recipe = RECIPES[recipe_name]
    fingerprint = dict(member=name, recipe=recipe_name, view=view, scale=VIEWS[view]["scale"], loss=LOSS[view],
                       input_dim=int(x_fit.shape[1]), n_fit=len(fit_ids), hidden=HIDDEN, batch_size=BATCH_SIZE,
                       weight_decay=WEIGHT_DECAY, **{key: recipe[key] for key in ("dropout", "lr", "epochs", "average")})
    done = []
    for seed in range(SEED_OFFSET, SEED_OFFSET + recipe["seeds"]):
        path = parts_dir / f"{name}_{seed}.pt"
        item = None
        if path.exists():
            cached = load_checkpoint(path)
            if cached is not None and (not isinstance(cached, dict) or cached.get("fingerprint") != fingerprint):
                print(f"    {name} seed {seed} 的缓存与当前配置不一致，重新训练", flush=True)
                cached = None
            item = cached
        if item is None:
            history, state = train_seed(fit_ids, x_fit, y_fit, recipe, seed, LOSS[view], device)
            item = {"seed": seed, "history": history, "state": state, "fingerprint": fingerprint}
            save_torch(item, path)
            print(f"    {name} seed {seed} done", flush=True)
        else:
            print(f"    {name} seed {seed} 已完成，跳过", flush=True)
        done.append(item)
    done.sort(key=lambda item: item["seed"])
    return [(item["seed"], item["state"]) for item in done], [item["history"] for item in done]


def load_plain_members(path, idf, n_symptoms):
    """读取一份只存三个多热输入成员的 model.pt（按配方族存放），取出它们的权重；文件缺失、读不出或与当前配方、种子、idf 不一致时返回 None。
    这种文件不记录批大小与权重衰减，这两项无法核对。"""
    checkpoint = load_checkpoint(path)
    if not isinstance(checkpoint, dict):
        return None
    out = {}
    config = checkpoint.get("config") or []
    for name, family_name in PLAIN_FAMILY_NAMES.items():
        recipe_name = MEMBERS[name][0]
        part = (checkpoint.get("families") or {}).get(family_name)
        family = next((family for family in config if isinstance(family, dict) and family.get("name") == family_name), None)
        idf_ok = checkpoint.get("idf") is not None and np.array_equal(np.asarray(checkpoint["idf"], dtype=np.float32), idf)
        if (part is None or family is None or not isinstance(part.get("states"), list) or not part["states"]
                or not all(family.get(key) == RECIPES[recipe_name][key] for key in ("dropout", "lr", "epochs", "average", "seeds"))
                or checkpoint.get("hidden") != HIDDEN
                or seeds_of(part) != list(range(SEED_OFFSET, SEED_OFFSET + RECIPES[recipe_name]["seeds"]))
                or part["states"][0][1]["net.0.weight"].shape[1] != input_width("plain", n_symptoms)
                or not idf_ok):
            print(f"{path} 的成员 {family_name} 与当前配置不一致，不复用", flush=True)
            return None
        out[name] = part["states"]
    print(f"三个多热输入成员复用自 {path}", flush=True)
    return out


def load_semantic_members(path, idf, free, n_symptoms):
    """读取一份只存三个语义输入成员的 model.pt，取出它们的权重；文件缺失、读不出或与当前配置不一致时返回 None。
    这种文件不记录学习率、轮数、尾部平均的轮次、批大小与权重衰减，这些无法核对。"""
    checkpoint = load_checkpoint(path)
    if not isinstance(checkpoint, dict):
        return None
    out = {}
    for name in SEMANTIC_MEMBER_NAMES:
        recipe_name = MEMBERS[name][0]
        part = (checkpoint.get("members") or {}).get(name)
        views = checkpoint.get("views") or {}
        masks = views.get("semantic") if isinstance(views, dict) else None
        idf_ok = checkpoint.get("idf") is not None and np.array_equal(np.asarray(checkpoint["idf"], dtype=np.float32), idf)
        if (not isinstance(part, dict) or part.get("view") != "semantic" or part.get("hidden") != HIDDEN
                or not isinstance(part.get("states"), list) or not part["states"]
                or part.get("dropout") != RECIPES[recipe_name]["dropout"]
                or seeds_of(part) != list(range(SEED_OFFSET, SEED_OFFSET + RECIPES[recipe_name]["seeds"]))
                or part["states"][0][1]["net.0.weight"].shape[1] != input_width("semantic", n_symptoms)
                or not idf_ok
                or (checkpoint.get("view_scales") or {}).get("semantic") != VIEWS["semantic"]["scale"]
                or masks is None or not np.array_equal(np.asarray(masks), free["semantic"])):
            print(f"{path} 的成员 {name} 与当前配置不一致，不复用", flush=True)
            return None
        out[name] = part["states"]
    print(f"三个语义输入成员复用自 {path}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description="多层感知机集成 + 大模型知识表融合（按记录类别定规则，含逐组处方）")
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--features-dir", type=Path, default=BASE / "features")
    parser.add_argument("--table", type=Path, default=TABLE, help="知识表 knowledge_table.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "result")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--reuse", action="store_true", help="从 --plain-model、--semantic-model 指定的文件里复用与当前配置一致的成员，其余成员在本目录内训练")
    parser.add_argument("--plain-model", type=Path, default=None,
                        help="--reuse 时读取的文件：一份只存三个多热输入成员的 model.pt")
    parser.add_argument("--semantic-model", type=Path, default=None,
                        help="--reuse 时读取的文件：一份只存三个语义输入成员的 model.pt")
    args = parser.parse_args()
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    herbs, symptoms, features, labels, test = load_dataset(args.data_dir)
    n_symptoms, n_items = len(symptoms), len(herbs)
    train_ids, test_ids = sorted(labels), sorted(test)
    idf = symptom_idf(train_ids, features, n_symptoms).astype(np.float32)
    symptom_names, _ = load_name_vectors(args.features_dir, symptoms, herbs)
    assert symptom_names.shape[1] == NAME_WIDTH, "名称向量的维度与 NAME_WIDTH 不一致"
    free = view_masks(train_ids, features, n_symptoms)
    y_fit = make_targets(train_ids, labels, n_items)
    score_n, score_e, prescriptions = load_knowledge_tables(args.table, symptoms, herbs)   # 知识表：只读取，不依赖训练
    seen = y_fit.sum(axis=0) > 0                                                        # 训练标签中出现过的药材
    counts = set_counts(train_ids, features)                                            # 每个症状集在训练中出现的次数
    enriched = enriched_symptoms(train_ids, test_ids, features, n_symptoms)
    digest = file_digest(args.table)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = args.output_dir / "parts"
    parts_dir.mkdir(exist_ok=True)
    plain = (load_plain_members(args.plain_model, idf, n_symptoms) or {}) if args.reuse and args.plain_model else {}
    semantic = (load_semantic_members(args.semantic_model, idf, free, n_symptoms) or {}) if args.reuse and args.semantic_model else {}
    if args.reuse and not (args.plain_model or args.semantic_model):
        print("--reuse 需要用 --plain-model 或 --semantic-model 指定文件；没有指定，全部成员在本目录内训练", flush=True)
    saved, histories, logits = {}, {}, {}
    for name, (recipe_name, view) in MEMBERS.items():
        x_test = {"test": torch.from_numpy(view_inputs(view, test_ids, features, idf, n_symptoms, free[view], symptom_names))}
        reuse = plain if name in plain else semantic if name in semantic else None
        if reuse:
            states = reuse[name]
            histories[name] = None
        else:
            x_fit = view_inputs(view, train_ids, features, idf, n_symptoms, free[view], symptom_names)
            recipe = RECIPES[recipe_name]
            print(f"[{name}] 配方 {recipe_name} 输入 {view} 输入维度 {x_fit.shape[1]} seeds={recipe['seeds']} "
                  f"dropout={recipe['dropout']} lr={recipe['lr']} epochs={recipe['epochs']}", flush=True)
            states, histories[name] = train_member(name, train_ids, x_fit, y_fit, parts_dir, device)
        saved[name] = {"states": states, "dropout": RECIPES[recipe_name]["dropout"], "hidden": HIDDEN, "view": view}
        logits[name] = predict_ensemble(states, x_test, hidden=HIDDEN, dropout=RECIPES[recipe_name]["dropout"])["test"]
        print(f"  {name}: {len(states)} 个种子，来源 {'复用已有权重' if reuse else '本次训练'}", flush=True)
    ensemble = [[list(names), weight] for names, weight in ENSEMBLE]
    final, labels = knowledge_fusion(combine(logits, ENSEMBLE), score_n, score_e, prescriptions, seen, test_ids, features, counts, enriched)
    knowledge = {"lam_n": LAM_N, "lam_ue": LAM_UE, "lam_se": LAM_SE, "lam_rec_n": LAM_REC_N, "lam_rec_e": LAM_REC_E, "rare_max": RARE_MAX,
                 "enr_min_test": ENR_MIN_TEST, "enr_ratio": ENR_RATIO,
                 "table_sha256": digest, "table_pairs": {"forward": int((score_n > 0).sum()), "lens_forward": int((score_e > 0).sum()),
                                                         "record_prescriptions": len(prescriptions)},
                 "raw_sha256": raw_digest(), "enriched_symptoms": [symptoms[s] for s in np.nonzero(enriched)[0]],
                 "test_records_per_rule": {name: int((labels == name).sum()) for name in sorted(set(labels.tolist()))}}
    save_torch({"members": saved, "idf": idf, "views": {v: free[v] for v in free},
                "view_scales": {v: spec["scale"] for v, spec in VIEWS.items()}, "ensemble": ensemble, "knowledge": knowledge,
                "config": {"recipes": RECIPES, "views": VIEWS, "loss": LOSS, "hidden": HIDDEN, "batch_size": BATCH_SIZE,
                           "weight_decay": WEIGHT_DECAY, "seed_offset": SEED_OFFSET}},
               args.output_dir / "model.pt")                    # 先保存模型，写提交文件失败时权重不丢
    write_submission(args.output_dir / "submission.csv", dict(zip(test_ids, top5(final))))
    for path in parts_dir.glob("*.pt"):
        path.unlink()
    metadata = {
        "method": "多层感知机集成（三种配方各有多热输入与名称语义输入两类成员，同配方合并，权重 1.0 / 0.75 / 0.3）加大模型知识表融合："
                  "最终分数 = 集成分数 + 知识项，只调整训练标签中出现过的药材；知识项按记录类别定（普通记录 0.012 × 核对分，"
                  "症状集未出现时再加 %g × 逐组处方分；富集记录用原始分，症状集未出现 %g 再加 %g × 逐组处方分、"
                  "出现 1–%d 次 %g、%d 次以上不融合）" % (LAM_REC_N, LAM_UE, LAM_REC_E, RARE_MAX, LAM_SE, RARE_MAX + 1),
        "members": {name: dict(recipe=MEMBERS[name][0], view=MEMBERS[name][1], seeds=len(part["states"]), loss=LOSS[part["view"]],
                               source=("复用已有的多热输入成员权重" if name in plain else "复用已有的语义输入成员权重" if name in semantic else "本次训练"))
                    for name, part in saved.items()},
        "views": VIEWS, "loss": LOSS, "ensemble": ensemble, "knowledge": knowledge,
        "hidden": HIDDEN, "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY, "seed_offset": SEED_OFFSET,
        "n_train": len(train_ids), "n_test": len(test_ids), "device": device,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "history.json").write_text(json.dumps(histories), encoding="utf-8")
    print(f"提交文件已生成: {args.output_dir / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    main()
