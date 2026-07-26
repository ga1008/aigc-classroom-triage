"""E2 文内平稳性特征提取(A2 模块,零 API 依赖)。

设计见 DESIGN 1.2:分句 → 滑动窗口(W 句,步长 S)→ 每窗口提中文文体特征
→ 汇总为"平稳度"样本级特征(窗口间方差、相邻窗口余弦相似度)。

用法(在 lab/src/ 下):
    python stationarity.py                # 全语料 → lab/runs/E2_<日期>/features.csv
    python stationarity.py --window 8 --step 4

短文本(句数 < W)只有 1 个窗口,窗口间特征记 NaN——这正是 H2 预期的
"短文本失效",评估时按长度分桶另行处理,不在此处硬造数值。
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import jieba
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = PROJECT_ROOT / "materials" / "corpus_index.csv"
DEFAULT_OUT = PROJECT_ROOT / "lab" / "runs" / "E2_2026-07-23" / "features.csv"

WINDOW_SENTS = 10
STEP_SENTS = 5

# 20 个高频虚词(DESIGN 1.2)
FUNCTION_WORDS = ["的", "了", "在", "是", "和", "就", "都", "而", "及", "与",
                  "着", "或", "一个", "没有", "我们", "你们", "他们", "这", "那", "也"]

# 用 unicode 转义写全角标点,避免编辑器/工具链把全角折成半角
# 句界:。 ! ? ; \n(！ ？ ； 为全角)
SENT_SPLIT_RE = re.compile("[。！？；!?;\n]+")
# 子句标点:, 、 , ; :(， 全角逗号 ： 全角冒号)
CLAUSE_PUNCT = "，、,;:："
IDIOM_RE = re.compile(r"[一-鿿]{4}")  # 粗略四字格候选(连续4汉字词)


def split_sentences(text: str) -> list[str]:
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text)]
    return [s for s in sents if len(s) >= 2]


def mtld(tokens: list[str], threshold: float = 0.72) -> float:
    """McCarthy & Jarvis 2010 双向 MTLD。tokens 过短时返回 NaN。"""
    if len(tokens) < 10:
        return float("nan")

    def one_pass(seq: list[str]) -> float:
        factors, types, count = 0.0, set(), 0
        for tok in seq:
            count += 1
            types.add(tok)
            if len(types) / count <= threshold:
                factors += 1
                types, count = set(), 0
        if count > 0:
            ttr = len(types) / count
            factors += (1 - ttr) / (1 - threshold)
        return len(seq) / factors if factors > 0 else float("nan")

    return (one_pass(tokens) + one_pass(tokens[::-1])) / 2


def window_features(sents: list[str]) -> np.ndarray:
    """单窗口特征向量。"""
    lens = np.array([len(s) for s in sents], dtype=float)
    joined = "".join(sents)
    tokens = [t for t in jieba.lcut(joined) if t.strip()]
    n_chars = max(len(joined), 1)

    func_freqs = [joined.count(w) / n_chars * 100 for w in FUNCTION_WORDS]
    clause_density = sum(joined.count(c) for c in CLAUSE_PUNCT) / max(len(sents), 1)
    four_char = sum(1 for t in tokens if len(t) == 4) / max(len(tokens), 1) * 100
    lex = mtld(tokens)

    return np.array([lens.mean(), lens.std(), clause_density, four_char,
                     0.0 if math.isnan(lex) else lex, *func_freqs])


def extract(text: str, window: int = WINDOW_SENTS, step: int = STEP_SENTS) -> dict[str, float]:
    """样本级平稳性特征。窗口不足 2 个时,跨窗口特征为 NaN。"""
    sents = split_sentences(text)
    windows: list[np.ndarray] = []
    if len(sents) >= window:
        for start in range(0, len(sents) - window + 1, step):
            windows.append(window_features(sents[start:start + window]))
    elif sents:
        windows.append(window_features(sents))

    feats: dict[str, float] = {
        "n_sents": len(sents),
        "n_windows": len(windows),
        "sent_len_mean": float(np.mean([len(s) for s in sents])) if sents else float("nan"),
        "sent_len_var": float(np.var([len(s) for s in sents])) if sents else float("nan"),
    }
    if len(windows) >= 2:
        mat = np.vstack(windows)
        # 各维跨窗口标准差(用各维自身均值归一,避免量纲主导)
        denom = np.abs(mat.mean(axis=0)) + 1e-9
        feats["win_feat_cv_mean"] = float((mat.std(axis=0) / denom).mean())
        cos = [float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
               for a, b in zip(mat[:-1], mat[1:])]
        feats["adj_cos_mean"] = float(np.mean(cos))
        feats["adj_cos_min"] = float(np.min(cos))
    else:
        feats["win_feat_cv_mean"] = float("nan")
        feats["adj_cos_mean"] = float("nan")
        feats["adj_cos_min"] = float("nan")

    # 全文级(不依赖窗口数,短文本也有):
    if sents:
        whole = window_features(sents)
        feats["clause_density"] = float(whole[2])
        feats["four_char_pct"] = float(whole[3])
        feats["mtld"] = float(whole[4])
    else:
        feats["clause_density"] = float("nan")
        feats["four_char_pct"] = float("nan")
        feats["mtld"] = float("nan")
    return feats


FEATURE_COLS = ["n_sents", "n_windows", "sent_len_mean", "sent_len_var",
                "win_feat_cv_mean", "adj_cos_mean", "adj_cos_min",
                "clause_density", "four_char_pct", "mtld"]


def main() -> None:
    parser = argparse.ArgumentParser(description="E2 平稳性特征提取")
    parser.add_argument("--window", type=int, default=WINDOW_SENTS)
    parser.add_argument("--step", type=int, default=STEP_SENTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_out = []
    with INDEX_PATH.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            text = (PROJECT_ROOT / row["path"]).read_text(encoding="utf-8")
            feats = extract(text, args.window, args.step)
            rows_out.append({"sample_id": row["sample_id"], "label": row["label"],
                             "question_id": row["question_id"],
                             "length_chars": row["length_chars"],
                             **{k: feats.get(k, float("nan")) for k in FEATURE_COLS}})

    with args.out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "label", "question_id",
                                               "length_chars", *FEATURE_COLS])
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"特征已写入 {args.out}({len(rows_out)} 样本,window={args.window} step={args.step})")


if __name__ == "__main__":
    main()
