"""E2 正式评估(检验 H2):按长度分桶的平稳性信号区分度。

协议(DESIGN 3.E2):
- 主分析:同题配对子集 Q07–Q12(人类与 AI 同题,控制题目混杂);
  次分析:全语料(含 Q01–Q06 的 AI,无人类对照,仅作参考);
- 长度分桶:<800 / 800–2000 / >2000 字;桶内 5 折分层交叉验证 logistic 回归;
- 特征集:stylometric(句长均值/方差、子句密度、四字格、MTLD)
          window(win_feat_cv_mean、adj_cos_mean/min,只在 n_windows≥2 的样本上评)
          combined(两者并集);
- 指标:AUC、FPR≤5% 下 TPR(项目铁律:宁漏检不冤枉);
- 消融:combined 特征在配对子集上逐一剔除后的 AUC 变化;
- 产出:eval_metrics.csv、ablation.csv、AUC-长度曲线(CSV + PNG,存 deliverables/)。

不含 length_chars/n_sents 作为特征:长度受"AI 答得更长"强混杂,分桶本身就是长度控制。

用法:python eval_e2.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_PATH = PROJECT_ROOT / "lab" / "runs" / "E2_2026-07-23" / "features.csv"
OUT_DIR = PROJECT_ROOT / "lab" / "runs" / "E2_2026-07-23"
DELIVER_DIR = PROJECT_ROOT / "deliverables"

MATCHED_QIDS = [f"Q{i:02d}" for i in range(7, 13)]
BUCKETS = [("<800", 0, 800), ("800-2000", 800, 2000), (">2000", 2000, 10 ** 9)]
FEATURE_SETS = {
    "stylometric": ["sent_len_mean", "sent_len_var", "clause_density", "four_char_pct", "mtld"],
    "window": ["win_feat_cv_mean", "adj_cos_mean", "adj_cos_min"],
}
FEATURE_SETS["combined"] = FEATURE_SETS["stylometric"] + FEATURE_SETS["window"]
MIN_PER_CLASS = 8  # 每类样本低于此数不评(5 折无意义)
SEED = 42


def auc_tpr(df: pd.DataFrame, feats: list[str]) -> tuple[float, float] | None:
    """5 折交叉验证 AUC 与 FPR≤5% 下 TPR;样本不足返回 None。"""
    y = (df["label"] == "ai").astype(int)
    if y.sum() < MIN_PER_CLASS or (1 - y).sum() < MIN_PER_CLASS:
        return None
    X = df[feats]
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000))
    proba = cross_val_predict(pipe, X, y, method="predict_proba",
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    auc = roc_auc_score(y, proba)
    fpr, tpr, _ = roc_curve(y, proba)
    tpr05 = float(tpr[fpr <= 0.05].max()) if (fpr <= 0.05).any() else 0.0
    return float(auc), tpr05


def eval_subset(df: pd.DataFrame, subset_name: str) -> list[dict]:
    rows = []
    for bucket_name, lo, hi in [("all", 0, 10 ** 9), *BUCKETS]:
        b = df[(df.length_chars >= lo) & (df.length_chars < hi)]
        for fs_name, feats in FEATURE_SETS.items():
            data = b
            if fs_name == "window":
                data = b[b.n_windows >= 2]  # 窗口特征只在真正有多窗口的样本上评
            n_ai = int((data.label == "ai").sum())
            n_human = int((data.label == "human").sum())
            result = auc_tpr(data, feats) if len(data) else None
            rows.append({
                "subset": subset_name, "bucket": bucket_name, "feature_set": fs_name,
                "n_human": n_human, "n_ai": n_ai,
                "auc": round(result[0], 4) if result else "",
                "tpr_at_fpr05": round(result[1], 4) if result else "",
            })
    return rows


def ablation(df: pd.DataFrame) -> list[dict]:
    feats = FEATURE_SETS["combined"]
    base = auc_tpr(df, feats)
    rows = [{"feature_dropped": "(none)", "auc": round(base[0], 4)}]
    for f in feats:
        r = auc_tpr(df, [x for x in feats if x != f])
        rows.append({"feature_dropped": f, "auc": round(r[0], 4)})
    return rows


def main() -> None:
    df = pd.read_csv(FEATURES_PATH, encoding="utf-8-sig")
    matched = df[df.question_id.isin(MATCHED_QIDS)]

    metrics = eval_subset(matched, "matched_Q07-Q12") + eval_subset(df, "all_corpus")
    with (OUT_DIR / "eval_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        w.writeheader(); w.writerows(metrics)

    abl = ablation(matched)
    with (OUT_DIR / "ablation.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["feature_dropped", "auc"])
        w.writeheader(); w.writerows(abl)

    # AUC-长度曲线(配对子集,stylometric 与 combined)
    DELIVER_DIR.mkdir(exist_ok=True)
    curve = [m for m in metrics if m["subset"] == "matched_Q07-Q12"
             and m["bucket"] != "all" and m["feature_set"] in ("stylometric", "combined")]
    with (DELIVER_DIR / "E2_auc_by_length.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0].keys()))
        w.writeheader(); w.writerows(curve)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7, 4.5))
    order = [b[0] for b in BUCKETS]
    for fs, marker in [("stylometric", "o"), ("combined", "s")]:
        pts = {m["bucket"]: m["auc"] for m in curve if m["feature_set"] == fs and m["auc"] != ""}
        xs = [i for i, b in enumerate(order) if b in pts]
        ax.plot(xs, [pts[order[i]] for i in xs], marker=marker, label=fs)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="随机水平")
    ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{b} 字" for b in order])
    ax.set_ylabel("AUC(5 折交叉验证)"); ax.set_xlabel("文本长度桶")
    ax.set_title("E2:平稳性/文体信号的 AUC-长度曲线(同题配对 Q07–Q12)")
    ax.set_ylim(0.4, 1.0); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(DELIVER_DIR / "E2_auc_by_length.png", dpi=200)

    for m in metrics:
        print(m)
    print("\n消融(matched, combined):")
    for r in abl:
        print(r)


if __name__ == "__main__":
    main()
