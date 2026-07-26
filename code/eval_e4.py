"""E4 融合与消融(检验 H4):R = w1·s1 + w2·s2 + w3·s3,先验权重 0.3/0.2/0.5。

- s1 陷阱信号:模拟班级作业内嵌 3 道 T1 陷阱,AI 提交按其平台的 E1 实测命中率
  抽 Binomial(3, p);人类误触率假设 2%(未实测,局限已登记)。s1 = hits/3;
- s2 平稳性:E2 特征留一题外推 logistic 概率(同 E3 的 L2 对照);
- s3 指纹:class_fingerprint.class_signals 的班内 z 分组合,班内 min-max 归一;
- 融合:先验加权(免拟合)为主报告;消融 = 分别去掉 s1/s2/s3;
- 三档分流:建议核查阈值 = 池化 FPR≤5%,观察阈值 = FPR≤20%;
- 模拟设置与 E3 一致(班 20 人、占比 {0.2,0.5,0.7}、REPS=30、ref_size=8、种子 42)。

用法:python eval_e4.py
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from class_fingerprint import (CLASS_SIZE, QIDS, RATIOS, REPS, SEED,
                               class_signals, get_embeddings, l2_probs, load_corpus)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = PROJECT_ROOT / "lab" / "runs" / "E4_2026-07-25"
DELIVER_DIR = PROJECT_ROOT / "deliverables"

# E1 实测 T1 命中率(EXPERIMENT_RECORD 2026-07-24 E1 收口)
TRAP_HIT_RATES = {"deepseek": 0.60, "qianwen": 0.00, "volcengine": 0.70, "zhipu": 0.7333}
HUMAN_FALSE_TRIGGER = 0.02  # 假设值,未实测
N_TRAPS = 3
WEIGHTS = {"s1": 0.3, "s2": 0.2, "s3": 0.5}
REF_PER_PLATFORM = 2  # ref_size=8


def minmax(a: np.ndarray) -> np.ndarray:
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo + 1e-9)


def tpr_at(y: np.ndarray, s: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= max_fpr].max()) if (fpr <= max_fpr).any() else 0.0


def threshold_at_fpr(y: np.ndarray, s: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, thr = roc_curve(y, s)
    ok = np.where(fpr <= max_fpr)[0]
    return float(thr[ok[np.argmax(tpr[ok])]]) if len(ok) else float("inf")


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    df = load_corpus()
    emb = get_embeddings(df)
    l2p = l2_probs()
    rng = np.random.default_rng(SEED)

    ai = df[df.label == "ai"].copy()
    ai["provider"] = ai.sample_id.str.split("_").str[2]
    ai["sample_no"] = ai.sample_id.str.split("_").str[-1].astype(int)
    human = df[df.label == "human"]

    metric_rows, confusion_rows = [], []
    roc_store: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for ratio in RATIOS:
        n_ai = round(CLASS_SIZE * ratio)
        per_method_aucs: dict[str, list[float]] = defaultdict(list)
        pooled: dict[str, list[float]] = defaultdict(list)
        pooled_y: list[int] = []
        for rep in range(REPS):
            qid = QIDS[rep % len(QIDS)]
            q_ai = ai[ai.question_id == qid]
            refs = q_ai[q_ai.sample_no <= REF_PER_PLATFORM]
            pool = q_ai[q_ai.sample_no > 2]
            q_h = human[human.question_id == qid]
            pick_ai = pool.sample(n=n_ai, random_state=int(rng.integers(1 << 31)))
            pick_h = q_h.sample(n=CLASS_SIZE - n_ai, random_state=int(rng.integers(1 << 31)))
            cls = pd.concat([pick_ai, pick_h]).sample(frac=1, random_state=rep)

            sig = class_signals(cls, refs, emb)
            y = (sig.label == "ai").astype(int).to_numpy()
            s3 = minmax(sig.s3.to_numpy())
            s2 = sig.sample_id.map(l2p).to_numpy()
            p_hit = np.array([
                TRAP_HIT_RATES.get(str(s).split("_")[2], 0.5) if l == "ai" else HUMAN_FALSE_TRIGGER
                for s, l in zip(sig.sample_id, sig.label)])
            hits = rng.binomial(N_TRAPS, p_hit)
            s1 = hits / N_TRAPS

            scores = {
                "fusion_prior": WEIGHTS["s1"] * s1 + WEIGHTS["s2"] * s2 + WEIGHTS["s3"] * s3,
                "ablate_no_s1": (WEIGHTS["s2"] * s2 + WEIGHTS["s3"] * s3) / (1 - WEIGHTS["s1"]),
                "ablate_no_s2": (WEIGHTS["s1"] * s1 + WEIGHTS["s3"] * s3) / (1 - WEIGHTS["s2"]),
                "ablate_no_s3": (WEIGHTS["s1"] * s1 + WEIGHTS["s2"] * s2) / (1 - WEIGHTS["s3"]),
                "single_s1": s1, "single_s2": s2, "single_s3": s3,
            }
            for name, s in scores.items():
                per_method_aucs[name].append(roc_auc_score(y, s))
                pooled[name].extend(s)
            pooled_y.extend(y)

        y_arr = np.array(pooled_y)
        for name, aucs in per_method_aucs.items():
            metric_rows.append({
                "ratio": ratio, "method": name,
                "auc_mean": round(float(np.mean(aucs)), 4),
                "auc_std": round(float(np.std(aucs)), 4),
                "tpr_at_fpr05_pooled": round(tpr_at(y_arr, np.array(pooled[name]), 0.05), 4),
            })
        r = np.array(pooled["fusion_prior"])
        roc_store[ratio] = (y_arr, r)
        thr_check = threshold_at_fpr(y_arr, r, 0.05)
        thr_watch = threshold_at_fpr(y_arr, r, 0.20)
        tier = np.where(r >= thr_check, "check", np.where(r >= thr_watch, "watch", "low"))
        for t in ["check", "watch", "low"]:
            confusion_rows.append({"ratio": ratio, "tier": t,
                                   "n_human": int(((tier == t) & (y_arr == 0)).sum()),
                                   "n_ai": int(((tier == t) & (y_arr == 1)).sum())})

    with (RUN_DIR / "E4_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["ratio", "method", "auc_mean", "auc_std",
                                          "tpr_at_fpr05_pooled"])
        w.writeheader(); w.writerows(metric_rows)
    with (RUN_DIR / "E4_confusion.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["ratio", "tier", "n_human", "n_ai"])
        w.writeheader(); w.writerows(confusion_rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for ratio, (y_arr, r) in roc_store.items():
        fpr, tpr, _ = roc_curve(y_arr, r)
        ax.plot(fpr, tpr, label=f"AI 占比 {int(ratio*100)}%(AUC={roc_auc_score(y_arr, r):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
    ax.axvline(0.05, color="red", ls=":", lw=0.8, label="FPR=5% 阈线")
    ax.set_xlabel("FPR(冤枉人类比例)"); ax.set_ylabel("TPR(抓出 AI 比例)")
    ax.set_title("E4 融合器 ROC(先验权重 0.3/0.2/0.5,池化)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    DELIVER_DIR.mkdir(exist_ok=True)
    fig.savefig(DELIVER_DIR / "E4_roc.png", dpi=200)

    for r_ in metric_rows:
        print(r_)
    print()
    for c in confusion_rows:
        print(c)


if __name__ == "__main__":
    main()
