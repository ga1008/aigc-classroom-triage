"""生成论文四图的中英双语版本(Fig.1–4 → deliverables/*_{en,zh}.png)。

Fig.1 由 E2 指标 CSV 复现;Fig.2/3 由 E3 embedding 缓存重建示例班级(种子 42,
Q07,50% 占比,参考集 8);Fig.4 重跑 E4 融合模拟取池化 ROC(与 eval_e4 同参数)。
中英两版取自同一份数据,仅文字不同。

用法:python make_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from class_fingerprint import (CLASS_SIZE, QIDS, RATIOS, REPS, SEED,
                               class_signals, get_embeddings, l2_probs, load_corpus)
from eval_e4 import (HUMAN_FALSE_TRIGGER, N_TRAPS, REF_PER_PLATFORM,
                     TRAP_HIT_RATES, WEIGHTS, minmax)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DELIVER = PROJECT_ROOT / "deliverables"

TXT = {
    "en": {
        "fig1_title": "Stylometric AUC by length bucket (matched corpus Q07–Q12)",
        "fig1_x": "Text length bucket (characters)", "fig1_y": "AUC (five-fold CV)",
        "fig1_series": {"stylometric": "stylometric", "combined": "combined"},
        "fig1_chance": "chance level",
        "fig1_note_short": "no AI answers\n(338 human only)", "fig1_note_long": "7 human answers only",
        "buckets": ["<800", "800–2,000", ">2,000"],
        "fig2_title": "Pairwise embedding similarity, example class (50% AI)",
        "fig3_title": "PCA projection of the example class",
        "fig3_ai": "AI submission", "fig3_h": "authentic submission", "fig3_ref": "reference answer",
        "fig4_title": "ROC of the fused risk score (pooled over 30 repetitions)",
        "fig4_x": "False-positive rate", "fig4_y": "True-positive rate",
        "fig4_lab": lambda r, a: f"{int(r*100)}% AI prevalence (AUC = {a:.3f})",
        "fig4_thr": "FPR = 5% constraint",
    },
    "zh": {
        "fig1_title": "文体信号分长度桶 AUC(同题配对 Q07–Q12)",
        "fig1_x": "文本长度桶(字)", "fig1_y": "AUC(5 折交叉验证)",
        "fig1_series": {"stylometric": "文体特征", "combined": "组合特征"},
        "fig1_chance": "随机水平",
        "fig1_note_short": "无 AI 样本\n(仅 338 份人类)", "fig1_note_long": "仅 7 份人类样本",
        "buckets": ["<800", "800–2000", ">2000"],
        "fig2_title": "示例班级两两 embedding 相似度(50% AI)",
        "fig3_title": "示例班级 PCA 投影",
        "fig3_ai": "AI 提交", "fig3_h": "真实提交", "fig3_ref": "参考答案",
        "fig4_title": "融合风险分 ROC(30 次重复池化)",
        "fig4_x": "假阳性率", "fig4_y": "真阳性率",
        "fig4_lab": lambda r, a: f"AI 占比 {int(r*100)}%(AUC = {a:.3f})",
        "fig4_thr": "FPR = 5% 约束",
    },
}


def setup(lang: str) -> None:
    plt.rcParams["font.sans-serif"] = (["Times New Roman", "Arial"] if lang == "en"
                                       else ["Microsoft YaHei", "SimHei"])
    plt.rcParams["axes.unicode_minus"] = False


def fig1(lang: str) -> None:
    t = TXT[lang]
    rows = list(csv.DictReader((DELIVER / "E2_auc_by_length.csv").open(encoding="utf-8-sig")))
    order = ["<800", "800-2000", ">2000"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for key, marker in [("stylometric", "o"), ("combined", "s")]:
        pts = {r["bucket"]: float(r["auc"]) for r in rows
               if r["feature_set"] == key and r["auc"]}
        xs = [i for i, b in enumerate(order) if b in pts]
        ax.plot(xs, [pts[order[i]] for i in xs], marker=marker, ms=8,
                label=t["fig1_series"][key])
    ax.axhline(0.5, color="gray", ls="--", lw=0.9, label=t["fig1_chance"])
    ax.text(0, 0.62, t["fig1_note_short"], ha="center", fontsize=9, color="dimgray")
    ax.text(2, 0.62, t["fig1_note_long"], ha="center", fontsize=9, color="dimgray")
    ax.set_xticks(range(3)); ax.set_xticklabels(t["buckets"])
    ax.set_xlim(-0.4, 2.4); ax.set_ylim(0.4, 1.0)
    ax.set_xlabel(t["fig1_x"]); ax.set_ylabel(t["fig1_y"]); ax.set_title(t["fig1_title"])
    ax.legend(loc="upper right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(DELIVER / f"E2_auc_by_length_{lang}.png", dpi=300)
    plt.close(fig)


def example_class(df, emb):
    rng = np.random.default_rng(SEED)
    ai = df[df.label == "ai"].copy()
    ai["sample_no"] = ai.sample_id.str.split("_").str[-1].astype(int)
    human = df[df.label == "human"]
    qid = QIDS[0]
    q_ai = ai[ai.question_id == qid]
    refs = q_ai[q_ai.sample_no <= 2]
    pool = q_ai[q_ai.sample_no > 2]
    pick_ai = pool.sample(n=10, random_state=int(rng.integers(1 << 31)))
    pick_h = human[human.question_id == qid].sample(n=10, random_state=int(rng.integers(1 << 31)))
    cls = pd.concat([pick_ai, pick_h])
    return cls.sort_values("label"), refs  # "ai" 排在 "human" 前


def fig23(lang: str, cls, refs, emb) -> None:
    t = TXT[lang]
    ids = cls.sample_id.tolist()
    labels = cls.label.tolist()
    mat = np.vstack([emb[s] for s in ids])
    sims = mat @ mat.T
    n_ai = labels.count("ai")

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(sims, cmap="viridis", vmin=0.3, vmax=1.0)
    ax.axhline(n_ai - 0.5, color="red", lw=1.2)
    ax.axvline(n_ai - 0.5, color="red", lw=1.2)
    ax.set_title(t["fig2_title"])
    fig.colorbar(im)
    fig.tight_layout(); fig.savefig(DELIVER / f"E3_heatmap_{lang}.png", dpi=300)
    plt.close(fig)

    all_ids = ids + refs.sample_id.tolist()
    all_mat = np.vstack([emb[s] for s in all_ids])
    centered = all_mat - all_mat.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pts = centered @ vt[:2].T
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    n = len(ids)
    ai_idx = [i for i, l in enumerate(labels) if l == "ai"]
    h_idx = [i for i, l in enumerate(labels) if l != "ai"]
    ax.scatter(pts[ai_idx, 0], pts[ai_idx, 1], c="#d62728", s=48, label=t["fig3_ai"])
    ax.scatter(pts[h_idx, 0], pts[h_idx, 1], c="#1f77b4", s=48, label=t["fig3_h"])
    ax.scatter(pts[n:, 0], pts[n:, 1], marker="x", c="black", s=64, label=t["fig3_ref"])
    ax.set_title(t["fig3_title"]); ax.legend()
    fig.tight_layout(); fig.savefig(DELIVER / f"E3_scatter_{lang}.png", dpi=300)
    plt.close(fig)


def fig4_data(df, emb):
    """重跑 E4 融合模拟,返回 {ratio: (y, score)}(与 eval_e4 同参数/种子)。"""
    l2p = l2_probs()
    rng = np.random.default_rng(SEED)
    ai = df[df.label == "ai"].copy()
    ai["sample_no"] = ai.sample_id.str.split("_").str[-1].astype(int)
    human = df[df.label == "human"]
    out = {}
    for ratio in RATIOS:
        n_ai = round(CLASS_SIZE * ratio)
        ys, ss = [], []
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
            p_hit = np.array([TRAP_HIT_RATES.get(str(s).split("_")[2], 0.5)
                              if l == "ai" else HUMAN_FALSE_TRIGGER
                              for s, l in zip(sig.sample_id, sig.label)])
            s1 = rng.binomial(N_TRAPS, p_hit) / N_TRAPS
            ss.extend(WEIGHTS["s1"] * s1 + WEIGHTS["s2"] * s2 + WEIGHTS["s3"] * s3)
            ys.extend(y)
        out[ratio] = (np.array(ys), np.array(ss))
    return out


def fig4(lang: str, data) -> None:
    t = TXT[lang]
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for ratio, (y, s) in data.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=t["fig4_lab"](ratio, roc_auc_score(y, s)))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
    ax.axvline(0.05, color="red", ls=":", lw=1.0, label=t["fig4_thr"])
    ax.set_xlabel(t["fig4_x"]); ax.set_ylabel(t["fig4_y"]); ax.set_title(t["fig4_title"])
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(DELIVER / f"E4_roc_{lang}.png", dpi=300)
    plt.close(fig)


def main() -> None:
    df = load_corpus()
    emb = get_embeddings(df)
    cls, refs = example_class(df, emb)
    data = fig4_data(df, emb)
    for lang in ["en", "zh"]:
        setup(lang)
        fig1(lang)
        fig23(lang, cls, refs, emb)
        fig4(lang, data)
        print(lang, "done")


if __name__ == "__main__":
    main()
