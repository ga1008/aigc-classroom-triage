"""E5 鲁棒性评估(检验 H5):改写攻击与提示词攻击下 L2/L3 的 AUC 衰减。

三个条件,同一批人类语料(Q07–Q12 全部 519 份)作阴性类:
- original:被测池原始 AI(sample_no>2,每题 16 份);
- paraphrase:改写攻击语料(para_*,每题 5 份);
- prompt_attack:提示词攻击语料(atk_*,每题 ≤12 份)。

方法:
- L2_stationarity:留一题外推 logistic(与 E3/E4 同一模型族),对攻击文本重提特征;
- L3_d_sem:与参考指纹(sample_no≤2,8 份/题)的 embedding top-5 余弦。
指标:池化 AUC 与 TPR@FPR≤5%,报告 delta(相对 original)。

用法:python eval_e5.py(hybrid 语料生成完毕后运行)
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from class_fingerprint import QIDS, get_embeddings, load_corpus, topk_mean
from providers import embed
from stationarity import extract

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HYBRID_DIR = PROJECT_ROOT / "materials" / "hybrid_corpus"
E2_FEATURES = PROJECT_ROOT / "lab" / "runs" / "E2_2026-07-23" / "features.csv"
RUN_DIR = PROJECT_ROOT / "lab" / "runs" / "E5_2026-07-25"
DELIVER_DIR = PROJECT_ROOT / "deliverables"
HYB_EMB_CACHE = RUN_DIR / "embeddings_hybrid.npz"

L2_FEATS = ["sent_len_mean", "sent_len_var", "clause_density", "four_char_pct", "mtld",
            "win_feat_cv_mean", "adj_cos_mean", "adj_cos_min"]


def load_hybrid() -> pd.DataFrame:
    rows = []
    for txt in sorted(HYBRID_DIR.glob("*.txt")):
        parts = txt.stem.split("_")
        kind = "paraphrase" if parts[0] == "para" else "prompt_attack"
        rows.append({"sample_id": txt.stem, "question_id": parts[1], "condition": kind,
                     "text": txt.read_text(encoding="utf-8")})
    return pd.DataFrame(rows)


def hybrid_embeddings(hyb: pd.DataFrame) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    if HYB_EMB_CACHE.exists():
        cache = dict(np.load(HYB_EMB_CACHE))
    missing = hyb[~hyb.sample_id.isin(cache)]
    if len(missing):
        print(f"embedding hybrid {len(missing)} 条...")
        vecs = embed(missing["text"].tolist())
        for sid, v in zip(missing["sample_id"], vecs):
            cache[sid] = np.asarray(v, dtype=np.float32)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(HYB_EMB_CACHE, **cache)
    return {k: v / (np.linalg.norm(v) + 1e-9) for k, v in cache.items()}


def l2_models() -> dict[str, object]:
    """留一题:每题一个在其余 5 题(原始 human/ai)上训练的 logistic。"""
    feat = pd.read_csv(E2_FEATURES, encoding="utf-8-sig")
    feat = feat[feat.question_id.isin(QIDS)]
    models = {}
    for held in QIDS:
        train = feat[feat.question_id != held]
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000))
        pipe.fit(train[L2_FEATS], (train.label == "ai").astype(int))
        models[held] = pipe
    return models


def l2_score(texts_df: pd.DataFrame, models: dict) -> np.ndarray:
    feats = pd.DataFrame([extract(t) for t in texts_df.text])
    out = np.zeros(len(texts_df))
    for qid, model in models.items():
        mask = (texts_df.question_id == qid).to_numpy()
        if mask.any():
            out[mask] = model.predict_proba(feats.loc[mask, L2_FEATS])[:, 1]
    return out


def metrics(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    fpr, tpr, _ = roc_curve(y, s)
    tpr05 = float(tpr[fpr <= 0.05].max()) if (fpr <= 0.05).any() else 0.0
    return float(roc_auc_score(y, s)), tpr05


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    df = load_corpus()
    emb = get_embeddings(df)
    hyb = load_hybrid()
    hyb_emb = hybrid_embeddings(hyb)
    models = l2_models()

    ai = df[df.label == "ai"].copy()
    ai["sample_no"] = ai.sample_id.str.split("_").str[-1].astype(int)
    human = df[df.label == "human"].copy()
    orig_pool = ai[ai.sample_no > 2]
    refs = ai[ai.sample_no <= 2]
    ref_mats = {q: np.vstack([emb[s] for s in refs[refs.question_id == q].sample_id])
                for q in QIDS}

    conditions: dict[str, pd.DataFrame] = {
        "original": orig_pool[["sample_id", "question_id", "text"]],
        "paraphrase": hyb[hyb.condition == "paraphrase"],
        "prompt_attack": hyb[hyb.condition == "prompt_attack"],
    }

    print("提取人类 L2 特征(519 份,较慢)...")
    human_l2 = l2_score(human, models)
    human_sem = np.array([topk_mean(ref_mats[q] @ emb[s])
                          for q, s in zip(human.question_id, human.sample_id)])

    rows = []
    base: dict[str, float] = {}
    for cond, cdf in conditions.items():
        if not len(cdf):
            print(f"跳过空条件 {cond}")
            continue
        print(f"评估 {cond}(n={len(cdf)})...")
        emb_src = emb if cond == "original" else hyb_emb
        ai_sem = np.array([topk_mean(ref_mats[q] @ emb_src[s])
                           for q, s in zip(cdf.question_id, cdf.sample_id)])
        ai_l2 = l2_score(cdf, models)
        y = np.concatenate([np.ones(len(cdf)), np.zeros(len(human))])
        for method, s_ai, s_h in [("L3_d_sem", ai_sem, human_sem),
                                  ("L2_stationarity", ai_l2, human_l2)]:
            auc, tpr05 = metrics(y, np.concatenate([s_ai, s_h]))
            if cond == "original":
                base[method] = auc
            rows.append({"method": method, "condition": cond, "n_ai": len(cdf),
                         "auc": round(auc, 4), "tpr_at_fpr05": round(tpr05, 4),
                         "delta_vs_original": round(auc - base.get(method, auc), 4)})

    fieldnames = ["method", "condition", "n_ai", "auc", "tpr_at_fpr05", "delta_vs_original"]
    for path in [RUN_DIR / "E5_decay.csv", DELIVER_DIR / "E5_decay.csv"]:
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
