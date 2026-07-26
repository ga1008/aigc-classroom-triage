"""E3 班级级参考指纹(A3 模块,检验 H3,核心实验)。

设计:DESIGN 1.3 / 3.E3;实现适配(防泄漏拆分、班级规模 20 等)见
EXPERIMENT_RECORD 2026-07-24 "E3 启动"条目。

流程:
1. 每题 24 份 AI 拆分:sample_no 1–2(×4 平台)= 8 份参考指纹;3–6 = 16 份被测池;
2. 模拟班级:每班 20 份提交,AI 占比 ∈ {0.2, 0.5, 0.7},每档每题重复 REPS 次抽样;
3. 班内四路免拟合信号(均在班级上下文中计算):
   - d_sem:与参考指纹 embedding 余弦相似度 top-5 均值;
   - d_struct:结构序列(标题/编号/列表/段落)与参考的相似度 top-5 均值;
   - d_content:罕见词 2-gram 与参考共享的 IDF 质量占比;
   - clus:班内相似度图连通分量规模 × 分量成员 d_sem 均值(阈值取班内 90 分位,自校准);
4. s3 = 四信号班内 z 分均值;对照 L2 = 留一题外推的 stationarity logistic 概率;
5. 指标:每档 AUC(重复间均值±std)、FPR≤5% 下 TPR(池化);敏感性 ref_size ∈ {4, 8}。

用法:python class_fingerprint.py
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from providers import embed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = PROJECT_ROOT / "materials" / "corpus_index.csv"
E2_FEATURES = PROJECT_ROOT / "lab" / "runs" / "E2_2026-07-23" / "features.csv"
RUN_DIR = PROJECT_ROOT / "lab" / "runs" / "E3_2026-07-24"
DELIVER_DIR = PROJECT_ROOT / "deliverables"
EMB_CACHE = RUN_DIR / "embeddings.npz"

QIDS = [f"Q{i:02d}" for i in range(7, 13)]
CLASS_SIZE = 20
RATIOS = [0.2, 0.5, 0.7]
REPS = 30
REF_SIZES = [4, 8]  # 每平台 1 / 2 份
SEED = 42
TOP_K = 5
L2_FEATS = ["sent_len_mean", "sent_len_var", "clause_density", "four_char_pct", "mtld",
            "win_feat_cv_mean", "adj_cos_mean", "adj_cos_min"]


# ---------- 数据与 embedding ----------

def load_corpus() -> pd.DataFrame:
    df = pd.read_csv(INDEX_PATH, encoding="utf-8-sig")
    df = df[df.question_id.isin(QIDS)].copy()
    df["text"] = df["path"].map(lambda p: (PROJECT_ROOT / p).read_text(encoding="utf-8"))
    return df


def get_embeddings(df: pd.DataFrame) -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    if EMB_CACHE.exists():
        cache = dict(np.load(EMB_CACHE))
    missing = df[~df.sample_id.isin(cache)]
    if len(missing):
        print(f"embedding {len(missing)} 条(缓存 {len(cache)} 条)...")
        vecs = embed(missing["text"].tolist())
        for sid, v in zip(missing["sample_id"], vecs):
            cache[sid] = np.asarray(v, dtype=np.float32)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(EMB_CACHE, **cache)
    norm = {k: v / (np.linalg.norm(v) + 1e-9) for k, v in cache.items()}
    return norm


# ---------- 信号 ----------

HEAD_RE = re.compile(r"^(#{1,6}\s|[一二三四五六七八九十]+[、.]|【.+】)")
NUM_RE = re.compile(r"^\s*\d+[..、))]")
BULLET_RE = re.compile(r"^\s*[-*•·]")


def structure_seq(text: str) -> str:
    seq = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if HEAD_RE.match(line):
            seq.append("H")
        elif NUM_RE.match(line):
            seq.append("N")
        elif BULLET_RE.match(line):
            seq.append("B")
        else:
            seq.append("P" if len(line) < 120 else "L")
    return "".join(seq) or "P"


def word_bigrams(text: str) -> set[tuple[str, str]]:
    toks = [t for t in jieba.lcut(text) if len(t.strip()) >= 2]
    return set(zip(toks, toks[1:]))


def topk_mean(sims: np.ndarray, k: int = TOP_K) -> float:
    k = min(k, len(sims))
    return float(np.sort(sims)[-k:].mean())


def class_signals(class_df: pd.DataFrame, refs_df: pd.DataFrame,
                  emb: dict[str, np.ndarray]) -> pd.DataFrame:
    ref_mat = np.vstack([emb[s] for s in refs_df.sample_id])
    x_mat = np.vstack([emb[s] for s in class_df.sample_id])
    sem = np.array([topk_mean(ref_mat @ x) for x in x_mat])

    ref_structs = [structure_seq(t) for t in refs_df.text]
    struct = np.array([
        topk_mean(np.array([SequenceMatcher(None, structure_seq(t), r).ratio()
                            for r in ref_structs]))
        for t in class_df.text])

    docs = [word_bigrams(t) for t in class_df.text] + [word_bigrams(t) for t in refs_df.text]
    n_docs = len(docs)
    df_count: dict[tuple, int] = defaultdict(int)
    for d in docs:
        for g in d:
            df_count[g] += 1
    idf = {g: np.log(n_docs / c) for g, c in df_count.items()}
    ref_union = set().union(*docs[len(class_df):]) if len(refs_df) else set()
    content = []
    for d in docs[:len(class_df)]:
        total = sum(idf[g] for g in d) + 1e-9
        rare_shared = sum(idf[g] for g in d & ref_union if df_count[g] <= 3)
        content.append(rare_shared / total)
    content = np.array(content)

    # 班内聚类:阈值取班内两两相似度 90 分位,连通分量(自校准,无需调参)
    sims = x_mat @ x_mat.T
    n = len(class_df)
    triu = sims[np.triu_indices(n, k=1)]
    thr = float(np.quantile(triu, 0.9))
    adj = sims >= thr
    comp = -np.ones(n, dtype=int)
    cid = 0
    for i in range(n):
        if comp[i] >= 0:
            continue
        stack = [i]
        comp[i] = cid
        while stack:
            u = stack.pop()
            for v in range(n):
                if adj[u, v] and comp[v] < 0:
                    comp[v] = cid
                    stack.append(v)
        cid += 1
    clus = np.zeros(n)
    for c in range(cid):
        idx = np.where(comp == c)[0]
        size_norm = (len(idx) - 1) / max(n - 1, 1)
        clus[idx] = size_norm * sem[idx].mean()

    out = class_df[["sample_id", "label", "question_id"]].copy()
    out["d_sem"], out["d_struct"], out["d_content"], out["clus"] = sem, struct, content, clus
    z = lambda a: (a - a.mean()) / (a.std() + 1e-9)
    out["s3"] = (z(sem) + z(struct) + z(content) + z(clus)) / 4
    return out


# ---------- L2 对照(留一题外推) ----------

def l2_probs() -> dict[str, float]:
    feat = pd.read_csv(E2_FEATURES, encoding="utf-8-sig")
    feat = feat[feat.question_id.isin(QIDS)]
    probs: dict[str, float] = {}
    for held in QIDS:
        train = feat[feat.question_id != held]
        test = feat[feat.question_id == held]
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000))
        pipe.fit(train[L2_FEATS], (train.label == "ai").astype(int))
        p = pipe.predict_proba(test[L2_FEATS])[:, 1]
        probs.update(dict(zip(test.sample_id, p)))
    return probs


# ---------- 模拟与评估 ----------

def simulate(df: pd.DataFrame, emb: dict[str, np.ndarray], l2p: dict[str, float]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    ai = df[df.label == "ai"].copy()
    ai["sample_no"] = ai.sample_id.str.split("_").str[-1].astype(int)
    human = df[df.label == "human"]

    rows = []
    example_dumped = False
    for ref_size in REF_SIZES:
        per_platform = ref_size // 4
        for ratio in RATIOS:
            n_ai = round(CLASS_SIZE * ratio)
            aucs_s3, aucs_l2 = [], []
            sig_aucs = defaultdict(list)
            pooled_s3, pooled_l2, pooled_y = [], [], []
            for rep in range(REPS):
                qid = QIDS[rep % len(QIDS)]
                q_ai = ai[ai.question_id == qid]
                refs = q_ai[q_ai.sample_no <= per_platform]
                pool = q_ai[q_ai.sample_no > 2]  # 被测池固定为 3–6 号,与最大参考集不相交
                q_h = human[human.question_id == qid]
                pick_ai = pool.sample(n=n_ai, random_state=int(rng.integers(1 << 31)))
                pick_h = q_h.sample(n=CLASS_SIZE - n_ai, random_state=int(rng.integers(1 << 31)))
                cls = pd.concat([pick_ai, pick_h]).sample(frac=1, random_state=rep)
                sig = class_signals(cls, refs, emb)
                y = (sig.label == "ai").astype(int).to_numpy()
                aucs_s3.append(roc_auc_score(y, sig.s3))
                for col in ["d_sem", "d_struct", "d_content", "clus"]:
                    sig_aucs[col].append(roc_auc_score(y, sig[col]))
                p2 = sig.sample_id.map(l2p).to_numpy()
                aucs_l2.append(roc_auc_score(y, p2))
                pooled_s3.extend(sig.s3)
                pooled_l2.extend(p2)
                pooled_y.extend(y)
                if not example_dumped and ref_size == 8 and abs(ratio - 0.5) < 1e-9 and rep == 0:
                    dump_visuals(cls, refs, sig, emb)
                    example_dumped = True

            def tpr05(y_arr, s_arr):
                fpr, tpr, _ = roc_curve(y_arr, s_arr)
                return float(tpr[fpr <= 0.05].max()) if (fpr <= 0.05).any() else 0.0

            rows.append({"ratio": ratio, "method": "s3_combined", "ref_size": ref_size,
                         "auc_mean": round(float(np.mean(aucs_s3)), 4),
                         "auc_std": round(float(np.std(aucs_s3)), 4),
                         "tpr_at_fpr05_pooled": round(tpr05(pooled_y, pooled_s3), 4)})
            if ref_size == max(REF_SIZES):
                rows.append({"ratio": ratio, "method": "L2_stationarity", "ref_size": "",
                             "auc_mean": round(float(np.mean(aucs_l2)), 4),
                             "auc_std": round(float(np.std(aucs_l2)), 4),
                             "tpr_at_fpr05_pooled": round(tpr05(pooled_y, pooled_l2), 4)})
                for col, vals in sig_aucs.items():
                    rows.append({"ratio": ratio, "method": f"signal_{col}", "ref_size": ref_size,
                                 "auc_mean": round(float(np.mean(vals)), 4),
                                 "auc_std": round(float(np.std(vals)), 4),
                                 "tpr_at_fpr05_pooled": ""})
    return rows


def dump_visuals(cls: pd.DataFrame, refs: pd.DataFrame, sig: pd.DataFrame,
                 emb: dict[str, np.ndarray]) -> None:
    """示例班级(50% 档)的相似度热力图与 PCA 散点。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    DELIVER_DIR.mkdir(exist_ok=True)

    order = sig.sort_values("label").index
    ids = cls.loc[order, "sample_id"]
    labels = cls.loc[order, "label"].tolist()
    mat = np.vstack([emb[s] for s in ids])
    sims = mat @ mat.T
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sims, cmap="viridis", vmin=0.3, vmax=1.0)
    n_ai = labels.count("ai")
    ax.axhline(n_ai - 0.5, color="red", lw=1)
    ax.axvline(n_ai - 0.5, color="red", lw=1)
    ax.set_title("E3 示例班级相似度矩阵(50% AI;红线上/左为 AI)")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(DELIVER_DIR / "E3_heatmap.png", dpi=200)
    plt.close(fig)

    all_ids = list(ids) + list(refs.sample_id)
    all_mat = np.vstack([emb[s] for s in all_ids])
    centered = all_mat - all_mat.mean(axis=0)
    u, s_, vt = np.linalg.svd(centered, full_matrices=False)
    pts = centered @ vt[:2].T
    fig, ax = plt.subplots(figsize=(7, 5.5))
    n_cls = len(ids)
    colors = ["#d62728" if l == "ai" else "#1f77b4" for l in labels]
    ax.scatter(pts[:n_cls, 0], pts[:n_cls, 1], c=colors, s=45)
    ax.scatter(pts[n_cls:, 0], pts[n_cls:, 1], marker="x", c="black", s=60)
    ax.set_title("E3 示例班级 PCA(红=AI 提交,蓝=人类,×=参考指纹)")
    fig.tight_layout()
    fig.savefig(DELIVER_DIR / "E3_scatter.png", dpi=200)
    plt.close(fig)


def main() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    df = load_corpus()
    emb = get_embeddings(df)
    l2p = l2_probs()
    rows = simulate(df, emb, l2p)

    fieldnames = ["ratio", "method", "ref_size", "auc_mean", "auc_std", "tpr_at_fpr05_pooled"]
    for path in [RUN_DIR / "E3_metrics.csv", DELIVER_DIR / "E3_auc_table.csv"]:
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
