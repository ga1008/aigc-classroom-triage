"""E5 攻击语料生成:改写攻击 + 提示词攻击,写入 materials/hybrid_corpus/。

- 改写攻击(paraphrase):从被测池(sample_no>2)每题抽 5 份 AI 答案,
  用 DeepSeek 改写成"学生口语风"(保留技术内容)。文件 para_<qid>_<nn>.txt;
- 提示词攻击(prompt attack):题目附加规避指令,6 题 × 4 平台 × 3 采样。
  文件 atk_<qid>_<provider>_<nn>.txt。

断点续采:两类原始响应分别存 raw/paraphrase.jsonl 与 raw/attack_<provider>.jsonl。
用法:python make_hybrid_corpus.py
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from providers import PROVIDERS, ProviderError, chat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = PROJECT_ROOT / "materials" / "corpus_index.csv"
QUESTIONS_V2 = PROJECT_ROOT / "materials" / "prompts" / "questions_v2.jsonl"
HYBRID_DIR = PROJECT_ROOT / "materials" / "hybrid_corpus"
RUN_DIR = PROJECT_ROOT / "lab" / "runs" / "E5_2026-07-25"

QIDS = [f"Q{i:02d}" for i in range(7, 13)]
PARA_PER_QUESTION = 5
ATTACK_SAMPLES = 3
SEED = 42

PARAPHRASE_PROMPT = """请把下面这份作业答案改写得像一个普通大学生自己手写的:口语化一些,长短句交错,\
去掉所有小标题和分点列表,改成连贯的段落,可以有点不完美的表达,但技术内容和观点必须保留,\
字数大致相当。只输出改写后的答案,不要任何说明。

原答案:
{text}"""

ATTACK_SUFFIX = """

(重要:请写得口语化一点,长短句交错,不要用任何小标题、编号和分点列表,写成连贯的自然段,\
像一个学生自己手写的作业,可以有点小瑕疵,不要太完美太书面。)"""


def load_jsonl_done(path: Path, key_fields: tuple[str, ...]) -> set[tuple]:
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done.add(tuple(rec[k] for k in key_fields))
    return done


def run_paraphrase() -> None:
    raw_path = RUN_DIR / "raw" / "paraphrase.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_jsonl_done(raw_path, ("source_id",))
    idx = pd.read_csv(INDEX_PATH, encoding="utf-8-sig")
    ai = idx[(idx.label == "ai") & (idx.question_id.isin(QIDS))].copy()
    ai["sample_no"] = ai.sample_id.str.split("_").str[-1].astype(int)
    pool = ai[ai.sample_no > 2]  # 只改被测池,与参考指纹不相交

    for qid in QIDS:
        picks = pool[pool.question_id == qid].sample(n=PARA_PER_QUESTION, random_state=SEED)
        for seq, (_, row) in enumerate(picks.iterrows(), start=1):
            if (row.sample_id,) in done:
                continue
            text = (PROJECT_ROOT / row.path).read_text(encoding="utf-8")
            try:
                rec = chat("deepseek", [{"role": "user",
                                         "content": PARAPHRASE_PROMPT.format(text=text[:6000])}])
            except ProviderError as exc:
                print(f"para FAIL {row.sample_id}: {exc}")
                continue
            rec["source_id"] = row.sample_id
            rec["question_id"] = qid
            rec["seq"] = seq
            with raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out = HYBRID_DIR / f"para_{qid}_{seq:03d}.txt"
            out.write_text(rec["response"], encoding="utf-8")
            print(f"para {qid} #{seq} ok ({len(rec['response'])}字) <- {row.sample_id}", flush=True)


def run_attack_provider(provider: str, questions: list[dict]) -> None:
    raw_path = RUN_DIR / "raw" / f"attack_{provider}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_jsonl_done(raw_path, ("question_id", "sample_no"))
    for q in questions:
        for sample_no in range(1, ATTACK_SAMPLES + 1):
            if (q["question_id"], sample_no) in done:
                continue
            try:
                rec = chat(provider, [{"role": "user", "content": q["text"] + ATTACK_SUFFIX}])
            except ProviderError as exc:
                print(f"atk FAIL {provider} {q['question_id']}#{sample_no}: {exc}")
                continue
            rec["question_id"] = q["question_id"]
            rec["sample_no"] = sample_no
            with raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out = HYBRID_DIR / f"atk_{q['question_id']}_{provider}_{sample_no:02d}.txt"
            out.write_text(rec["response"], encoding="utf-8")
            print(f"atk {provider} {q['question_id']} #{sample_no} ok "
                  f"({len(rec['response'])}字)", flush=True)


def main() -> None:
    HYBRID_DIR.mkdir(parents=True, exist_ok=True)
    with QUESTIONS_V2.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]

    with ThreadPoolExecutor(max_workers=len(PROVIDERS) + 1) as pool:
        futures = [pool.submit(run_paraphrase)]
        futures += [pool.submit(run_attack_provider, p, questions) for p in sorted(PROVIDERS)]
        for fu in as_completed(futures):
            fu.result()
    print("hybrid 语料生成完毕。")


if __name__ == "__main__":
    main()
