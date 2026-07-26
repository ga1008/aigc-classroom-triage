"""E0 AI 语料采集:题目 × 平台 × 采样数,原始响应落盘 JSONL,正文导出 txt。

用法(在 lab/src/ 下):
    python collect_ai_corpus.py                     # 全量 6题×5平台×6采样
    python collect_ai_corpus.py --providers zhipu   # 只跑指定平台
    python collect_ai_corpus.py --samples 2         # 每组合采样数

断点续采:重复运行会跳过 raw/<provider>.jsonl 中已存在的 (question_id, sample_no),
不会重复花钱。生成协议见 materials/prompts/gen_protocol_v1.md(无 system prompt、
不传 temperature、单轮)。
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from providers import PROVIDERS, ProviderError, chat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = PROJECT_ROOT / "materials" / "prompts" / "questions_v1.jsonl"
AI_CORPUS_DIR = PROJECT_ROOT / "materials" / "ai_corpus"
DEFAULT_RUN_DIR = PROJECT_ROOT / "lab" / "runs" / "E0_2026-07-23"
DEFAULT_SAMPLES_PER_COMBO = 6


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done_keys(raw_path: Path) -> set[tuple[str, int]]:
    """已成功采集的 (question_id, sample_no),用于断点续采。"""
    done = set()
    if raw_path.exists():
        with raw_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done.add((rec["question_id"], rec["sample_no"]))
    return done


def collect_for_provider(provider: str, questions: list[dict], samples: int, run_dir: Path) -> dict:
    """单平台顺序采集(平台间并行、平台内串行,避免触发限流)。"""
    raw_path = run_dir / "raw" / f"{provider}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_keys(raw_path)
    ok, failed, skipped = 0, [], 0

    for q in questions:
        for sample_no in range(1, samples + 1):
            if (q["question_id"], sample_no) in done:
                skipped += 1
                continue
            try:
                record = chat(provider, [{"role": "user", "content": q["text"]}])
            except ProviderError as exc:
                failed.append((q["question_id"], sample_no, str(exc)[:200]))
                continue
            record["question_id"] = q["question_id"]
            record["sample_no"] = sample_no
            with raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            txt_path = AI_CORPUS_DIR / f"ai_{q['question_id']}_{provider}_{sample_no:02d}.txt"
            txt_path.write_text(record["response"], encoding="utf-8")
            ok += 1
            print(f"{provider} {q['question_id']} #{sample_no} ok "
                  f"({len(record['response'])}字, {record['latency_s']}s, "
                  f"finish={record['finish_reason']})", flush=True)
    return {"provider": provider, "ok": ok, "skipped": skipped, "failed": failed}


def main() -> None:
    parser = argparse.ArgumentParser(description="E0 AI 语料采集")
    parser.add_argument("--providers", nargs="*", default=sorted(PROVIDERS),
                        choices=sorted(PROVIDERS))
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES_PER_COMBO)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    args = parser.parse_args()

    questions = load_questions(args.questions)
    AI_CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    total = len(questions) * len(args.providers) * args.samples
    print(f"计划:{len(questions)}题 × {len(args.providers)}平台 × {args.samples}采样 = {total} 次调用")

    results = []
    with ThreadPoolExecutor(max_workers=len(args.providers)) as pool:
        futures = {pool.submit(collect_for_provider, p, questions, args.samples, args.run_dir): p
                   for p in args.providers}
        for future in as_completed(futures):
            results.append(future.result())

    print("\n=== 汇总 ===")
    for r in sorted(results, key=lambda x: x["provider"]):
        print(f"{r['provider']:<12} 成功 {r['ok']}  跳过(已有) {r['skipped']}  失败 {len(r['failed'])}")
        for qid, n, err in r["failed"]:
            print(f"    FAIL {qid}#{n}: {err}")
    if any(r["failed"] for r in results):
        raise SystemExit("存在失败组合,重跑本脚本可断点续采。")


if __name__ == "__main__":
    main()
