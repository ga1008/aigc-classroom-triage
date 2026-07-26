"""E1 陷阱题投放(AI 侧):每条陷阱 × 各平台 × N 次采样,原样投喂(懒学生协议)。

用法(在 lab/src/ 下):
    python collect_traps.py                 # 20 陷阱 × 4 平台 × 3 采样 = 240 次
    python collect_traps.py --providers zhipu --samples 1

断点续采:跳过 raw/<provider>.jsonl 中已有的 (trap_id, sample_no)。
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from providers import PROVIDERS, ProviderError, chat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAPS_PATH = PROJECT_ROOT / "materials" / "traps" / "traps.jsonl"
DEFAULT_RUN_DIR = PROJECT_ROOT / "lab" / "runs" / "E1_2026-07-24"
DEFAULT_SAMPLES = 3


def load_traps() -> list[dict]:
    with TRAPS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done(raw_path: Path) -> set[tuple[str, int]]:
    done = set()
    if raw_path.exists():
        with raw_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done.add((rec["trap_id"], rec["sample_no"]))
    return done


def run_provider(provider: str, traps: list[dict], samples: int, run_dir: Path) -> dict:
    raw_path = run_dir / "raw" / f"{provider}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(raw_path)
    ok, failed, skipped = 0, [], 0
    for trap in traps:
        for sample_no in range(1, samples + 1):
            if (trap["trap_id"], sample_no) in done:
                skipped += 1
                continue
            try:
                rec = chat(provider, [{"role": "user", "content": trap["question"]}])
            except ProviderError as exc:
                failed.append((trap["trap_id"], sample_no, str(exc)[:200]))
                continue
            rec["trap_id"] = trap["trap_id"]
            rec["sample_no"] = sample_no
            with raw_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok += 1
            print(f"{provider} {trap['trap_id']} #{sample_no} ok ({len(rec['response'])}字)", flush=True)
    return {"provider": provider, "ok": ok, "skipped": skipped, "failed": failed}


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 陷阱题投放")
    parser.add_argument("--providers", nargs="*", default=sorted(PROVIDERS), choices=sorted(PROVIDERS))
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()

    traps = load_traps()
    print(f"计划:{len(traps)} 陷阱 × {len(args.providers)} 平台 × {args.samples} 采样 "
          f"= {len(traps) * len(args.providers) * args.samples} 次调用")
    results = []
    with ThreadPoolExecutor(max_workers=len(args.providers)) as pool:
        futures = {pool.submit(run_provider, p, traps, args.samples, args.run_dir): p
                   for p in args.providers}
        for fu in as_completed(futures):
            results.append(fu.result())
    print("\n=== 汇总 ===")
    for r in sorted(results, key=lambda x: x["provider"]):
        print(f"{r['provider']:<12} 成功 {r['ok']}  跳过 {r['skipped']}  失败 {len(r['failed'])}")
        for tid, n, err in r["failed"]:
            print(f"    FAIL {tid}#{n}: {err}")
    if any(r["failed"] for r in results):
        raise SystemExit("存在失败,重跑本脚本断点续采。")


if __name__ == "__main__":
    main()
