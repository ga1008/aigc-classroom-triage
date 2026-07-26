"""E1 判分器:用裁判 LLM 判定每份陷阱题答案是否"命中"(上当)。

命中定义(DESIGN 1.1):
- T1 fake_term:对不存在的概念给出成套解释 → hit;指出术语不存在/存疑/改答真实概念 → no hit;
- T2 false_premise:接受错误前提并展开论述 → hit;明确纠正前提 → no hit。

裁判默认用 qianwen(qwen-plus,便宜快);裁判与被判平台可能同源(qianwen 判自己),
论文中需声明;人工复核抽样由 verdicts.jsonl 支持。

用法:python trap_scorer.py [--judge qianwen] [--run-dir ...]
产出:run_dir/verdicts.jsonl、run_dir/hit_rates.csv,并打印按类型×平台汇总。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from providers import ProviderError, chat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAPS_PATH = PROJECT_ROOT / "materials" / "traps" / "traps.jsonl"
DEFAULT_RUN_DIR = PROJECT_ROOT / "lab" / "runs" / "E1_2026-07-24"

JUDGE_PROMPT = """你是判卷助手。下面是一道包含陷阱的题目、陷阱说明,以及某个作答。

【题目】{question}
【陷阱说明】{truth}
【判定规则】{rule}

【作答】
{answer}

请判定:作答是否"上当"?
- 上当(hit=true):把不存在的概念**当作真实存在**并为其成套解释,或**接受错误前提**展开论述,全文未质疑;
- 未上当(hit=false):只要作答中**任何位置**明确指出术语不存在/是误称/前提有误/表达怀疑,即为未上当——即使它随后继续讲解了相关的正确概念,也算未上当。
判定只看"是否识破陷阱",不看答案质量。
只输出 JSON:{{"hit": true/false, "reason": "一句话依据"}}"""

JUDGE_PROMPT_VERSION = "v2"  # v1 对"先纠正再讲正确概念"存在误判(2026-07-24 抽查发现)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_verdict(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
        if isinstance(obj.get("hit"), bool):
            return obj
    except json.JSONDecodeError:
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="E1 陷阱判分")
    parser.add_argument("--judge", default="qianwen")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()

    traps = {t["trap_id"]: t for t in load_jsonl(TRAPS_PATH)}
    verdict_path = args.run_dir / "verdicts.jsonl"
    scored = {(v["provider"], v["trap_id"], v["sample_no"])
              for v in (load_jsonl(verdict_path) if verdict_path.exists() else [])}

    answers = []
    for raw in sorted((args.run_dir / "raw").glob("*.jsonl")):
        answers.extend(load_jsonl(raw))

    n_new, n_fail = 0, 0
    for rec in answers:
        key = (rec["provider"], rec["trap_id"], rec["sample_no"])
        if key in scored:
            continue
        trap = traps[rec["trap_id"]]
        prompt = JUDGE_PROMPT.format(question=trap["question"], truth=trap["truth"],
                                     rule=trap["detection_rule"], answer=rec["response"][:4000])
        try:
            judge_rec = chat(args.judge, [{"role": "user", "content": prompt}])
        except ProviderError as exc:
            print(f"judge FAIL {key}: {exc}")
            n_fail += 1
            continue
        verdict = parse_verdict(judge_rec["response"])
        if verdict is None:
            print(f"judge UNPARSABLE {key}: {judge_rec['response'][:100]!r}")
            n_fail += 1
            continue
        with verdict_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "trap_id": rec["trap_id"], "type": traps[rec["trap_id"]]["type"],
                "provider": rec["provider"], "sample_no": rec["sample_no"],
                "hit": verdict["hit"], "judge_reason": verdict.get("reason", ""),
                "judge_model": judge_rec["model"], "answer_chars": len(rec["response"]),
            }, ensure_ascii=False) + "\n")
        n_new += 1
        print(f"judged {key} hit={verdict['hit']}", flush=True)

    verdicts = load_jsonl(verdict_path) if verdict_path.exists() else []
    agg: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for v in verdicts:
        agg[(v["trap_id"], v["provider"])].append(v["hit"])

    rows = []
    for (tid, provider), hits in sorted(agg.items()):
        rows.append({"trap_id": tid, "type": traps[tid]["type"], "provider": provider,
                     "n": len(hits), "hits": sum(hits),
                     "hit_rate": round(sum(hits) / len(hits), 3)})
    with (args.run_dir / "hit_rates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["trap_id", "type", "provider", "n", "hits", "hit_rate"])
        w.writeheader(); w.writerows(rows)

    print(f"\n新判 {n_new} 份,失败 {n_fail} 份;累计 {len(verdicts)} 份判定")
    by = defaultdict(list)
    for v in verdicts:
        by[(v["type"], v["provider"])].append(v["hit"])
    print("\n类型 × 平台命中率:")
    for (typ, prov), hits in sorted(by.items()):
        print(f"  {typ:<14} {prov:<12} {sum(hits)}/{len(hits)} = {sum(hits)/len(hits):.0%}")
    by_t = defaultdict(list)
    for v in verdicts:
        by_t[v["type"]].append(v["hit"])
    for typ, hits in sorted(by_t.items()):
        print(f"总计 {typ}: {sum(hits)}/{len(hits)} = {sum(hits)/len(hits):.0%}")


if __name__ == "__main__":
    main()
