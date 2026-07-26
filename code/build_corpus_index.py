"""扫描 materials/ 三个语料目录,生成统一索引 materials/corpus_index.csv。

字段(见 materials/README.md):sample_id, question_id, label, length_chars,
source, source_model, path。可重复运行,每次全量重建。

文件名约定:<label>_<question_id>_<序号>.txt(human/hybrid)
           ai_<question_id>_<provider>_<序号>.txt(ai)
source_model:ai 语料从 lab/runs/*/raw/<provider>.jsonl 反查;人类语料留空。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATERIALS = PROJECT_ROOT / "materials"
RUNS_DIR = PROJECT_ROOT / "lab" / "runs"
INDEX_PATH = MATERIALS / "corpus_index.csv"

LABEL_DIRS = {
    "human": MATERIALS / "human_corpus",
    "ai": MATERIALS / "ai_corpus",
    "ai_paraphrased": MATERIALS / "hybrid_corpus",
}


def load_model_lookup() -> dict[tuple[str, str, int], str]:
    """(provider, question_id, sample_no) -> model,从全部 runs 的 raw JSONL 汇总。"""
    lookup: dict[tuple[str, str, int], str] = {}
    for raw_path in RUNS_DIR.glob("*/raw/*.jsonl"):
        with raw_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (rec["provider"], rec["question_id"], rec["sample_no"])
                lookup[key] = rec.get("model", "")
    return lookup


def parse_ai_filename(stem: str) -> tuple[str, str, int] | None:
    """ai_Q01_zhipu_01 -> (Q01, zhipu, 1);不合约定返回 None。"""
    parts = stem.split("_")
    if len(parts) != 4 or parts[0] != "ai":
        return None
    return parts[1], parts[2], int(parts[3])


def build_rows() -> list[dict[str, str | int]]:
    model_lookup = load_model_lookup()
    rows: list[dict[str, str | int]] = []
    for label, folder in LABEL_DIRS.items():
        for txt in sorted(folder.glob("*.txt")):
            text = txt.read_text(encoding="utf-8")
            question_id, source, source_model = "", "", ""
            if label == "ai":
                parsed = parse_ai_filename(txt.stem)
                if parsed:
                    question_id, source, sample_no = parsed
                    source_model = model_lookup.get((source, question_id, sample_no), "")
            else:
                parts = txt.stem.split("_")
                if len(parts) >= 2:
                    question_id = parts[1]
                source = "student_anonymized" if label == "human" else "paraphrase"
            rows.append({
                "sample_id": txt.stem,
                "question_id": question_id,
                "label": label,
                "length_chars": len(text),
                "source": source,
                "source_model": source_model,
                "path": txt.relative_to(PROJECT_ROOT).as_posix(),
            })
    return rows


def main() -> None:
    rows = build_rows()
    fieldnames = ["sample_id", "question_id", "label", "length_chars",
                  "source", "source_model", "path"]
    with INDEX_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    by_label: dict[str, int] = {}
    for r in rows:
        by_label[str(r["label"])] = by_label.get(str(r["label"]), 0) + 1
    print(f"索引已写入 {INDEX_PATH}(共 {len(rows)} 条):{by_label}")


if __name__ == "__main__":
    main()
