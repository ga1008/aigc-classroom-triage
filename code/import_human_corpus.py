"""一次性 ETL:把 lanshare 导出的学生作答匿名化后写入 materials/human_corpus/。

输入:%TEMP%/lanshare_answers_raw.json(含姓名学号,处理完必须删除)
输出:materials/human_corpus/human_Q<id>_<nn>.txt(匿名答案正文)
     materials/prompts/questions_v2.jsonl(6 道真实题目,Q07-Q12)
     lab/runs/E0_2026-07-23/human_anon_map.csv(pseudo_id -> student_pk_id,无姓名)

匿名化规则:
- 文件名只用流水号;映射表不含姓名;
- 答案正文中:≥9 位连续数字(学号/手机号)替换为 <ID>;全部已知学生姓名替换为"某同学"。
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = Path(os.environ["TEMP"]) / "lanshare_answers_raw.json"
HUMAN_DIR = PROJECT_ROOT / "materials" / "human_corpus"
QUESTIONS_V2 = PROJECT_ROOT / "materials" / "prompts" / "questions_v2.jsonl"
ANON_MAP = PROJECT_ROOT / "lab" / "runs" / "E0_2026-07-23" / "human_anon_map.csv"

MIN_ANSWER_CHARS = 200

# 题组识别前缀 -> (question_id, 简称)
GROUPS = {
    "### 现实延伸:校园快递与网络路由": ("Q07", "路由与校园快递类比"),
    "### 静态路由、默认路由与故障恢复": ("Q08", "静态路由与故障恢复"),
    "### 现实延伸:导航、电梯与校门登记": ("Q09", "RIP/OSPF 生活类比"),
    "### 现实延伸:服务窗口、明信片、资料室和门禁": ("Q10", "TCP/UDP 生活类比"),
    "### WLAN 与现实生活思考": ("Q11", "WLAN 与现实生活"),
    "### 个人综合复盘": ("Q12", "综合实验个人复盘"),
}


def _norm(s: str) -> str:
    return s.replace(" ", "").replace("：", ":")  # 全角冒号→半角


def match_group(question: str) -> tuple[str, str] | None:
    normalized = _norm(question)
    for prefix, meta in GROUPS.items():
        if normalized.startswith(_norm(prefix)):
            return meta
    return None


def anonymize(text: str, names: set[str]) -> str:
    text = re.sub(r"\d{9,}", "<ID>", text)
    for name in sorted(names, key=len, reverse=True):
        if len(name) >= 2:
            text = text.replace(name, "某同学")
    return text


def main() -> None:
    rows = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    names = {r["student_name"].strip() for r in rows if r.get("student_name")}
    HUMAN_DIR.mkdir(parents=True, exist_ok=True)
    ANON_MAP.parent.mkdir(parents=True, exist_ok=True)

    question_texts: dict[str, str] = {}
    counters: dict[str, int] = {}
    map_rows, dropped = [], 0

    for r in rows:
        meta = match_group(r["question"])
        if meta is None:
            continue
        qid, _ = meta
        answer = (r.get("answer") or "").strip()
        if len(answer) < MIN_ANSWER_CHARS:
            dropped += 1
            continue
        question_texts.setdefault(qid, r["question"])
        counters[qid] = counters.get(qid, 0) + 1
        seq = counters[qid]
        out = HUMAN_DIR / f"human_{qid}_{seq:03d}.txt"
        out.write_text(anonymize(answer, names), encoding="utf-8")
        map_rows.append({"sample_id": out.stem, "student_pk_id": r["student_pk_id"],
                         "assignment_id": r["assignment_id"]})

    with ANON_MAP.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "student_pk_id", "assignment_id"])
        writer.writeheader()
        writer.writerows(map_rows)

    with QUESTIONS_V2.open("w", encoding="utf-8") as f:
        for _, (qid, short) in GROUPS.items():
            if qid not in question_texts:
                continue
            f.write(json.dumps({
                "question_id": qid, "type": "short", "length_req": "自由作答(实际200-3000字)",
                "course": "计算机网络实验", "genre": "开放简答(真实作业题)", "short_name": short,
                "text": question_texts[qid],
            }, ensure_ascii=False) + "\n")

    print("入库:", counters, "丢弃(<200字):", dropped)
    print("匿名映射:", ANON_MAP)
    print("处理完成后请删除原始文件:", RAW_PATH)


if __name__ == "__main__":
    main()
