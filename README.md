# Class-Level Reference Fingerprinting for Triaging AI-Generated Homework

Reproducibility package for the manuscript *"Class-level reference fingerprinting for triaging
AI-generated homework in higher education: an empirical study with adversarial evaluation"*
(Zhang & Wei, under review at *Education and Information Technologies*).

面向高校作业 AI 代写分流的班级级参考指纹——论文复现包(数据已脱敏)。

## What is in here

| Path | Contents |
|---|---|
| `code/` | All experiment scripts (corpus collection, trap scoring, stylometric features, class fingerprint, fusion, adversarial evaluation, figures). Python 3.10+, CPU-only. |
| `materials/human_corpus/` | 519 authentic student answers to six computer-networking questions, **irreversibly anonymised** (student IDs and all digit sequences >= 9 chars replaced by placeholders; all known student names replaced by a neutral token). |
| `materials/ai_corpus/` | 288 LLM answers to the same questions (4 Chinese platforms x 6 samples, default temperature, verbatim question prompt). |
| `materials/hybrid_corpus/` | 102 adversarial texts (30 colloquial paraphrases + 72 prompt-style-attack generations). |
| `materials/prompts/`, `materials/traps/` | Question bank, generation protocol, and the 20-item trap bank with adjudication rules. |
| `runs/` | Raw API responses (with model IDs and sampling parameters), judge verdicts, extracted features, all metric tables, and cached embeddings (Zhipu embedding-3, 2048-d) so every analysis reruns without any API spend. |
| `figures/` | Camera-ready figures (EN/ZH) and the CSV data behind each one. |

## Reproducing the analyses

```bash
pip install -r requirements.txt
cd code
python eval_e2.py            # stylometric evaluation (Table: eval_metrics, Fig. 1)
python class_fingerprint.py  # E3 main experiment (Table 2, Figs. 2-3)
python eval_e4.py            # fusion + triage (Fig. 4)
python eval_e5.py            # adversarial decay (Table 3)
python make_figures.py       # regenerate all figures (EN + ZH)
```

Analyses run from the cached embeddings and archived corpora; no API keys are needed.
Regenerating corpora from scratch (`collect_ai_corpus.py`, `collect_traps.py`,
`make_hybrid_corpus.py`) requires an `.env` file with the four platform keys
(`DEEPSEEK_API_KEY`, `ARK_API_KEY`, `QIANWEN_API_KEY`, `ZHIPU_API_KEY`); point
`AIGC_ENV_FILE` at it. Total original API cost was under CNY 20.

## Privacy

The human corpus derives from historical coursework collected on the authors'
institutional learning platform and was anonymised before leaving the institution.
The sample-to-database mapping is kept offline and is not part of this package.
The institution imposes no review requirements on research use of de-identified
coursework data. Please do not attempt re-identification.

## License

Code: MIT (see `LICENSE`). Corpus and derived data: released for non-commercial
research use with attribution (CC BY-NC 4.0).
