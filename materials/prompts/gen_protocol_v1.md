# AI 语料生成协议 v1(2026-07-23)

> 版本化文件:改动即另存 v2,不覆盖本文件。

## 目的

模拟"学生把题目原样投喂大模型后直接提交"的行为,为 E0 采集 `label=ai` 语料。

## 协议

1. **无 system prompt**:学生直接粘贴题目,不会精心设计角色设定;
2. **user 消息 = 题目原文**(见 `questions_v1.jsonl` 的 `text` 字段),一字不改;
3. **温度取平台默认**:请求中不传 `temperature` 参数,记录为 `null`;
4. **单轮对话**:不追问、不改写——这正是本项目针对的"零思考复制粘贴"场景;
5. 每题 × 5 平台 × 6 次独立采样(新会话,无上下文);
6. 原始响应完整落盘 `lab/runs/E0_<日期>/raw/<provider>.jsonl`,正文另存 `materials/ai_corpus/ai_<qid>_<provider>_<nn>.txt`。

## 平台与模型

| provider | 模型来源 |
|---|---|
| deepseek | `.env` 的 `DEEPSEEK_MODEL_STANDARD` |
| siliconflow | `.env` 的 `SILICONFLOW_MODEL_STANDARD`(注意:当前为 Pro/deepseek-ai/DeepSeek-V3,与 deepseek 平台同源不同版,记录中已注明) |
| volcengine | `.env` 的 `VOLCENGINE_MODEL_STANDARD` |
| qianwen | 代码默认 `qwen-plus` |
| zhipu | 代码默认见 `lab/src/providers.py` |

## 已知偏差与声明

- 真实学生可能用 App 端(带各家隐藏 system prompt),与裸 API 输出有差异;此偏差在论文局限性一节声明;
- `finish_reason != "stop"`(截断)的样本标记后人工决定是否重采。
