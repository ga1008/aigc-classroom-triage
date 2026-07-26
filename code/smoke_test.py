"""五平台连通性自检:每平台一次极小调用,验证密钥、base_url 与模型名可用。

用法: python smoke_test.py
"""

from __future__ import annotations

from providers import PROVIDERS, ProviderError, chat, resolve_model

PROBE_MESSAGES = [{"role": "user", "content": "请只回答一个数字:1+1等于几?"}]


def main() -> None:
    failures = []
    for provider in PROVIDERS:
        try:
            record = chat(provider, PROBE_MESSAGES, max_tokens=16)
            print(f"[OK]   {provider:<12} model={record['model']}  "
                  f"reply={record['response']!r}  latency={record['latency_s']}s")
        except ProviderError as exc:
            failures.append(provider)
            try:
                model = resolve_model(provider)
            except ProviderError:
                model = "<未配置>"
            print(f"[FAIL] {provider:<12} model={model}  error={exc}")
    if failures:
        raise SystemExit(f"失败平台: {failures}")
    print("五平台全部连通。")


if __name__ == "__main__":
    main()
