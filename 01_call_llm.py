"""
OpenAI Chat Completions 入门：加载 .env 中的 API Key，对比不同 temperature 的输出。
需安装：pip install openai python-dotenv
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

# 从项目根目录或当前目录加载 .env（可将本文件复制到含 .env 的目录运行）
load_dotenv()

# 兼容 OPENAI_API_KEY；若使用第三方兼容端点可设置 OPENAI_BASE_URL
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("请在 .env 中设置 OPENAI_API_KEY")

base_url = os.getenv("OPENAI_BASE_URL")  # 可选，如 https://api.openai.com/v1
client_kwargs = {"api_key": api_key}
if base_url:
    client_kwargs["base_url"] = base_url

client = OpenAI(**client_kwargs)

# 默认使用智谱 AI GLM-4-Flash；可在 .env 中切换为其他模型
MODEL = os.getenv("OPENAI_MODEL", "glm-4-flash")

SYSTEM_PROMPT = "你是一个简洁的中翻英助手，每次直接输出输入的中文所对应的英文。"


def chat_once(temperature: float, user_text: str) -> str:
    """单次 Chat Completions 调用，返回助手回复文本。"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        temperature=temperature,
        top_p=1.0,
    )
    return (resp.choices[0].message.content or "").strip()


def main() -> None:
    question = "用一句话描述什么是大语言模型。"
    print("问题:", question)
    print("模型:", MODEL)
    print()

    # 低温度：分布更尖锐，输出更稳定、更「像标准答案」
    low = chat_once(0.2, question)
    print("[temperature=0.2]")
    print(low)
    print()

    # 高温度：更随机，同一问题多次运行可能差异更大
    # 注意：智谱 AI 的 temperature 范围为 0~1，OpenAI 为 0~2
    high = chat_once(0.95, question)
    print("[temperature=0.95]")
    print(high)


if __name__ == "__main__":
    main()
