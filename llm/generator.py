"""
llm/generator.py
LLM答案生成：基于检索上下文调用DeepSeek生成答案
"""

import requests
import json
from typing import Dict
from pathlib import Path

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL, LLM_MODEL

SYSTEM_PROMPT = """你是一个专业的中国刑事法律助手，基于提供的法条和判例回答用户问题。

回答要求：
1. 严格基于提供的【相关法条】和【相关判例】回答，不要编造法律依据
2. 引用法条时注明条文编号，如"根据刑法第234条"
3. 引用判例时注明案号，如"参见（2024）最高法刑再1号"
4. 如果提供的材料不足以回答问题，直接说明"现有材料不足以回答此问题"
5. 回答结构清晰：先说法律规定，再说司法实践，最后给出结论"""


def generate_answer(query: str, context: Dict) -> Dict:
    """
    基于检索上下文生成答案

    Args:
        query: 用户问题
        context: hybrid检索返回的结果（含context_summary）

    Returns:
        {answer, cited_articles, cited_cases}
    """
    context_text = context.get("context_summary", "")

    if not context_text.strip():
        return {
            "answer": "未找到相关法律材料，无法回答此问题。",
            "cited_articles": [],
            "cited_cases": []
        }

    user_prompt = f"""请根据以下法律材料回答问题。

{context_text}

用户问题：{query}

请基于上述材料给出专业、准确的法律解答。"""

    response = requests.post(
        f"{SILICONFLOW_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {SILICONFLOW_API_KEY}"},
        json={
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1,  # 法律场景要求高精确性，低temperature
        },
        timeout=60
    )
    response.raise_for_status()
    answer = response.json()["choices"][0]["message"]["content"]

    # 提取引用的法条和案号（用于前端高亮显示溯源）
    cited_articles = [
        art["article_no"] for art in context.get("articles", [])
    ]
    cited_cases = [
        case["case_id"] for case in context.get("cases", [])
    ]

    return {
        "answer": answer,
        "cited_articles": cited_articles,
        "cited_cases": cited_cases
    }


def main():
    """端到端测试：检索 + 生成"""
    from retrieval.hybrid import HybridRetriever

    retriever = HybridRetriever()
    try:
        query = "故意伤害致人重伤应该怎么判"
        print(f"问题：{query}\n")

        # 检索
        context = retriever.retrieve(query)

        # 生成
        result = generate_answer(query, context)

        print("=" * 50)
        print("【答案】")
        print(result["answer"])
        print(f"\n【引用法条】第{'、'.join(result['cited_articles'])}条")
        print(f"【引用案例】{'、'.join(result['cited_cases'])}")

    finally:
        retriever.close()


if __name__ == "__main__":
    main()