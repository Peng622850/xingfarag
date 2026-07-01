"""
eval/judge.py
LLM-as-Judge评估：构造测试集 -> 系统生成答案 -> LLM打分 -> 输出指标
"""

import json
import time
import requests
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL, LLM_MODEL
from retrieval.hybrid import HybridRetriever
from llm.generator import generate_answer


# ===== 测试集：覆盖不同查询类型 =====
TEST_CASES = [
    {
        "id": "Q01",
        "query": "故意伤害致人重伤应该判几年",
        "type": "量刑查询",
        "expected_articles": ["234"],  # 期望召回的核心法条
    },
    {
        "id": "Q02",
        "query": "什么情况下构成故意杀人罪",
        "type": "罪名认定",
        "expected_articles": ["232"],
    },
    {
        "id": "Q03",
        "query": "数罪并罚是什么意思，怎么计算刑期",
        "type": "法律概念",
        "expected_articles": ["69"],
    },
    {
        "id": "Q04",
        "query": "合同诈骗罪的构成要件是什么",
        "type": "罪名认定",
        "expected_articles": ["224"],
    },
    {
        "id": "Q05",
        "query": "走私普通货物罪一般怎么判",
        "type": "量刑查询",
        "expected_articles": ["153"],
    },
    {
        "id": "Q06",
        "query": "共同犯罪中主犯和从犯怎么区分",
        "type": "法律概念",
        "expected_articles": ["25", "26", "27"],
    },
    {
        "id": "Q07",
        "query": "集资诈骗罪和普通诈骗罪有什么区别",
        "type": "罪名辨析",
        "expected_articles": ["192", "266"],
    },
    {
        "id": "Q08",
        "query": "累犯的认定条件是什么，对量刑有什么影响",
        "type": "法律概念",
        "expected_articles": ["65"],
    },
    {
        "id": "Q09",
        "query": "制造毒品罪的量刑幅度是多少",
        "type": "量刑查询",
        "expected_articles": ["347"],
    },
    {
        "id": "Q10",
        "query": "犯罪未遂和犯罪既遂在量刑上有什么不同",
        "type": "法律概念",
        "expected_articles": ["23"],
    },
]

JUDGE_PROMPT = """你是一个法律问答质量评估专家。请对以下法律问答进行评分。

用户问题：{query}

系统回答：{answer}

引用法条：第{cited_articles}条
引用案例：{cited_cases}

请从以下4个维度打分（每项0-10分）：
1. 准确性：法律依据是否正确，条文引用是否准确
2. 完整性：是否完整回答了用户问题，有无遗漏关键信息
3. 可溯源性：是否有具体法条和案号支撑，而非空泛陈述
4. 实用性：回答对用户是否有实际参考价值

只返回JSON，不要其他文字：
{{
  "accuracy": 分数,
  "completeness": 分数,
  "traceability": 分数,
  "practicality": 分数,
  "total": 四项平均分,
  "comment": "一句话点评"
}}"""


@dataclass
class EvalResult:
    query_id: str
    query: str
    query_type: str
    answer: str
    cited_articles: List[str]
    cited_cases: List[str]
    article_hit_rate: float   # 期望法条的召回率
    accuracy: float
    completeness: float
    traceability: float
    practicality: float
    total_score: float
    comment: str
    latency_ms: int


def judge_answer(query: str, answer: str, cited_articles: List[str], cited_cases: List[str]) -> dict:
    """调用LLM对答案打分"""
    prompt = JUDGE_PROMPT.format(
        query=query,
        answer=answer,
        cited_articles="、".join(cited_articles) if cited_articles else "无",
        cited_cases="、".join(cited_cases) if cited_cases else "无"
    )

    response = requests.post(
        f"{SILICONFLOW_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {SILICONFLOW_API_KEY}"},
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        },
        timeout=60
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    content = content.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {
            "accuracy": 0, "completeness": 0,
            "traceability": 0, "practicality": 0,
            "total": 0, "comment": "评分解析失败"
        }


def compute_article_hit_rate(cited: List[str], expected: List[str]) -> float:
    """计算期望法条的召回率"""
    if not expected:
        return 1.0
    hits = sum(1 for e in expected if e in cited)
    return hits / len(expected)


def run_eval() -> List[EvalResult]:
    """运行完整评估"""
    print("初始化检索器...")
    retriever = HybridRetriever()
    results = []

    try:
        for tc in TEST_CASES:
            print(f"\n[{tc['id']}] {tc['query']}")

            start = int(time.time() * 1000)

            # 检索 + 生成
            context = retriever.retrieve(tc["query"])
            gen_result = generate_answer(tc["query"], context)

            latency = int(time.time() * 1000) - start

            # LLM打分
            scores = judge_answer(
                tc["query"],
                gen_result["answer"],
                gen_result["cited_articles"],
                gen_result["cited_cases"]
            )

            # 法条召回率
            hit_rate = compute_article_hit_rate(
                gen_result["cited_articles"],
                tc.get("expected_articles", [])
            )

            result = EvalResult(
                query_id=tc["id"],
                query=tc["query"],
                query_type=tc["type"],
                answer=gen_result["answer"],
                cited_articles=gen_result["cited_articles"],
                cited_cases=gen_result["cited_cases"],
                article_hit_rate=hit_rate,
                accuracy=scores.get("accuracy", 0),
                completeness=scores.get("completeness", 0),
                traceability=scores.get("traceability", 0),
                practicality=scores.get("practicality", 0),
                total_score=scores.get("total", 0),
                comment=scores.get("comment", ""),
                latency_ms=latency
            )
            results.append(result)

            print(f"  总分: {result.total_score:.1f}/10 | 法条召回率: {hit_rate:.0%} | 耗时: {latency}ms")
            print(f"  点评: {result.comment}")

    finally:
        retriever.close()

    return results


def print_summary(results: List[EvalResult]):
    """打印汇总指标"""
    print("\n" + "=" * 60)
    print("评估汇总")
    print("=" * 60)

    avg_total = sum(r.total_score for r in results) / len(results)
    avg_accuracy = sum(r.accuracy for r in results) / len(results)
    avg_completeness = sum(r.completeness for r in results) / len(results)
    avg_traceability = sum(r.traceability for r in results) / len(results)
    avg_practicality = sum(r.practicality for r in results) / len(results)
    avg_hit_rate = sum(r.article_hit_rate for r in results) / len(results)
    avg_latency = sum(r.latency_ms for r in results) / len(results)

    print(f"测试问题数：{len(results)}")
    print(f"平均总分：{avg_total:.2f}/10")
    print(f"  - 准确性：{avg_accuracy:.2f}/10")
    print(f"  - 完整性：{avg_completeness:.2f}/10")
    print(f"  - 可溯源性：{avg_traceability:.2f}/10")
    print(f"  - 实用性：{avg_practicality:.2f}/10")
    print(f"法条召回率：{avg_hit_rate:.1%}")
    print(f"平均响应时间：{avg_latency:.0f}ms")

    # 按类型分组
    print("\n按查询类型分组：")
    type_groups = {}
    for r in results:
        type_groups.setdefault(r.query_type, []).append(r.total_score)
    for qtype, scores in type_groups.items():
        print(f"  {qtype}：{sum(scores)/len(scores):.2f}/10 ({len(scores)}题)")

    # 保存结果
    output_path = Path(__file__).parent / "eval_results.json"
    output_path.write_text(
        json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"\n详细结果已保存至: {output_path}")


def main():
    results = run_eval()
    print_summary(results)


if __name__ == "__main__":
    main()