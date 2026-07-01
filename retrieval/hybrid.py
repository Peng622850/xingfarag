"""
retrieval/hybrid.py
双路融合检索：向量检索 + Graph RAG -> 统一上下文
"""

from typing import Dict, List
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from retrieval.vector_retriever import VectorRetriever
from retrieval.graph_retriever import GraphRetriever


class HybridRetriever:
    def __init__(self):
        self.vector = VectorRetriever()
        self.graph = GraphRetriever()

    def retrieve(self, query: str) -> Dict:
        """
        双路检索主入口：
        1. 向量检索找相似案件和相关法条（语义层）
        2. 用向量结果的法条编号做图谱多跳扩展（结构层）
        3. 融合去重，返回统一上下文
        """

        # ===== 第一路：向量检索 =====
        vec_cases = self.vector.search_cases(query, top_k=3)
        vec_articles = self.vector.search_articles(query, top_k=3)

        # ===== 第二路：图谱检索 =====
        # 用向量找到的法条编号作为图谱入口
        seed_article_nos = [r["article_no"] for r in vec_articles]
        graph_result = self.graph.expand_from_articles(seed_article_nos)

        # 用向量找到的案件ID做图谱扩展
        seed_case_ids = [r["case_id"] for r in vec_cases]
        # case_id在向量库里用的是文件名(case_XXXX)，需要从metadata里取真实案号
        real_case_ids = [
            r["metadata"]["case_id"] for r in vec_cases
            if r["metadata"].get("case_id")
        ]
        case_graph_result = self.graph.expand_from_cases(real_case_ids)

        # ===== 融合去重 =====
        # 合并所有法条，按编号去重
        all_articles = {}
        for art in vec_articles:
            no = art["article_no"]
            all_articles[no] = {
                "article_no": no,
                "article_text": art["article_text"],
                "source": "vector",
                "score": art["score"]
            }
        for art in graph_result.get("articles", []):
            no = art["article_no"]
            if no not in all_articles:
                all_articles[no] = {
                    "article_no": no,
                    "article_text": art.get("article_text", ""),
                    "source": "graph",
                    "score": 0.0
                }
            # 补充图谱扩展出的引用法条
            for ref in art.get("referenced_articles", []):
                ref_no = ref.get("no")
                if ref_no and ref_no not in all_articles:
                    all_articles[ref_no] = {
                        "article_no": ref_no,
                        "article_text": ref.get("text", ""),
                        "source": "graph_ref",
                        "score": 0.0
                    }

        # 合并所有案件，按案号去重
        all_cases = {}
        for case in vec_cases:
            cid = case["metadata"].get("case_id", case["case_id"])
            all_cases[cid] = {
                "case_id": cid,
                "judgment_summary": case["metadata"].get("judgment_summary", ""),
                "charges": case["metadata"].get("charges", ""),
                "source": "vector",
                "score": case["score"]
            }
        for case in graph_result.get("related_cases", []):
            cid = case["case_id"]
            if cid not in all_cases:
                all_cases[cid] = {
                    "case_id": cid,
                    "judgment_summary": case.get("judgment_summary", ""),
                    "charges": "",
                    "source": "graph",
                    "score": 0.0
                }

        return {
            "query": query,
            "articles": list(all_articles.values()),
            "cases": list(all_cases.values()),
            "related_charges": graph_result.get("related_charges", []),
            # 用于LLM生成的结构化摘要
            "context_summary": _build_context_summary(
                list(all_articles.values()),
                list(all_cases.values()),
                graph_result.get("related_charges", [])
            )
        }

    def close(self):
        self.vector.model = None
        self.graph.close()


def _build_context_summary(articles: List[Dict], cases: List[Dict], charges: List[str]) -> str:
    """把检索结果整理成给LLM的结构化文本"""
    parts = []

    if articles:
        parts.append("【相关法条】")
        for art in articles[:5]:  # 最多5条法条
            text = art.get("article_text", "")[:200]
            parts.append(f"第{art['article_no']}条：{text}")

    if charges:
        parts.append(f"\n【涉及罪名】{', '.join(charges)}")

    if cases:
        parts.append("\n【相关判例】")
        for case in cases[:3]:  # 最多3个案例
            summary = case.get("judgment_summary", "")[:150]
            parts.append(f"案号 {case['case_id']}：{summary}")

    return "\n".join(parts)


def main():
    """测试双路融合检索"""
    retriever = HybridRetriever()
    try:
        query = "故意伤害致人重伤应该怎么判"
        print(f"查询：{query}\n")
        result = retriever.retrieve(query)

        print(f"召回法条数：{len(result['articles'])}")
        print(f"召回案件数：{len(result['cases'])}")
        print(f"涉及罪名：{result['related_charges']}")
        print(f"\n--- 生成给LLM的上下文 ---")
        print(result["context_summary"])

    finally:
        retriever.close()


if __name__ == "__main__":
    main()