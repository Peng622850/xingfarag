"""
retrieval/graph_retriever.py
Graph RAG检索：Neo4j多跳遍历
策略：向量检索定位入口节点 -> 图谱多跳扩展 -> 召回关联子图
"""

from typing import List, Dict
from neo4j import GraphDatabase
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
    MAX_HOP, TOP_K_GRAPH
)


class GraphRetriever:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)
        )

    def close(self):
        self.driver.close()

    # ===== 1. 从法条出发做多跳遍历 =====

    def expand_from_articles(self, article_nos: List[str]) -> Dict:
        """
        给定法条编号列表，做多跳遍历：
        - 找该法条引用的其他法条（REFERENCES，最多MAX_HOP跳）
        - 找引用该法条的案件（CITES的反向）
        - 找这些案件涉及的罪名
        """
        with self.driver.session() as session:

            # 1a. 法条互引扩展（REFERENCES边，多跳）
            result = session.run(
                """
                MATCH (a:Article)
                WHERE a.article_no IN $article_nos
                OPTIONAL MATCH (a)-[:REFERENCES*1..2]->(ref:Article)
                RETURN a.article_no AS source,
                       a.article_text AS source_text,
                       a.chapter AS chapter,
                       collect(DISTINCT {no: ref.article_no, text: ref.article_text}) AS referenced_articles
                """,
                article_nos=article_nos
            )
            articles_data = []
            for record in result:
                articles_data.append({
                    "article_no": record["source"],
                    "article_text": record["source_text"],
                    "chapter": record["chapter"],
                    "referenced_articles": [
                        r for r in record["referenced_articles"]
                        if r["no"] is not None
                    ]
                })

            # 1b. 找引用这些法条的案件
            result = session.run(
                """
                MATCH (c:Case)-[:CITES]->(a:Article)
                WHERE a.article_no IN $article_nos
                RETURN c.case_id AS case_id,
                       c.court AS court,
                       c.trial_level AS trial_level,
                       c.judgment_summary AS judgment_summary,
                       collect(DISTINCT a.article_no) AS cited_articles
                LIMIT $limit
                """,
                article_nos=article_nos,
                limit=TOP_K_GRAPH
            )
            related_cases = []
            for record in result:
                related_cases.append({
                    "case_id": record["case_id"],
                    "court": record["court"],
                    "trial_level": record["trial_level"],
                    "judgment_summary": record["judgment_summary"],
                    "cited_articles": record["cited_articles"]
                })

            # 1c. 找这些案件构成的罪名
            result = session.run(
                """
                MATCH (c:Case)-[:CITES]->(a:Article)
                WHERE a.article_no IN $article_nos
                MATCH (c)-[:CONSTITUTES]->(ch:Charge)
                RETURN collect(DISTINCT ch.charge_name) AS charges
                """,
                article_nos=article_nos
            )
            charges = []
            for record in result:
                charges = record["charges"]

        return {
            "articles": articles_data,
            "related_cases": related_cases,
            "related_charges": charges
        }

    # ===== 2. 从案件出发做多跳遍历 =====

    def expand_from_cases(self, case_ids: List[str]) -> Dict:
        """
        给定案件ID列表，做多跳遍历：
        - 找案件引用的法条
        - 找这些法条又引用了哪些法条（REFERENCES）
        - 找涉及的被告人和罪名
        """
        with self.driver.session() as session:

            # 2a. 案件直接引用的法条
            result = session.run(
                """
                MATCH (c:Case)-[:CITES]->(a:Article)
                WHERE c.case_id IN $case_ids
                OPTIONAL MATCH (a)-[:REFERENCES]->(ref:Article)
                RETURN c.case_id AS case_id,
                       c.judgment_summary AS judgment_summary,
                       collect(DISTINCT {no: a.article_no, text: a.article_text}) AS cited_articles,
                       collect(DISTINCT {no: ref.article_no, text: ref.article_text}) AS ref_articles
                """,
                case_ids=case_ids
            )
            cases_data = []
            for record in result:
                cases_data.append({
                    "case_id": record["case_id"],
                    "judgment_summary": record["judgment_summary"],
                    "cited_articles": [
                        a for a in record["cited_articles"] if a["no"] is not None
                    ],
                    "referenced_articles": [
                        a for a in record["ref_articles"] if a["no"] is not None
                    ]
                })

            # 2b. 涉及的被告人
            result = session.run(
                """
                MATCH (c:Case)-[:INVOLVES]->(p:Person)
                WHERE c.case_id IN $case_ids
                RETURN c.case_id AS case_id,
                       collect(p.name) AS persons
                """,
                case_ids=case_ids
            )
            persons_by_case = {}
            for record in result:
                persons_by_case[record["case_id"]] = record["persons"]

            # 2c. 构成的罪名
            result = session.run(
                """
                MATCH (c:Case)-[:CONSTITUTES]->(ch:Charge)
                WHERE c.case_id IN $case_ids
                RETURN c.case_id AS case_id,
                       collect(ch.charge_name) AS charges
                """,
                case_ids=case_ids
            )
            charges_by_case = {}
            for record in result:
                charges_by_case[record["case_id"]] = record["charges"]

        # 合并数据
        for case in cases_data:
            cid = case["case_id"]
            case["persons"] = persons_by_case.get(cid, [])
            case["charges"] = charges_by_case.get(cid, [])

        return {"cases": cases_data}

    # ===== 3. 罪名查询：从罪名出发找相关案件和法条 =====

    def search_by_charge(self, charge_name: str) -> Dict:
        """
        给定罪名，找所有相关案件和常用法条
        用于"XX罪一般怎么判"这类查询
        """
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (c:Case)-[:CONSTITUTES]->(ch:Charge {charge_name: $charge_name})
                OPTIONAL MATCH (c)-[:CITES]->(a:Article)
                RETURN c.case_id AS case_id,
                       c.court AS court,
                       c.judgment_summary AS judgment_summary,
                       collect(DISTINCT a.article_no) AS articles
                LIMIT $limit
                """,
                charge_name=charge_name,
                limit=TOP_K_GRAPH
            )
            cases = []
            all_articles = set()
            for record in result:
                cases.append({
                    "case_id": record["case_id"],
                    "court": record["court"],
                    "judgment_summary": record["judgment_summary"],
                    "articles": record["articles"]
                })
                all_articles.update(record["articles"])

        return {
            "charge": charge_name,
            "cases": cases,
            "common_articles": list(all_articles)
        }


def main():
    """测试图谱检索"""
    retriever = GraphRetriever()
    try:
        print("--- 测试1：从法条234出发做多跳遍历 ---")
        result = retriever.expand_from_articles(["234"])
        print(f"  找到 {len(result['articles'])} 条相关法条")
        print(f"  找到 {len(result['related_cases'])} 个相关案件")
        print(f"  涉及罪名: {result['related_charges']}")

        if result['articles'] and result['articles'][0]['referenced_articles']:
            print(f"  第234条引用的法条: {result['articles'][0]['referenced_articles']}")

        print("\n--- 测试2：从罪名出发查询 ---")
        result = retriever.search_by_charge("故意伤害罪")
        print(f"  故意伤害罪相关案件数: {len(result['cases'])}")
        print(f"  常用法条: {result['common_articles']}")
        for c in result['cases'][:2]:
            print(f"  案号: {c['case_id']} | {c['judgment_summary'][:50]}")

    finally:
        retriever.close()


if __name__ == "__main__":
    main()