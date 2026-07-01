"""
graph/builder.py
图谱构建：读取processed目录下的json，写入Neo4j

节点：Case, Article, Charge, Person, Statute, Penalty
边：CITES, CONSTITUTES, INVOLVES, REFERENCES, BELONGS_TO, RESULTS_IN
"""

import json
from pathlib import Path
from neo4j import GraphDatabase

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
    DATA_PROCESSED_DIR
)


class GraphBuilder:
    def __init__(self):
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    def close(self):
        self.driver.close()

    def clear_all(self):
        """清空图谱，重建前先清空避免重复数据"""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        print("图谱已清空")

    def create_constraints(self):
        """创建唯一性约束，防止重复节点"""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Case) REQUIRE c.case_id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (a:Article) REQUIRE a.article_no IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (ch:Charge) REQUIRE ch.charge_name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Statute) REQUIRE s.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Penalty) REQUIRE p.penalty_type IS UNIQUE",
        ]
        with self.driver.session() as session:
            for c in constraints:
                session.run(c)
        print("唯一性约束创建完成")

    # ===== 写入刑法条文 =====

    def build_articles(self, articles_json_path: Path):
        """写入Article节点、Statute节点、BELONGS_TO边、REFERENCES边"""
        articles = json.loads(articles_json_path.read_text(encoding="utf-8"))
        print(f"写入 {len(articles)} 条法条...")

        with self.driver.session() as session:
            # 创建唯一Statute节点
            session.run(
                "MERGE (s:Statute {name: $name})",
                name="中华人民共和国刑法"
            )

            for art in articles:
                # 创建Article节点
                session.run(
                    """
                    MERGE (a:Article {article_no: $article_no})
                    SET a.article_text = $article_text,
                        a.chapter = $chapter
                    """,
                    article_no=art["article_no"],
                    article_text=art["article_text"],
                    chapter=art["chapter"]
                )

                # Article -[BELONGS_TO]-> Statute
                session.run(
                    """
                    MATCH (a:Article {article_no: $article_no})
                    MATCH (s:Statute {name: '中华人民共和国刑法'})
                    MERGE (a)-[:BELONGS_TO]->(s)
                    """,
                    article_no=art["article_no"]
                )

                # Article -[REFERENCES]-> Article（法条互引，核心亮点）
                for ref_no in art.get("references", []):
                    session.run(
                        """
                        MERGE (a:Article {article_no: $from_no})
                        MERGE (b:Article {article_no: $to_no})
                        MERGE (a)-[:REFERENCES]->(b)
                        """,
                        from_no=art["article_no"],
                        to_no=ref_no
                    )

        print("法条写入完成")

    # ===== 写入案件 =====

    def build_cases(self, processed_dir: Path):
        """写入Case/Person/Charge/Penalty节点及所有关联边"""
        case_files = sorted(processed_dir.glob("case_*.json"))
        print(f"写入 {len(case_files)} 份案件...")

        for filepath in case_files:
            data = json.loads(filepath.read_text(encoding="utf-8"))
            case_id = data.get("case_id")
            if not case_id:
                print(f"  跳过（无案号）: {filepath.name}")
                continue

            with self.driver.session() as session:

                # ===== Case节点 =====
                session.run(
                    """
                    MERGE (c:Case {case_id: $case_id})
                    SET c.source_file = $source_file,
                        c.court = $court,
                        c.trial_level = $trial_level,
                        c.fact_text = $fact_text,
                        c.judgment_summary = $judgment_summary
                    """,
                    case_id=case_id,
                    source_file=data.get("source_file", ""),
                    court=data.get("court", ""),
                    trial_level=data.get("trial_level", ""),
                    fact_text=data.get("fact_text", "")[:3000],
                    judgment_summary=data.get("judgment_summary", "")
                )

                # ===== Person节点 + INVOLVES边 =====
                for criminal in data.get("criminals", []):
                    name = criminal.get("name", "").strip()
                    role = criminal.get("role", "被告人")
                    if not name:
                        continue
                    session.run(
                        """
                        MERGE (p:Person {name: $name})
                        SET p.role = $role
                        WITH p
                        MATCH (c:Case {case_id: $case_id})
                        MERGE (c)-[:INVOLVES]->(p)
                        """,
                        name=name,
                        role=role,
                        case_id=case_id
                    )

                # ===== Charge节点 + CONSTITUTES边 =====
                for charge_name in data.get("charges", []):
                    charge_name = charge_name.strip()
                    if not charge_name:
                        continue
                    session.run(
                        """
                        MERGE (ch:Charge {charge_name: $charge_name})
                        WITH ch
                        MATCH (c:Case {case_id: $case_id})
                        MERGE (c)-[:CONSTITUTES]->(ch)
                        """,
                        charge_name=charge_name,
                        case_id=case_id
                    )

                # ===== Article节点 + CITES边 =====
                for article_no in data.get("articles_cited", []):
                    session.run(
                        """
                        MERGE (a:Article {article_no: $article_no})
                        WITH a
                        MATCH (c:Case {case_id: $case_id})
                        MERGE (c)-[:CITES]->(a)
                        """,
                        article_no=article_no,
                        case_id=case_id
                    )

                # ===== Penalty节点 + RESULTS_IN边 =====
                penalty = data.get("penalty")
                if not isinstance(penalty, dict):
                    penalty = {}
                penalty_type = (penalty.get("type") or "").strip()
                if penalty_type:
                    session.run(
                        """
                        MERGE (pen:Penalty {penalty_type: $penalty_type})
                        SET pen.duration = $duration,
                            pen.amount = $amount
                        WITH pen
                        MATCH (c:Case {case_id: $case_id})
                        MERGE (c)-[:RESULTS_IN]->(pen)
                        """,
                        penalty_type=penalty_type,
                        duration=penalty.get("duration", ""),
                        amount=str(penalty.get("amount", "")) if penalty.get("amount") else "",
                        case_id=case_id
                    )

            print(f"  已写入: {filepath.name} | 案号: {case_id}")

        print("案件写入完成")


def main():
    builder = GraphBuilder()
    try:
        builder.clear_all()
        builder.create_constraints()

        # 先写法条（Article节点要先存在，Case的CITES边才能正确关联）
        articles_path = DATA_PROCESSED_DIR / "criminal_law_articles.json"
        builder.build_articles(articles_path)

        # 再写案件
        builder.build_cases(DATA_PROCESSED_DIR)

        print("\n图谱构建完成")
    finally:
        builder.close()


if __name__ == "__main__":
    main()