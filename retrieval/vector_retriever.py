"""
retrieval/vector_retriever.py
向量检索：BGE embedding + ChromaDB
- 案件集合：基于fact_text做语义检索
- 法条集合：基于article_text做语义检索
"""

import json
from pathlib import Path
from typing import List, Dict

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    CHROMA_PERSIST_DIR,
    CASE_COLLECTION_NAME,
    ARTICLE_COLLECTION_NAME,
    EMBEDDING_MODEL,
    DATA_PROCESSED_DIR,
    TOP_K_VECTOR
)


class VectorRetriever:
    def __init__(self):
        # 初始化ChromaDB（持久化到本地）
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

        # 初始化embedding模型（BGE中文小模型，和你之前项目保持一致）
        print(f"加载embedding模型: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        # 获取或创建两个集合
        self.case_collection = self.client.get_or_create_collection(
            name=CASE_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # 余弦相似度
        )
        self.article_collection = self.client.get_or_create_collection(
            name=ARTICLE_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """批量向量化文本"""
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    # ===== 建库：写入向量 =====

    def index_cases(self, processed_dir: Path = None):
        """把所有案件的fact_text向量化写入ChromaDB"""
        if processed_dir is None:
            processed_dir = DATA_PROCESSED_DIR

        case_files = sorted(processed_dir.glob("case_*.json"))
        # 排除法条文件
        case_files = [f for f in case_files if f.name != "criminal_law_articles.json"]

        print(f"向量化 {len(case_files)} 份案件...")

        ids, texts, metadatas = [], [], []
        for f in case_files:
            data = json.loads(f.read_text(encoding="utf-8"))
            case_id = data.get("case_id", f.stem)
            fact_text = data.get("fact_text", "")
            if not fact_text.strip():
                continue

            ids.append(f.stem)  # 用文件名如 case_0001 做唯一ID
            texts.append(fact_text[:2000])  # BGE最大512token，截断避免超限
            metadatas.append({
                "case_id": case_id,
                "court": data.get("court", ""),
                "trial_level": data.get("trial_level", ""),
                "charges": ",".join(data.get("charges", [])),
                "judgment_summary": data.get("judgment_summary", "")[:200]
            })

        if not ids:
            print("没有可索引的案件")
            return

        # 先清空再写入，避免重复
        existing = self.case_collection.get()["ids"]
        if existing:
            self.case_collection.delete(ids=existing)

        embeddings = self._embed(texts)
        self.case_collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"案件向量化完成，共 {len(ids)} 条")

    def index_articles(self, processed_dir: Path = None):
        """把所有法条的article_text向量化写入ChromaDB"""
        if processed_dir is None:
            processed_dir = DATA_PROCESSED_DIR

        articles_path = processed_dir / "criminal_law_articles.json"
        articles = json.loads(articles_path.read_text(encoding="utf-8"))

        print(f"向量化 {len(articles)} 条法条...")

        ids, texts, metadatas = [], [], []
        seen_nos = set()  # 新增这行

        for art in articles:
            article_text = art.get("article_text", "").strip()
            if not article_text:
                continue

            # 新增：跳过重复条文编号
            if art["article_no"] in seen_nos:
                continue
            seen_nos.add(art["article_no"])

            ids.append(f"article_{art['article_no']}")
            texts.append(f"第{art['article_no']}条 {article_text[:500]}")
            metadatas.append({
                "article_no": art["article_no"],
                "chapter": art.get("chapter", ""),
                "references": ",".join(art.get("references", []))
            })

        # 先清空再写入
        existing = self.article_collection.get()["ids"]
        if existing:
            self.article_collection.delete(ids=existing)

        # 法条太多，分批向量化避免内存问题
        batch_size = 50
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            all_embeddings.extend(self._embed(batch))
            print(f"  法条向量化进度: {min(i+batch_size, len(texts))}/{len(texts)}")

        self.article_collection.add(
            ids=ids,
            embeddings=all_embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"法条向量化完成，共 {len(ids)} 条")

    # ===== 检索 =====

    def search_cases(self, query: str, top_k: int = None) -> List[Dict]:
        """语义检索相似案件"""
        if top_k is None:
            top_k = TOP_K_VECTOR

        query_embedding = self._embed([query])[0]
        results = self.case_collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.case_collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        output = []
        for i in range(len(results["ids"][0])):
            output.append({
                "case_id": results["ids"][0][i],
                "fact_text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]  # 余弦距离转相似度
            })
        return output

    def search_articles(self, query: str, top_k: int = None) -> List[Dict]:
        """语义检索相关法条"""
        if top_k is None:
            top_k = TOP_K_VECTOR

        query_embedding = self._embed([query])[0]
        results = self.article_collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.article_collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        output = []
        for i in range(len(results["ids"][0])):
            output.append({
                "article_no": results["ids"][0][i].replace("article_", ""),
                "article_text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "score": 1 - results["distances"][0][i]
            })
        return output


def main():
    """建立向量索引"""
    retriever = VectorRetriever()
    retriever.index_cases()
    retriever.index_articles()
    print("\n向量索引建立完成")

    # 简单测试
    print("\n--- 测试案件检索 ---")
    results = retriever.search_cases("故意伤害致人重伤", top_k=3)
    for r in results:
        print(f"  案号: {r['case_id']} | 相似度: {r['score']:.3f} | 罪名: {r['metadata']['charges']}")

    print("\n--- 测试法条检索 ---")
    results = retriever.search_articles("故意伤害罪的量刑标准", top_k=3)
    for r in results:
        print(f"  第{r['article_no']}条 | 相似度: {r['score']:.3f} | 章节: {r['metadata']['chapter']}")


if __name__ == "__main__":
    main()