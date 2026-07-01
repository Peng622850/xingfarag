"""
api/main.py
FastAPI接口层：对外暴露法律问答API
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from retrieval.hybrid import HybridRetriever
from llm.generator import generate_answer

app = FastAPI(
    title="司法裁判文书检索系统",
    description="基于Graph RAG的刑事法律问答系统",
    version="1.0.0"
)

# 允许跨域（前端调用需要）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局检索器（启动时初始化一次，避免每次请求都重新加载模型）
retriever: Optional[HybridRetriever] = None


@app.on_event("startup")
async def startup():
    global retriever
    print("初始化检索器...")
    retriever = HybridRetriever()
    print("检索器初始化完成")


@app.on_event("shutdown")
async def shutdown():
    if retriever:
        retriever.close()


# ===== 请求/响应模型 =====

class QueryRequest(BaseModel):
    query: str  # 用户问题


class ArticleResult(BaseModel):
    article_no: str
    article_text: str
    source: str  # vector / graph / graph_ref


class CaseResult(BaseModel):
    case_id: str
    judgment_summary: str
    charges: str
    source: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    cited_articles: List[str]
    cited_cases: List[str]
    articles: List[ArticleResult]
    cases: List[CaseResult]
    related_charges: List[str]


# ===== 接口 =====

@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    法律问答主接口
    输入：用户问题
    输出：答案 + 引用法条 + 引用案例（完整溯源信息）
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    try:
        # 双路检索
        context = retriever.retrieve(request.query)

        # LLM生成
        result = generate_answer(request.query, context)

        return QueryResponse(
            query=request.query,
            answer=result["answer"],
            cited_articles=result["cited_articles"],
            cited_cases=result["cited_cases"],
            articles=[ArticleResult(**a) for a in context["articles"]],
            cases=[CaseResult(**c) for c in context["cases"]],
            related_charges=context["related_charges"]
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health():
    """健康检查"""
    return {"status": "ok", "retriever_ready": retriever is not None}


@app.get("/api/stats")
async def stats():
    """图谱统计信息"""
    from neo4j import GraphDatabase
    from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        result = session.run("MATCH (n) RETURN labels(n)[0] as label, count(n) as count")
        node_stats = {r["label"]: r["count"] for r in result}
        result = session.run("MATCH ()-[r]->() RETURN type(r) as type, count(r) as count")
        edge_stats = {r["type"]: r["count"] for r in result}
    driver.close()

    return {"nodes": node_stats, "edges": edge_stats}