import os
from pathlib import Path

# ===== 路径配置 =====
BASE_DIR = Path(__file__).resolve().parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"           # 原始判决书（你下载的50份）
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed" # 解析后的结构化json
STATUTES_DIR = BASE_DIR / "data" / "statutes"        # 刑法全文txt

# ===== Neo4j 配置 =====
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "8915017Peng")

# ===== LLM 配置（SiliconFlow / DeepSeek-V3，复用你已有的项目惯例） =====
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "sk-vnnfpqvrxwklptslsbqawpqijwxteaqeysjxcvhvyhkanccs")
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
LLM_MODEL = "deepseek-ai/DeepSeek-V3"

# ===== 向量检索配置 =====
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"  # 沿用你MiniCodeAI项目的选型
CHROMA_PERSIST_DIR = str(BASE_DIR / "data" / "chroma_db")
CASE_COLLECTION_NAME = "judicial_cases"      # 案例向量库
ARTICLE_COLLECTION_NAME = "criminal_articles" # 法条向量库

# ===== 检索参数 =====
TOP_K_VECTOR = 5      # 向量检索召回数量
TOP_K_GRAPH = 5        # 图谱检索召回数量
MAX_HOP = 2             # 多跳遍历最大跳数