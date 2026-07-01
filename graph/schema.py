"""
图谱Schema定义
节点类型：Case, Article, Charge, Person, Statute, Penalty
边类型：CITES, CONSTITUTES, INVOLVES, REFERENCES, BELONGS_TO, RESULTS_IN, SIMILAR_TO
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional


class NodeLabel(str, Enum):
    CASE = "Case"
    ARTICLE = "Article"
    CHARGE = "Charge"
    PERSON = "Person"
    STATUTE = "Statute"
    PENALTY = "Penalty"


class EdgeType(str, Enum):
    CITES = "CITES"                          # Case -> Article
    CONSTITUTES = "CONSTITUTES"              # Case -> Charge
    INVOLVES = "INVOLVES"                    # Case -> Person
    REFERENCES = "REFERENCES"                # Article -> Article（核心亮点）
    BELONGS_TO = "BELONGS_TO"                # Article -> Statute
    RESULTS_IN = "RESULTS_IN"                # Case -> Penalty
    SIMILAR_TO = "SIMILAR_TO"                # Case -> Case（后期，向量相似度回写）


@dataclass
class CaseNode:
    case_id: str              # 案号，如"(2024)最高法刑再1号"
    fact_text: str             # 事实描述全文（用于向量检索）
    judgment_summary: str      # 判决结果摘要
    court: Optional[str] = None       # 审理法院
    trial_level: Optional[str] = None  # 审级：一审/二审/再审
    judgment_date: Optional[str] = None


@dataclass
class ArticleNode:
    article_no: str            # 条文编号，如"234"
    article_text: str           # 条文原文
    chapter: Optional[str] = None  # 所属章节，如"侵犯公民人身权利罪"


@dataclass
class ChargeNode:
    charge_name: str            # 罪名，如"故意伤害罪"


@dataclass
class PersonNode:
    name: str                   # 脱敏后姓名，如"于某庆"
    role: str = "被告人"          # 固定值，CAIL弃用后这批数据全是刑事被告人


@dataclass
class StatuteNode:
    name: str = "中华人民共和国刑法"


@dataclass
class PenaltyNode:
    penalty_type: str           # 拘役/有期徒刑/无期徒刑/死刑/罚金
    duration: Optional[str] = None  # 刑期描述，如"七年六个月"
    amount: Optional[float] = None   # 罚金金额（如适用）