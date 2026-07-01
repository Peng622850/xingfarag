"""
extract/article_parser.py
刑法全文解析：切分条文 + 抽取法条间引用关系（Article -> Article）
"""

import re
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import STATUTES_DIR, DATA_PROCESSED_DIR
from extract.parser import chinese_to_arabic  # 复用中文数字转换函数


@dataclass
class ParsedArticle:
    article_no: str           # 条文编号，如"234"
    article_text: str          # 条文原文（不含编号前缀）
    chapter: str                # 所属章节
    references: List[str]      # 该条引用了哪些其他条文编号


# ===== 1. 按"第X条"切分全文 =====

def split_articles(full_text: str) -> List[dict]:
    """
    将刑法全文按条文切分。
    关键修复：条文标题前可能有全角空格缩进（\u3000），需要在匹配时跳过这些空白。
    """
    # \s 在 Python 正则里不包含 \u3000，需要显式加入 \u3000 进行匹配
    pattern = r"(?:^|\n)[\s\u3000]*\**第([一二三四五六七八九十百零\d]+)条\**[\s\u3000]*"

    matches = list(re.finditer(pattern, full_text, re.MULTILINE))

    articles = []
    for i, m in enumerate(matches):
        cn_no = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        content = full_text[start:end].strip()
        arabic_no = chinese_to_arabic(cn_no)
        articles.append({"article_no": arabic_no, "raw_content": content})

    return articles


# ===== 2. 识别章节归属 =====

def extract_chapters(full_text: str) -> List[tuple]:
    """
    抽取章节标题及其在文本中的起始位置，用于后续给每条法条打上chapter标签
    返回 [(章节名, 起始位置), ...]
    """
    pattern = r"第[一二三四五六七八九十]+章\s+([\u4e00-\u9fa5、]+)"
    chapters = []
    for match in re.finditer(pattern, full_text):
        chapters.append((match.group(1), match.start()))
    return chapters


def assign_chapter(position: int, chapters: List[tuple]) -> str:
    """根据条文在原文中的位置，判断属于哪一章"""
    current_chapter = "总则"
    for chapter_name, start_pos in chapters:
        if start_pos <= position:
            current_chapter = chapter_name
        else:
            break
    return current_chapter


# ===== 3. 抽取条文内部的引用关系（核心：法条引用图谱） =====

def extract_references(content: str, self_article_no: str) -> List[str]:
    """
    抽取一条法条内部引用的其他法条编号。
    常见表述：
    - "依照本法第二百六十四条的规定"
    - "依照前款的规定"（指向同一条的前一款，不算跨条引用，跳过）
    - "依照本法第六十九条的规定处罚"
    """
    pattern = r"本法第([一二三四五六七八九十百零]+)条"
    matches = re.findall(pattern, content)

    references = []
    for cn_no in matches:
        arabic_no = chinese_to_arabic(cn_no)
        if arabic_no != self_article_no:  # 排除自引用
            references.append(arabic_no)

    return list(set(references))  # 去重


# ===== 4. 主流程 =====

def parse_criminal_law(filepath: Path = None) -> List[ParsedArticle]:
    """解析刑法全文txt，返回所有条文及其引用关系"""
    if filepath is None:
        filepath = STATUTES_DIR / "criminal_law.txt"

    if not filepath.exists():
        raise FileNotFoundError(
            f"未找到刑法全文文件: {filepath}\n"
            f"请将刑法全文存为 {filepath} （纯文本格式）"
        )

    full_text = filepath.read_text(encoding="utf-8")

    chapters = extract_chapters(full_text)
    raw_articles = split_articles(full_text)

    parsed = []
    for art in raw_articles:
        # 找到该条文在原文中的大致位置（用于章节归属判断）
        position = full_text.find(art["raw_content"][:50]) if art["raw_content"] else 0
        chapter = assign_chapter(position, chapters)
        references = extract_references(art["raw_content"], art["article_no"])

        parsed.append(ParsedArticle(
            article_no=art["article_no"],
            article_text=art["raw_content"][:1000],  # 截断过长条文（如140条那种带大量项的）
            chapter=chapter,
            references=references,
        ))

    return parsed


def main():
    articles = parse_criminal_law()
    print(f"共解析出 {len(articles)} 条法条")

    output_path = DATA_PROCESSED_DIR / "criminal_law_articles.json"
    output_path.write_text(
        json.dumps([asdict(a) for a in articles], ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"已保存至: {output_path}")

    # 打印几条有引用关系的样例，方便你肉眼检查解析准确性
    with_refs = [a for a in articles if a.references]
    print(f"\n含跨条引用的法条数: {len(with_refs)}")
    for a in with_refs[:5]:
        print(f"  第{a.article_no}条 -> 引用 {a.references}")


if __name__ == "__main__":
    main()