"""
extract/parser.py
判决书解析器：原始文书 -> 结构化JSON

策略：正则抽取规律性强的字段（案号、法条引用），LLM抽取语义性强的字段（罪名归属、判决结果摘要）
"""

import re
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional

from docx import Document  # pip install python-docx，处理.docx
import requests

import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import (
    DATA_RAW_DIR, DATA_PROCESSED_DIR,
    SILICONFLOW_API_KEY, SILICONFLOW_BASE_URL, LLM_MODEL
)


# ===== 1. 文件读取（支持doc/docx/html/txt） =====

def read_document(filepath: Path) -> str:
    """统一读取不同格式的判决书，返回纯文本"""
    suffix = filepath.suffix.lower()

    if suffix == ".docx":
        doc = Document(filepath)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    elif suffix == ".doc":
        # 旧版.doc常见情况：实际是html包装（你之前上传的那份就是这样）
        raw = filepath.read_bytes()
        idx = raw.find(b"<html>")
        if idx != -1:
            html_text = raw[idx:].decode("gbk", errors="ignore")
            # 简单去标签，复杂的可换 BeautifulSoup
            text = re.sub(r"<[^>]+>", "", html_text)
            return text
        else:
            return raw.decode("gbk", errors="ignore")

    elif suffix in (".txt", ".html", ".htm"):
        return filepath.read_text(encoding="utf-8", errors="ignore")

    else:
        raise ValueError(f"不支持的文件格式: {suffix}")


# ===== 2. 正则抽取（规律性强的字段） =====

def extract_case_id(text: str) -> Optional[str]:
    """抽取案号，如 (2024)最高法刑再1号"""
    match = re.search(r"[（(]\d{4}[）)][^\s，。、]{2,20}号", text)
    return match.group() if match else None


def extract_court(text: str) -> Optional[str]:
    """抽取审理法院，找'人民法院'前最近的完整机构名"""
    matches = re.findall(r"[\u4e00-\u9fa5]{2,20}人民法院", text)
    return matches[0] if matches else None


def extract_trial_level(case_id: str) -> str:
    """从案号关键词判断审级"""
    if not case_id:
        return "未知"
    if "再" in case_id:
        return "再审"
    elif "终" in case_id or "二审" in case_id:
        return "二审"
    elif "初" in case_id:
        return "一审"
    return "未知"


def extract_articles(text: str) -> List[str]:
    # 预处理：先把"修正案（十二）"这类表述替换掉，避免误匹配条文编号
    text = re.sub(r"修正案[（(][^）)]+[）)]", "修正案", text)

    pattern = r"(?:《中华人民共和国刑法》|《刑法》|刑法|本法)第([一二三四五六七八九十百零\d]+)条"
    matches = re.findall(pattern, text)

    results = []
    for m in matches:
        m_clean = m.replace(" ", "").replace("\u3000", "")
        num = chinese_to_arabic(m_clean)
        try:
            if 1 <= int(num) <= 500:
                results.append(num)
        except ValueError:
            pass

    return list(set(results))


def chinese_to_arabic(cn: str) -> str:
    """中文数字转阿拉伯数字，处理法条编号常见格式（百以内足够覆盖刑法条文数量）"""
    if cn.isdigit():
        return cn

    digit_map = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
                 "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

    if "百" in cn:
        parts = cn.split("百")
        hundred = digit_map.get(parts[0], 1) if parts[0] else 1
        rest = parts[1] if len(parts) > 1 else ""
        if not rest:
            return str(hundred * 100)
        if rest.startswith("零"):
            rest = rest[1:]
            tail = parse_tens(rest)
            return str(hundred * 100 + tail)
        else:
            tail = parse_tens(rest)
            return str(hundred * 100 + tail)
    else:
        return str(parse_tens(cn))


def parse_tens(cn: str) -> int:
    digit_map = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
                 "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if not cn:
        return 0
    if "十" in cn:
        parts = cn.split("十")
        tens = digit_map.get(parts[0], 1) if parts[0] else 1
        units = digit_map.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
        return tens * 10 + units
    return digit_map.get(cn, 0)


# ===== 3. 脱敏处理 =====

def anonymize_names(text: str, names: List[str]) -> str:
    """
    将完整真实姓名替换为脱敏格式（如有遗漏的审判人员姓名等）
    注意：判决书里的当事人通常已经是"于某庆"这种半脱敏格式，
    这里主要处理审判长/书记员等可能暴露的真实姓名
    """
    # 简单策略：识别"审判长/审判员/书记员/法官助理"后面的姓名并脱敏
    patterns = [
        (r"(审判长|审判员|书记员|法官助理)\s*([\u4e00-\u9fa5]{2,4})", r"\1　某某"),
    ]
    for pattern, repl in patterns:
        text = re.sub(pattern, repl, text)
    return text


# ===== 4. LLM抽取（语义性强的字段：罪名、判决结果摘要、当事人列表） =====

def llm_extract_structured(text: str) -> dict:
    """
    调用LLM抽取罪名、当事人、判决结果等需要语义理解的字段
    返回结构化dict，要求LLM只输出JSON
    """
    prompt = f"""你是法律文书结构化助手。请从以下判决书正文中抽取信息，只返回JSON，不要任何其他文字。

判决书正文：
{text[:4000]}

请按以下格式输出（找不到的字段填null或空数组）：
{{
  "criminals": [{{"name": "脱敏姓名", "role": "被告人/原审被告人"}}],
  "charges": ["罪名1", "罪名2"],
  "judgment_summary": "判决结果的简要描述，控制在100字以内",
  "penalty": {{"type": "有期徒刑/拘役/无期徒刑/死刑/罚金", "duration": "刑期描述", "amount": null}}
}}"""

    response = requests.post(
        f"{SILICONFLOW_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {SILICONFLOW_API_KEY}"},
        json={
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        },
        timeout=60,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]

    # 去除可能的markdown代码块包裹
    content = re.sub(r"```json\s*|\s*```", "", content).strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        print(f"LLM返回非合法JSON，原始内容：{content[:200]}")
        return {"criminals": [], "charges": [], "judgment_summary": "", "penalty": {}}


# ===== 5. 主解析流程 =====

def parse_document(filepath: Path) -> dict:
    """解析单份判决书，返回完整结构化数据"""
    raw_text = read_document(filepath)

    case_id = extract_case_id(raw_text)
    court = extract_court(raw_text)
    trial_level = extract_trial_level(case_id)
    articles = list(set(extract_articles(raw_text)))

    llm_data = llm_extract_structured(raw_text)
    anonymized_text = anonymize_names(raw_text, [c["name"] for c in llm_data.get("criminals", [])])

    # 用案号或文件名做唯一ID
    case_uid = case_id or hashlib.md5(filepath.name.encode()).hexdigest()[:12]

    result = {
        "case_id": case_id or case_uid,
        "source_file": filepath.name,
        "court": court,
        "trial_level": trial_level,
        "criminals": llm_data.get("criminals", []),
        "charges": llm_data.get("charges", []),
        "articles_cited": articles,
        "fact_text": anonymized_text[:5000],  # 截断，避免单文件过大
        "judgment_summary": llm_data.get("judgment_summary", ""),
        "penalty": llm_data.get("penalty", {}),
    }
    return result


def main():
    """批量处理 data/raw/ 下所有文件"""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    files = list(DATA_RAW_DIR.glob("*.doc*")) + list(DATA_RAW_DIR.glob("*.html"))

    if not files:
        print(f"未在 {DATA_RAW_DIR} 找到任何判决书文件")
        return

    for i, filepath in enumerate(files, 1):
        print(f"[{i}/{len(files)}] 解析: {filepath.name}")
        try:
            result = parse_document(filepath)
            output_path = DATA_PROCESSED_DIR / f"case_{i:04d}.json"
            output_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            print(f"  -> 已保存: {output_path.name}, 案号: {result['case_id']}")
        except Exception as e:
            print(f"  !! 解析失败: {e}")


if __name__ == "__main__":
    main()