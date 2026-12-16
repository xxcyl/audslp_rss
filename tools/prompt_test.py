"""一次性測試：比較目前與新版 prompt 的中文用語（只印出結果，不寫入資料庫）。"""
import os
import re
import sys
import xml.etree.ElementTree as ET

import requests
from openai import OpenAI

MODEL = "gpt-5.4-nano"
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

OLD_TITLE = """You are a translator specializing in academic article titles. Translate the following title to zh-TW. Ensure the translation is concise and accurate, maintaining any technical terms. Use Traditional Chinese (Taiwan) and avoid using Simplified Chinese."""

EN_TLDR = """You are an expert in academic research summarization. Create an extremely concise TL;DR summary of the following academic abstract. Follow these guidelines:

1. Summarize the entire abstract in 3-4 short, clear sentences in English
2. Focus only on the most crucial information: main objective, key method, and primary finding or conclusion
3. Use simple, clear language while maintaining academic accuracy
4. Do not use separate headings or multiple paragraphs

Ensure the summary captures the essence of the research while being extremely concise."""

OLD_ZH = """你是專業的學術內容編輯，專門為網頁閱讀體驗優化學術摘要。請將以下英文學術摘要翻譯成適合網頁瀏覽的繁體中文：

格式要求：
• 控制在 80-120 字以內，方便手機閱讀
• 分成 2-3 個短句，每句用 "｜" 分隔
• 突出關鍵數據和結論

語言風格：
• 使用新聞式的客觀描述，避免過於口語
• 保留重要的專業術語，但加入簡單解釋
• 語調專業但親和，適合一般知識分子閱讀
• 強調實際影響和應用價值

範例格式：研究發現新藥X能降低50%的心臟病風險｜透過6個月臨床試驗證實｜預計明年進入第三期測試階段"""

TERMS = """用語一律採台灣慣用說法，不要用中國大陸用語，例如：
普通話→華語、下頜→下顎、人工耳蝸→人工電子耳、噪聲→噪音、信噪比→訊噪比、篩查→篩檢、隨訪→追蹤、干預→介入、質量→品質、水平→程度、薈萃分析→統合分析、系統綜述→系統性回顧、網絡→網路、算法→演算法、優化→最佳化、智能→智慧、視頻→影片、信息→資訊、軟件→軟體、在線→線上、依從性→遵從性、樣本量→樣本數、卒中→中風"""

NEW_TITLE = OLD_TITLE + """

Write for readers in Taiwan: use Taiwan terminology, not mainland Chinese terms. """ + TERMS + """
Output only the translated title."""

NEW_ZH = OLD_ZH.replace("翻譯成適合網頁瀏覽的繁體中文：", "翻譯成適合網頁瀏覽、台灣讀者習慣的繁體中文：") + "\n\n" + TERMS + "\n\n字數上限 120 字，超過請刪減次要細節。只輸出摘要本身。"

CHECK = ["普通話", "下頜", "人工耳蝸", "噪聲", "信噪比", "篩查", "隨訪", "干預", "質量", "水平", "薈萃", "系統綜述",
         "網絡", "算法", "優化", "智能", "視頻", "信息", "軟件", "在線", "依從性", "樣本量", "卒中", "數據"]


def chat(system, user):
    r = client.chat.completions.create(model=MODEL, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content.strip()


def pubmed(pmid):
    r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                     params={"db": "pubmed", "id": pmid, "retmode": "xml", "tool": "audslp_rss"}, timeout=30)
    a = ET.fromstring(r.content).find(".//PubmedArticle")
    title = "".join(a.find(".//ArticleTitle").itertext()).strip()
    parts = []
    for t in a.findall(".//Abstract/AbstractText"):
        txt = "".join(t.itertext()).strip()
        if txt:
            parts.append(f"{t.get('Label')}: {txt}" if t.get("Label") else txt)
    return title, "\n".join(parts)


def hits(s):
    return [t for t in CHECK if t in s]


totals = {"old": 0, "new": 0}
lens = {"old": [], "new": []}
for pmid in os.environ["TEST_PMIDS"].split(","):
    pmid = pmid.strip()
    try:
        title, abstract = pubmed(pmid)
        en = chat(EN_TLDR, abstract)
        res = {"old": (chat(OLD_TITLE, title), chat(OLD_ZH, en)), "new": (chat(NEW_TITLE, title), chat(NEW_ZH, en))}
        print(f"\n===== pmid {pmid}: {title}")
        for k, (tt, zh) in res.items():
            h = hits(tt + zh)
            totals[k] += len(h)
            lens[k].append(len(re.sub(r"\s", "", zh)))
            print(f"[{k}] 標題: {tt}")
            print(f"[{k}] 摘要({lens[k][-1]}字): {zh}")
            print(f"[{k}] 大陸用語: {','.join(h) or '無'}")
    except Exception as e:
        print(f"pmid {pmid} 失敗: {e}")

print("\n===== 總計")
for k in totals:
    avg = sum(lens[k]) / len(lens[k]) if lens[k] else 0
    print(f"{k}: 大陸用語 {totals[k]} 處，中文摘要平均 {avg:.0f} 字")
