#run_similarity_check.py
import requests
import re
import numpy as np
import html
import openai
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from bs4 import BeautifulSoup
from newspaper import Article
import faiss
import pandas as pd
from numpy.linalg import norm
from rapidfuzz import fuzz

# === .env 파일 로드 ===
load_dotenv()

# === 경로 및 키 설정 ===
INDEX_PATH = "C:/Users/User/OneDrive/Desktop/project/faiss_index/news_faiss.index"
META_PATH = "C:/Users/User/OneDrive/Desktop/project/faiss_index/news_metadata.csv"
NAVER_CLIENT_ID = os.getenv('NAVER_CLIENT_ID')
NAVER_CLIENT_SECRET = os.getenv('NAVER_CLIENT_SECRET')
openai.api_key = os.getenv('OPENAI_API_KEY')

model = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS")

def _to_unit(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32")
    x /= (norm(x, axis=1, keepdims=True) + 1e-12)
    return x

def is_url(text):
    return bool(re.match(r'^https?://', text.strip()))

def clean_text(text):
    text = re.sub(r'<[^>]+>', '', text)
    return html.unescape(text.strip())

def extract_news_content_from_url(url):
    try:
        article = Article(url, language='ko')
        article.download()
        article.parse()
        title = (article.title or "").strip()
        content = (article.text or "").strip()
        if content:
            print("📄 newspaper3k 추출 성공")
            return title, content
    except Exception as e:
        print(f"❗ newspaper3k 추출 실패: {e}")

    print("🧪 BeautifulSoup fallback 시도")
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(url, headers=headers, timeout=5)
        res.raise_for_status()
        soup = BeautifulSoup(res.text, 'html.parser')
    except Exception as e:
        print(f"❗ requests 실패: {e}")
        return None, None

    # 본문
    selectors = [
        "div#dic_area","div#articleBodyContents","div.content",
        "div.article_txt","div.newsct_article","div#articeBody",
        "div#newsEndContents","div#vContent","article"
    ]
    content = None
    for sel in selectors:
        tag = soup.select_one(sel)
        if tag and tag.get_text(strip=True):
            content = html.unescape(re.sub(r'\s+', ' ', tag.get_text(strip=True)))
            break

    # 제목
    t = soup.select_one("h2#title_area, h2.media_end_head_headline, h1, title")
    title = t.get_text(strip=True) if t else ""

    if content:
        print("📄 BeautifulSoup 추출 성공")
        return title, content
    print("❌ 본문 추출 실패 (모든 방법 실패)")
    return None, None


def get_similar_news(query_text, top_k=5, similarity_threshold=0.60):
    index = faiss.read_index(INDEX_PATH)
    df_meta = pd.read_csv(META_PATH)

    qv = _to_unit(model.encode([query_text], convert_to_numpy=True))
    D, I = index.search(qv, top_k)
    D, I = D[0], I[0]

    print(f"[DBG] index.ntotal={index.ntotal}, d={index.d}, q={qv.shape}, τ={similarity_threshold}")
    print("🔝 cosine scores:", [round(float(x), 4) for x in D[:min(5, len(D))]])

    results = []
    is_probably_title = len(query_text.strip()) <= 120

    for rank, (cos_sim, idx) in enumerate(zip(D, I), start=1):
        if cos_sim < similarity_threshold:
            continue

        row = df_meta.iloc[idx]
        title = str(row.get("title", ""))

        # 제목성 입력이면 퍼지는 보조 판정으로만 사용 (너무 강하게 컷하지 않음)
        fuzzy = 100
        if is_probably_title:
            fuzzy = fuzz.token_set_ratio(query_text, title)
            if fuzzy < 80 and cos_sim < (similarity_threshold + 0.05):
                continue

        results.append({
            "title": title,
            "content": str(row.get("content", ""))[:200] + "...",
            "date": row.get("date", ""),
            "link": row.get("link", ""),
            "similarity": round(float(cos_sim), 4),
            "title_fuzzy": int(fuzzy),
            "source": "FAISS",
            "faiss_id": int(idx),
            "rank": rank
        })
        print(f"{rank}. cos={cos_sim:.4f} | fuzzy={fuzzy} | id={idx} | {title[:60]}")
    return results


def summarize_news_with_llm(text):
    prompt = f"다음 뉴스 내용을 한 문장으로 요약해줘:\n{text}"
    try:
        res = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )
        return res.choices[0].message.content.strip()
    except Exception as e:
        print("❌ 요약 실패:", e)
        return text[:80]  # fallback

def extract_keywords_and_summary(text):
    prompt = f"""
다음 뉴스 본문에서 핵심 키워드 5개를 콤마로 나열하고, 요약은 한 문장으로 정리해줘.
형식:
키워드: ...
요약: ...
{text}
"""
    try:
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5
        )
        content = response.choices[0].message.content.strip()
        keyword_match = re.search(r"키워드:\s*(.*)", content)
        summary_match = re.search(r"요약:\s*(.*)", content)
        keywords = keyword_match.group(1).strip() if keyword_match else None
        summary = summary_match.group(1).strip() if summary_match else None
        return keywords, summary
    except Exception as e:
        print("❌ OpenAI 키워드/요약 추출 실패:", e)
        return None, None

def search_naver_news(query):
    headers = {
        "X-Naver-Client-Id": NAVER_CLIENT_ID,
        "X-Naver-Client-Secret": NAVER_CLIENT_SECRET
    }
    params = {
        "query": query,
        "display": 30,
        "sort": "sim"
    }
    try:
        response = requests.get("https://openapi.naver.com/v1/search/news.json", headers=headers, params=params, timeout=5)
        if response.status_code == 200:
            return response.json().get("items", [])
        else:
            print("❌ 네이버 뉴스 API 오류:", response.status_code, response.text)
    except Exception as e:
        print(f"❌ 네이버 뉴스 API 요청 실패: {e}")
    return []

def calculate_similarity(input_text, news_texts):
    input_vec = model.encode([input_text])
    news_vecs = model.encode(news_texts)
    return cosine_similarity(input_vec, news_vecs)[0]

def fallback_with_naver_api(input_text, required_count=3):
    print("\n📡 부족한 유사 뉴스 → 네이버 뉴스 API fallback 시작")

    txt = input_text.strip()
    if len(txt) <= 40:
        # 짧은 문장은 그대로 검색
        keyword_query = txt
        summary = txt
    else:
        keyword_query, summary = extract_keywords_and_summary(txt)
        if not keyword_query or not summary:
            print("❗ LLM 키워드/요약 실패 → 원문 일부로 검색")
            keyword_query = txt[:80]
            summary = txt[:120]

    print("🔑 키워드 →", keyword_query)
    print("📖 요약문 →", summary)

    news_items = search_naver_news(keyword_query)
    if not news_items:
        print("❌ 뉴스 검색 결과 없음")
        return []

    candidates = [
        clean_text(item.get("title", "")) + " " + clean_text(item.get("description", ""))
        for item in news_items
    ]
    similarities = calculate_similarity(summary, candidates)
    top_n = min(required_count, len(similarities))
    top_idx = np.argsort(similarities)[-top_n:][::-1]

    fallback_results = []
    for idx in top_idx:
        item = news_items[idx]
        fallback_results.append({
            "title": clean_text(item["title"]),
            "link": item.get("originallink") or item.get("link"),
            "similarity": round(float(similarities[idx]), 4),
            "source": "NAVER API"
        })
    return fallback_results


def run_similarity_check(user_input):
    if is_url(user_input):
        print("🔗 링크 입력 감지됨 → 본문 추출 중...")
        title, content = extract_news_content_from_url(user_input)
        if not content:
            print("❗ 본문 추출 실패 → fallback 진입")
            summary = summarize_news_with_llm(user_input)
            fallback_results = fallback_with_naver_api(summary, required_count=3)
            print_combined_results([], fallback_results)
            return
        query_text = ((title or "") + " " + content).strip()  # ★ 제목+본문
        source_text = content  # 요약/키워드용 원문
    else:
        print("📜 본문 입력 감지됨.")
        query_text = user_input.strip()
        source_text = query_text

    print("📐 FAISS 유사 뉴스 검색 중...")
    faiss_results = get_similar_news(query_text, top_k=5, similarity_threshold=0.60)

    need_fallback = (len(faiss_results) == 0)
    fallback_results = []
    if need_fallback:
        print("⚠️ DB에서 임계치 이상 항목 없음 → NAVER API Fallback")
        summary = summarize_news_with_llm(source_text)
        fallback_results = fallback_with_naver_api(summary, required_count=3)
    else:
        num_needed = max(0, 3 - len(faiss_results))
        if num_needed > 0:
            print(f"ℹ️ DB 후보 {len(faiss_results)}개 → Fallback으로 {num_needed}개 보충")
            summary = summarize_news_with_llm(source_text)
            fallback_results = fallback_with_naver_api(summary, required_count=num_needed)

    print_combined_results(faiss_results, fallback_results)

def print_combined_results(faiss_results, fallback_results):
    # FAISS 결과와 fallback 결과를 합쳐 최종 유사 뉴스 리스트 생성
    combined = faiss_results + fallback_results
    print("\n📌 최종 유사 뉴스 결과:")

    # 각 유사 뉴스 항목을 출력
    for r in combined:
        sim_str = f"{r['similarity']:.4f}"  # 유사도를 소수점 4자리로 포맷팅
        print(f"[{r['source']}] 유사도 {sim_str} → {r['title']}")  # 출처와 제목 출력
        print(f"→ {r['link']}\n")  # 뉴스 링크 출력

    # 평균 유사도 출력 (FAISS + fallback 전체 기준)
    if combined:
        avg_sim = np.mean([r['similarity'] for r in combined])
        print(f"📊 평균 유사도: {avg_sim:.4f}")


if __name__ == "__main__":
    user_input = "통계청이 오늘(5일) 발표한 '7월 소비자물가동향'을 보면 지난 달 소비자물가지수는 116.52(2020년=100)로 1년 전보다 2.1% 올랐습니다."
    run_similarity_check(user_input)
