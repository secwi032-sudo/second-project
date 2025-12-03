import requests
import re
import numpy as np
import html
import openai
import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# === .env 파일 로드 ===
load_dotenv()

# === API 키 설정 ===
NAVER_CLIENT_ID = os.getenv('NAVER_CLIENT_ID')
NAVER_CLIENT_SECRET = os.getenv('NAVER_CLIENT_SECRET')
openai.api_key = os.getenv('OPENAI_API_KEY')

model = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS")

def clean_text(text):
    text = re.sub(r'<[^>]+>', '', text)
    return html.unescape(text.strip())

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
    print("\n📡 FAISS 유사 뉴스 부족 → 네이버 뉴스 API fallback 시작")

    # 1. 입력 텍스트에서 핵심 키워드와 요약문 추출 (LLM 기반)
    print("🔍 핵심 키워드 및 요약 추출 중...")
    keyword_query, summary = extract_keywords_and_summary(input_text)
    if not keyword_query or not summary:
        # 키워드 또는 요약이 추출되지 않을 경우 종료
        print("❌ 키워드 또는 요약 추출 실패")
        return []

    print("🔑 키워드 →", keyword_query)
    print("📖 요약문 →", summary)

    # 2. 키워드를 이용해 네이버 뉴스 API에서 최신 뉴스 검색
    print("📥 최근 뉴스 수집 중...")
    news_items = search_naver_news(keyword_query)
    if not news_items:
        # 검색 결과가 없으면 종료
        print("❌ 뉴스 검색 결과 없음")
        return []

    # 3. 수집된 뉴스의 제목 + 설명을 하나의 문자열로 병합하여 후보 문장 구성
    print("🧠 의미 유사도 계산 중...")
    candidates = [
        clean_text(item.get("title", "")) + " " + clean_text(item.get("description", ""))
        for item in news_items
    ]

    # 4. 입력 요약문과 각 후보 문장 간 의미적 유사도 계산 (예: SBERT + Cosine)
    similarities = calculate_similarity(summary, candidates)

    # 5. 가장 유사도가 높은 뉴스 top-N 인덱스 추출
    top_n = min(required_count, len(similarities))
    top_idx = np.argsort(similarities)[-top_n:][::-1]  # 유사도 높은 순으로 정렬

    # 6. 유사 뉴스 결과 리스트 생성 및 반환
    fallback_results = []
    for idx in top_idx:
        item = news_items[idx]
        fallback_results.append({
            "title": clean_text(item["title"]),  # 제목 정제
            "link": item.get("originallink") or item.get("link"),  # 원본 링크 우선 사용
            "similarity": round(similarities[idx], 4),  # 유사도 반올림
            "source": "NAVER API"  # 출처 표시
        })

    return fallback_results