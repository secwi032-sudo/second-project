# app.py
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import sqlite3
import os
import hashlib
import json
from datetime import datetime
import torch
import torch.nn as nn
from transformers import AutoTokenizer, ElectraModel
import numpy as np
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd
from numpy.linalg import norm
from rapidfuzz import fuzz
import re
import html
import logging
from typing import Dict, List, Optional
import warnings
import openai
from openai import OpenAI
import os
from dotenv import load_dotenv
warnings.filterwarnings('ignore')

# .env 파일 로드
load_dotenv()

# 설정 및 경로
app = Flask(__name__)
app.secret_key = "your_secret_key"

# 경로 설정
DB_PATH = "C:/Users/User/OneDrive/Desktop/project/news.db"
NLP_MODEL_PATH = r"C:\Users\User\OneDrive\Desktop\project\kcelectra_best_model.pt"
INDEX_PATH = "C:/Users/User/OneDrive/Desktop/project/faiss_index/news_faiss.index"
META_PATH = "C:/Users/User/OneDrive/Desktop/project/faiss_index/news_metadata.csv"

# API 설정 (환경변수에서 가져오기)
NAVER_CLIENT_ID = os.getenv('NAVER_CLIENT_ID')
NAVER_CLIENT_SECRET = os.getenv('NAVER_CLIENT_SECRET')

# OpenAI API 키 설정
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
client = OpenAI(api_key=OPENAI_API_KEY)


# KcELECTRA 다중 라벨 분류 모델
class KcELECTRAMultiLabel(nn.Module):
    def __init__(self):
        super().__init__()
        self.electra = ElectraModel.from_pretrained("beomi/KcELECTRA-base")
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(self.electra.config.hidden_size, 4)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.electra(input_ids=input_ids,
                               attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        return torch.sigmoid(self.classifier(cls_output))


# 글로벌 모델 로딩
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# KcELECTRA 모델 로딩
try:
    nlp_tokenizer = AutoTokenizer.from_pretrained("beomi/KcELECTRA-base")
    nlp_model = KcELECTRAMultiLabel()
    nlp_model.load_state_dict(torch.load(NLP_MODEL_PATH, map_location=device))
    nlp_model.to(device)
    nlp_model.eval()
    print("✅ KcELECTRA 모델 로딩 성공")
except Exception as e:
    print(f"❌ KcELECTRA 모델 로딩 실패: {e}")
    nlp_tokenizer = None
    nlp_model = None

# SBERT 모델 로딩
try:
    sbert_model = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS")
    print("✅ SBERT 모델 로딩 성공")
except Exception as e:
    print(f"❌ SBERT 모델 로딩 실패: {e}")
    sbert_model = None

# Faiss 인덱스 로딩
try:
    faiss_index = faiss.read_index(INDEX_PATH)
    news_metadata = pd.read_csv(META_PATH)
    print(f"✅ Faiss 인덱스 로딩 성공 (뉴스 {faiss_index.ntotal}개)")
except Exception as e:
    print(f"❌ Faiss 인덱스 로딩 실패: {e}")
    faiss_index = None
    news_metadata = None


# 유틸리티 함수들
def _to_unit(x: np.ndarray) -> np.ndarray:
    """벡터를 단위벡터로 정규화"""
    x = x.astype("float32")
    x /= (norm(x, axis=1, keepdims=True) + 1e-12)
    return x


def is_url(text):
    """URL 여부 판단"""
    return bool(re.match(r'^https?://', text.strip()))


def clean_text(text):
    """텍스트 정리"""
    text = re.sub(r'<[^>]+>', '', text)
    return html.unescape(text.strip())


def hash_password(password):
    """비밀번호 해시화"""
    return hashlib.sha256(password.encode()).hexdigest()


def get_db_connection():
    """DB 연결"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# =============================================================================
# 뉴스 크롤링 함수
# =============================================================================


def extract_news_content_from_url(url):
    """URL에서 뉴스 본문 추출"""
    try:
        from newspaper import Article
        article = Article(url, language='ko')
        article.download()
        article.parse()
        title = (article.title or "").strip()
        content = (article.text or "").strip()
        if content:
            print("📄 newspaper3k 추출 성공")
            return title, content
    except Exception as e:
        print(f"❌ newspaper3k 추출 실패: {e}")

    # BeautifulSoup fallback
    print("🧪 BeautifulSoup fallback 시도")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        soup = BeautifulSoup(res.text, 'html.parser')
    except Exception as e:
        print(f"❌ requests 실패: {e}")
        return None, None

    # 본문 추출
    selectors = [
        "div#dic_area", "div#articleBodyContents", "div.content",
        "div.article_txt", "div.newsct_article", "div#articeBody",
        "div#newsEndContents", "div#vContent", "article"
    ]
    content = None
    for sel in selectors:
        tag = soup.select_one(sel)
        if tag and tag.get_text(strip=True):
            content = html.unescape(
                re.sub(r'\s+', ' ', tag.get_text(strip=True)))
            break

    # 제목 추출
    t = soup.select_one("h2#title_area, h2.media_end_head_headline, h1, title")
    title = t.get_text(strip=True) if t else ""

    if content:
        print("📄 BeautifulSoup 추출 성공")
        return title, content

    print("❌ 본문 추출 실패")
    return None, None

# =============================================================================
# NLP 분석 함수 (KcELECTRA 다중 라벨)
# =============================================================================
def analyze_text_with_kcelectra(text: str, threshold: float = 0.5) -> Dict:
    """KcELECTRA를 사용한 텍스트 분석"""
    if not nlp_model or not nlp_tokenizer:
        return {"error": "NLP 모델이 로드되지 않았습니다."}

    try:
        # 라벨 정의
        labels = ['과장', '혐오', '출처불명', '감탄사']

        # 토크나이징
        inputs = nlp_tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 예측
        with torch.no_grad():
            outputs = nlp_model(**inputs)
            probabilities = outputs.cpu().numpy()[0]
            predictions = (probabilities > threshold).astype(int)

        # 결과 구성
        results = {}
        detected_issues = []
        patterns = []

        for i, label in enumerate(labels):
            prob = float(probabilities[i])
            pred = int(predictions[i])
            results[label] = {
                'probability': prob,
                'detected': pred == 1,
                'confidence': prob if pred == 1 else 1 - prob
            }
            if pred == 1:
                detected_issues.append(label)
                patterns.append(f"{label} 패턴 탐지 (확률: {prob:.3f})")

        # NLP 점수 계산
        detection_ratio = len(detected_issues) / len(labels)
        nlp_score = 1 - detection_ratio

        return {
            'labels': results,
            'detected_issues': detected_issues,
            'patterns': patterns,
            'detection_ratio': detection_ratio,
            'nlp_score': nlp_score,
            'nlp_confidence': np.mean([results[label]['confidence'] for label in labels])
        }

    except Exception as e:
        logging.error(f"NLP 분석 실패: {str(e)}")
        return {'error': f'NLP 분석 중 오류: {str(e)}'}

# =============================================================================
# 유사뉴스 검색 함수들
# =============================================================================


def get_similar_news_from_faiss(query_text, top_k=5, similarity_threshold=0.50):
    """Faiss에서 유사뉴스 검색"""
    if not faiss_index or not sbert_model or news_metadata is None:
        return []

    try:
        # 쿼리 벡터 생성
        qv = _to_unit(sbert_model.encode([query_text], convert_to_numpy=True))
        D, I = faiss_index.search(qv, top_k)
        D, I = D[0], I[0]

        print(f"[DBG] Faiss 검색: {len(D)}개 결과, 임계치: {similarity_threshold}")

        results = []
        is_probably_title = len(query_text.strip()) <= 120

        for rank, (cos_sim, idx) in enumerate(zip(D, I), start=1):
            if cos_sim < similarity_threshold:
                continue

            if idx >= len(news_metadata):
                continue

            row = news_metadata.iloc[idx]
            title = str(row.get("title", ""))

            # 제목성 입력이면 퍼지 매칭 보조 판정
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
                "source": "DB (Faiss)",
                "rank": rank
            })

        print(f"📊 Faiss 검색 결과: {len(results)}개")
        return results

    except Exception as e:
        print(f"❌ Faiss 검색 실패: {e}")
        return []


def search_naver_news_api(query, display=20):
    """네이버 뉴스 API 검색"""
    headers = {
        "X-Naver-Client-Id": NAVER_CLIENT_ID,
        "X-Naver-Client-Secret": NAVER_CLIENT_SECRET
    }
    params = {
        "query": query,
        "display": display,
        "sort": "sim"
    }

    try:
        response = requests.get(
            "https://openapi.naver.com/v1/search/news.json",
            headers=headers,
            params=params,
            timeout=10
        )
        if response.status_code == 200:
            return response.json().get("items", [])
        else:
            print(f"❌ 네이버 API 오류: {response.status_code}")
    except Exception as e:
        print(f"❌ 네이버 API 요청 실패: {e}")

    return []


def get_similar_news_from_naver(query_text, required_count=5):
    """네이버 API에서 유사뉴스 검색"""
    if not sbert_model:
        return []

    # 긴 텍스트도 문장 단위 검색어로 처리
    query_sentences = re.split(r'[.!?]', query_text.strip())
    search_query = query_sentences[0][:
        150] if query_sentences else query_text[:150]

    print(f"🔍 네이버 API 검색: '{search_query}'")

    news_items = search_naver_news_api(search_query)
    if not news_items:
        return []

    # 유사도 계산
    candidates = []
    for item in news_items:
        title = clean_text(item.get("title", ""))
        desc = clean_text(item.get("description", ""))
        candidates.append(f"{title} {desc}")

    if not candidates:
        return []

    try:
        # SBERT로 유사도 계산
        query_vec = sbert_model.encode([query_text])
        candidate_vecs = sbert_model.encode(candidates)

        from sklearn.metrics.pairwise import cosine_similarity
        similarities = cosine_similarity(query_vec, candidate_vecs)[0]

        top_n = min(required_count, len(similarities))
        top_indices = np.argsort(similarities)[-top_n:][::-1]

        results = []
        for idx in top_indices:
            if similarities[idx] >= 0.50:
                item = news_items[idx]
                results.append({
                    "title": clean_text(item["title"]),
                    "content": clean_text(item.get("description", ""))[:200] + "...",
                    "link": item.get("originallink") or item.get("link"),
                    "date": item.get("pubDate", ""),
                    "similarity": round(float(similarities[idx]), 4),
                    "source": "네이버 API",
                    "rank": len(results) + 1
                })

        print(f"📡 네이버 API 결과: {len(results)}개")
        return results

    except Exception as e:
        print(f"❌ 네이버 API 유사도 계산 실패: {e}")
        return []

# =============================================================================
# LLM 기반 설명 생성 (기존 복잡한 차이점 분석 함수들 대체)
# =============================================================================


def get_similar_news(query_text, top_k=5, similarity_threshold=0.50, min_results=5):
    """통합 유사뉴스 검색"""
    print("🔍 유사뉴스 검색 시작...")

    faiss_results = get_similar_news_from_faiss(
        query_text, top_k, similarity_threshold)

    total_results = faiss_results.copy()
    needed = max(0, min_results - len(faiss_results))

    if needed > 0:
        print(f"📡 부족한 {needed}개 → 네이버 API로 보충")
        naver_results = get_similar_news_from_naver(
            query_text, required_count=needed + 2)
        total_results.extend(naver_results)

    print(f"📊 최종 유사뉴스: {len(total_results)}개")
    return total_results

# =============================================================================
# LLM 기반 설명 생성 (수정됨)
# =============================================================================


def generate_llm_explanation(input_text, nlp_results, similar_news,trust_score):
    """OpenAI GPT를 사용해 뉴스 신뢰도 분석 설명을 신뢰도 점수에 따라 생성"""
    try:
        # 탐지된 문제점 요약
        detected_labels = []
        for label, info in nlp_results.get('labels', {}).items():
            if info.get('detected', False):
                detected_labels.append(f"{label}({info['probability']:.2f})")
        label_str = ", ".join(detected_labels) if detected_labels else "없음"

        # 유사뉴스 정보 정리
        similar_news_info = ""
        if similar_news:
            similar_news_info = f"\n참고할 유사 뉴스 {len(similar_news)}개가 발견되었습니다."
            for i, news in enumerate(similar_news[:2], 1):
                similar_news_info += f"\n{i}. {news.get('title', '')[:60]}..."
        else:
            similar_news_info = "\n비교할 수 있는 유사한 뉴스를 찾지 못했습니다."

        # 신뢰도 점수 추출 (정수로 변환)
        print(f"✅ LLM으로 전달된 신뢰도 점수: {trust_score}")

        # 신뢰도에 따른 프롬프트 분기
        if trust_score >= 65:
            explanation_prompt = """
이 뉴스는 신뢰할 수 있는 내용으로 판단됩니다.

**한 줄 요약**:  
다음 뉴스 기사에서 확인된 정확한 사실 또는 공식 정보 기반의 내용을 한 문장으로 요약해주세요.  
문제점을 지적하지 말고, 신뢰할 수 있는 이유를 설명해주세요.
뉴스의 긍정적인 측면을 중심으로 자연스럽고 간결하게 작성해주세요.
"""
        else:
            explanation_prompt = """
이 뉴스 기사에서 신뢰하기 어려운 부분이 있다면 아래 항목에 따라 분석해주세요:

**1. 한 줄 요약**: 주요 문제점을 간단히 요약

**2. 상세 분석**:
- 언어 패턴: 과장되거나 감정적인 표현이 있는지
- 출처 신뢰성: 구체적 근거나 출처가 부족한지
- 내용 검증: 유사 뉴스와의 차이점 또는 불일치 여부
"""

        # GPT 프롬프트 구성
        prompt = f"""뉴스 기사:
{input_text[:350]}

AI가 탐지한 문제 표현: {label_str}
{similar_news_info}

{explanation_prompt}"""

        # GPT API 호출
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "당신은 뉴스 신뢰도 분석 전문가입니다. 독자가 이해하기 쉽게 간결하고 명확하게 설명해주세요."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=350,
            temperature=0.3,
        )

        explanation = response.choices[0].message.content.strip()

        # 불필요한 마크다운/공백 정리
        explanation = explanation.replace('**', '').replace('```', '').replace('markdown', '')
        explanation = '\n'.join([line.strip() for line in explanation.split('\n') if line.strip()])

        return {
            "success": True,
            "explanation": explanation,
            "detected_patterns": detected_labels,
            "similar_count": len(similar_news)
        }

    except Exception as e:
        print(f"❌ LLM 설명 생성 실패: {e}")
        return {
            "success": False,
            "explanation": f"AI 설명 생성 중 오류가 발생했습니다: {str(e)}",
            "error": str(e)
        }



def calculate_improved_trust_score(nlp_results, similar_news):
    """개선된 신뢰도 계산 - 유사뉴스 중심"""
    
    nlp_score = nlp_results.get('nlp_score', 0.5)
    nlp_confidence = nlp_results.get('nlp_confidence', 0.5)
    
    # === 유사뉴스 없으면 무조건 낮게 ===
    if not similar_news or len(similar_news) == 0:
        return {
            'trust_score': 15,
            'nlp_score': int(nlp_score * 100),
            'similarity_score': 0,
            'verification_score': 0,
            'source_diversity': 0,
            'confidence': 20,
            'details': {
                'high_similarity_news': 0,
                'total_similar_news': 0,
                'nlp_confidence': round(nlp_confidence, 3),
                'base_trust': 0.0
            }
        }
    
    # === 유사뉴스 있을 때 검증 점수 계산 ===
    high_similarity_count = len([n for n in similar_news if n['similarity'] >= 0.7])
    medium_similarity_count = len([n for n in similar_news if 0.5 <= n['similarity'] < 0.7])
    
    sources = set([n.get('source', 'unknown') for n in similar_news])
    source_diversity = min(1.0, len(sources) / 2)
    
    # 검증 점수
    if high_similarity_count >= 3:
        verification_score = 0.85 + (source_diversity * 0.1)
    elif high_similarity_count >= 2:
        verification_score = 0.75 + (source_diversity * 0.1)
    elif high_similarity_count >= 1:
        verification_score = 0.60 + (source_diversity * 0.1)
    elif medium_similarity_count >= 2:
        verification_score = 0.45
    else:
        verification_score = 0.35
    
    # 가중치: NLP 15% + 유사도 85%
    base_trust = (nlp_score * 0.15) + (verification_score * 0.85)
    
    # 점수 변환
    if base_trust >= 0.75:
        final_score = 80 + (base_trust - 0.75) * 60
    elif base_trust >= 0.5:
        final_score = 50 + (base_trust - 0.5) * 120
    else:
        final_score = 20 + base_trust * 60
    
    # NLP에서 심각한 문제 발견 시 감점
    if nlp_score < 0.3:
        final_score -= 15
    elif nlp_score < 0.5:
        final_score -= 8
    
    final_score = max(10, min(95, final_score))
    
    return {
        'trust_score': int(round(final_score)),
        'nlp_score': int(round(nlp_score * 100)),
        'verification_score': int(round(verification_score * 100)),
        'similarity_score': int(round(verification_score * 100)),
        'source_diversity': int(round(source_diversity * 100)),
        'confidence': min(100, 50 + len(similar_news) * 8),
        'details': {
            'high_similarity_news': high_similarity_count,
            'total_similar_news': len(similar_news),
            'nlp_confidence': round(nlp_confidence, 3),
            'base_trust': round(base_trust, 3)
        }
    }

# =============================================================================
# DB 초기화
# =============================================================================


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        # 사용자 테이블
        c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password_hash TEXT,
            full_name TEXT,
            email TEXT,
            created_at TEXT
        )
        """)
        # 분석 기록 테이블
        c.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            input_type TEXT,
            input_text TEXT,
            result_json TEXT,
            created_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """)
        conn.commit()


init_db()


# 라우팅
@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("detect"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    username = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""

    if not username or not password:
        return render_template("login.html", error="아이디와 비밀번호를 모두 입력해주세요.")

    password_hash = hash_password(password)
    conn = get_db_connection()

    user = conn.execute(
        "SELECT * FROM users WHERE lower(username)=lower(?) AND password_hash=?",
        (username, password_hash)
    ).fetchone()
    conn.close()

    if not user:
        return render_template("login.html", error="아이디 또는 비밀번호가 올바르지 않습니다.")

    session["user_id"] = user["id"]
    session["username"] = user["username"]
    return redirect(url_for("detect"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")


@app.route("/api/register", methods=["POST"])
def api_register():
    data = request.get_json()

    username = data.get("username")
    password = data.get("password")
    full_name = data.get("full_name")
    email = data.get("email")

    if not all([username, password, full_name, email]):
        return jsonify({"success": False, "message": "모든 필드를 입력해주세요."}), 400

    password_hash = hash_password(password)

    conn = get_db_connection()
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash, full_name, email, created_at) VALUES (?, ?, ?, ?, ?)",
            (username, password_hash, full_name, email,
             datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        )
        conn.commit()
        conn.close()
        return jsonify({"success": True, "message": "회원가입이 완료되었습니다."}), 201
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"success": False, "message": "이미 존재하는 아이디입니다."}), 409
    except Exception as e:
        conn.close()
        return jsonify({"success": False, "message": "서버 오류가 발생했습니다."}), 500


@app.route("/api/check-username", methods=["POST"])
def check_username():
    data = request.get_json()
    username = data.get("username")

    if not username:
        return jsonify({"exists": False}), 400

    conn = get_db_connection()
    cursor = conn.execute(
        "SELECT username FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()

    return jsonify({"exists": user is not None})


@app.route("/api/check-email", methods=["POST"])
def check_email():
    data = request.get_json()
    email = data.get("email")

    if not email:
        return jsonify({"exists": False}), 400

    conn = get_db_connection()
    cursor = conn.execute("SELECT email FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()
    conn.close()

    return jsonify({"exists": user is not None})


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/history")
def history():
    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = get_db_connection()
    records = conn.execute(
        "SELECT * FROM history WHERE user_id=? ORDER BY created_at DESC LIMIT 20",
        (session["user_id"],)
    ).fetchall()
    conn.close()

    return render_template("history.html", records=records)


@app.route("/detect", methods=["GET"])
def detect():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("detect.html")


@app.route("/profile")
def profile():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("profile.html")


@app.route("/api/profile")  # 이 부분 추가
def api_profile():
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401

    conn = get_db_connection()

    # 사용자 기본 정보
    user = conn.execute(
        "SELECT username, full_name, email, created_at FROM users WHERE id = ?",
        (session["user_id"],)
    ).fetchone()

    if not user:
        conn.close()
        return jsonify({"ok": False, "error": "사용자를 찾을 수 없습니다."}), 404

    # 검증 통계 계산
    # 총 검증 횟수
    total_verifications = conn.execute(
        "SELECT COUNT(*) as count FROM history WHERE user_id = ?",
        (session["user_id"],)
    ).fetchone()["count"]

    # 신뢰도별 분포 계산 (JSON에서 trustScore 추출)
    history_records = conn.execute(
        "SELECT result_json FROM history WHERE user_id = ?",
        (session["user_id"],)
    ).fetchall()

    trust_scores = []
    reliable_count = 0
    suspicious_count = 0
    unreliable_count = 0

    for record in history_records:
        try:
            result_data = json.loads(record["result_json"])
            trust_score = result_data.get("trustScore", 50)
            trust_scores.append(trust_score)

            if trust_score >= 65:
                reliable_count += 1
            elif trust_score >= 45:
                suspicious_count += 1
            else:
                unreliable_count += 1
        except:
            continue

    # 평균 신뢰도 계산
    avg_trust_score = round(
        sum(trust_scores) / len(trust_scores)) if trust_scores else 0

    # 가입일 계산
    from datetime import datetime
    created_date = datetime.strptime(user["created_at"], "%Y-%m-%d %H:%M:%S")
    member_days = (datetime.now() - created_date).days

    # 최근 활동 (최근 3개)
    recent_activity = conn.execute("""
        SELECT id, input_type, input_text, result_json, created_at
        FROM history
        WHERE user_id = ?
        ORDER BY created_at DESC
        LIMIT 3
    """, (session["user_id"],)).fetchall()

    recent_list = []
    for activity in recent_activity:
        try:
            result_data = json.loads(activity["result_json"])

            # 제목 추출 (URL인 경우 짧게, 텍스트인 경우 첫 줄)
            if activity["input_type"] == "url":
                title = activity["input_text"][:50] + "..." if len(
                    activity["input_text"]) > 50 else activity["input_text"]
            else:
                title = activity["input_text"][:60] + "..." if len(
                    activity["input_text"]) > 60 else activity["input_text"]

            trust_score = result_data.get("trustScore", 50)

            # 결과 배지 결정
            if trust_score >= 65:
                result_badge = "real"
                result_text = "진짜 뉴스"
            elif trust_score >= 45:
                result_badge = "uncertain"
                result_text = "판단 보류"
            else:
                result_badge = "fake"
                result_text = "가짜 뉴스"

            recent_list.append({
                "id": activity["id"],
                "type": activity["input_type"],
                "title": title,
                "trust_score": trust_score,
                "result_badge": result_badge,
                "result_text": result_text,
                "date": activity["created_at"]
            })
        except:
            continue

    conn.close()

    # 응답 데이터 구성
    profile_data = {
        "ok": True,
        "user_info": {
            "username": user["username"],
            "full_name": user["full_name"],
            "email": user["email"],
            "join_date": user["created_at"][:10]  # YYYY-MM-DD 형식으로
        },
        "stats": {
            "total_verifications": total_verifications,
            "avg_trust_score": avg_trust_score,
            "member_days": member_days,
            "reliable_count": reliable_count,
            "suspicious_count": suspicious_count,
            "unreliable_count": unreliable_count
        },
        "recent_activity": recent_list
    }

    return jsonify(profile_data)
# =============================================================================
# 메인 분석 API (LLM 통합)
# =============================================================================

@app.route("/api/verify", methods=["POST"])
def api_verify():
    """뉴스 진위 검증 메인 API (LLM 설명 포함)"""
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401

    try:
        input_type = (request.form.get("inputType") or "text").strip()
        news_url = (request.form.get("newsUrl") or "").strip()
        news_text = (request.form.get("newsText") or "").strip()

        print(f"🚀 분석 시작: {input_type}")

        # 1. 원문 확보
        if input_type == "url":
            if not news_url:
                return jsonify({"ok": False, "error": "URL이 필요합니다."}), 400

            title, content = extract_news_content_from_url(news_url)
            if not content:
                return jsonify({"ok": False, "error": "EXTRACTION_FAILED"}), 400

            raw_text = f"{title or ''} {content}".strip()
            input_text_to_save = news_url
        else:
            if not news_text:
                return jsonify({"ok": False, "error": "텍스트가 필요합니다."}), 400

            raw_text = news_text.strip()
            input_text_to_save = news_text[:1000]

        print(f"📝 분석 텍스트 길이: {len(raw_text)}")

        # 2. NLP 분석
        print("🧠 NLP 분석 중...")
        nlp_results = analyze_text_with_kcelectra(raw_text)
        if 'error' in nlp_results:
            return jsonify({"ok": False, "error": f"NLP 분석 실패: {nlp_results['error']}"}), 500

        # 3. 유사뉴스 검색
        print("🔍 유사뉴스 검색 중...")
        similar_news = get_similar_news(raw_text, top_k=5, similarity_threshold=0.50, min_results=3)

        # 4. 신뢰도 점수 계산 (먼저 수행)
        print("📊 신뢰도 점수 계산 중...")
        scores = calculate_improved_trust_score(nlp_results, similar_news)

        # 5. LLM 설명 생성 (trust_score 전달)
        print("🤖 LLM 설명 생성 중...")
        llm_explanation = generate_llm_explanation(raw_text, nlp_results, similar_news, scores['trust_score'])

        # 6. 키워드 추출
        keywords = []
        for label, info in nlp_results.get('labels', {}).items():
            if info.get('detected', False):
                keywords.append(f"{label}({info['probability']:.2f})")

        # 7. 결과 구성
        result = {
            "trustScore": scores['trust_score'],
            "confidence": scores['confidence'],
            "factCheck": scores['similarity_score'],
            "sourceReliability": scores['similarity_score'],
            "languagePattern": scores['nlp_score'],
            "contextAnalysis": (scores['nlp_score'] + scores['similarity_score']) // 2,
            "keywords": keywords,
            "patterns": nlp_results.get('patterns', []),
            "similar": similar_news,
            "nlp_details": nlp_results,
            "llm_explanation": llm_explanation,
            "input": {
                "type": input_type,
                "url": news_url if input_type == "url" else "",
                "text": raw_text[:2000]
            }
        }

        print(f"✅ 분석 완료 - 신뢰도: {scores['trust_score']}%, 유사뉴스: {len(similar_news)}개")

        # 8. DB 저장 (중복 방지)
        conn = get_db_connection()
        cur = conn.cursor()

        existing = cur.execute(
            "SELECT id FROM history WHERE user_id = ? AND input_text = ?",
            (session["user_id"], input_text_to_save)
        ).fetchone()

        if existing:
            cur.execute(
                "UPDATE history SET result_json = ?, created_at = ? WHERE id = ?",
                (
                    json.dumps(result, ensure_ascii=False),
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    existing["id"]
                )
            )
            hid = existing["id"]
        else:
            cur.execute(
                "INSERT INTO history (user_id, input_type, input_text, result_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    session["user_id"],
                    input_type,
                    input_text_to_save,
                    json.dumps(result, ensure_ascii=False),
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                )
            )
            hid = cur.lastrowid

        conn.commit()
        conn.close()

        return jsonify({"ok": True, "id": hid})

    except Exception as e:
        print(f"❌ 분석 중 오류: {str(e)}")
        return jsonify({"ok": False, "error": f"분석 중 오류가 발생했습니다: {str(e)}"}), 500


@app.route("/result/<int:hid>")
def result_page(hid):
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("result.html")

@app.route("/api/history")
def api_history():
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401

    # 페이지네이션 파라미터
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 10))
    offset = (page - 1) * per_page

    conn = get_db_connection()

    total_count = conn.execute("""
        SELECT COUNT(*) as count FROM history WHERE user_id = ?
    """, (session["user_id"],)).fetchone()["count"]

    records = conn.execute("""
        SELECT id, input_type, input_text, result_json, created_at 
        FROM history 
        WHERE user_id = ? 
        ORDER BY created_at DESC
        LIMIT ? OFFSET ?
    """, (session["user_id"], per_page, offset)).fetchall()

    all_records = conn.execute("""
        SELECT result_json FROM history WHERE user_id = ?
    """, (session["user_id"],)).fetchall()

    total_verifications = len(all_records)
    trust_scores, history_list = [], []
    reliable_count = suspicious_count = unreliable_count = 0

    for record in records:
        try:
            result_data = json.loads(record["result_json"])
            trust_score = result_data.get("trustScore", 50)

            if trust_score >= 65:
                score_class, score_label = "reliable", "신뢰할 수 있음"
            elif trust_score >= 45:
                score_class, score_label = "suspicious", "주의 필요"
            else:
                score_class, score_label = "unreliable", "신뢰하기 어려움"

            # 제목 생성
            if record["input_type"] == "url":
                try:
                    from urllib.parse import urlparse
                    parsed = urlparse(record["input_text"])
                    title = f"{parsed.netloc} 뉴스 검증"
                except:
                    title = record["input_text"][:80] + "..."
            else:
                first_sentence = record["input_text"].split('.')[0]
                title = first_sentence[:80] + "..." if len(first_sentence) > 80 else first_sentence

            keywords = []
            for pattern in result_data.get('patterns', [])[:3]:
                if '(' in pattern:
                    keywords.append(pattern.split('(')[0].strip())

            history_list.append({
                "id": record["id"],
                "title": title,
                "input_type": record["input_type"],
                "trust_score": trust_score,
                "score_class": score_class,
                "score_label": score_label,
                "keywords": ", ".join(keywords) if keywords else "일반",
                "created_at": record["created_at"],
                "input_text": record["input_text"][:200]
            })

        except json.JSONDecodeError:
            continue

    for record in all_records:
        try:
            result_data = json.loads(record["result_json"])
            score = result_data.get("trustScore", 50)
            trust_scores.append(score)
            if score >= 75:
                reliable_count += 1
            elif score >= 50:
                suspicious_count += 1
            else:
                unreliable_count += 1
        except:
            continue

    avg_trust_score = round(sum(trust_scores) / len(trust_scores)) if trust_scores else 0

    total_pages = (total_count + per_page - 1) // per_page
    has_prev = page > 1
    has_next = page < total_pages

    conn.close()

    return jsonify({
        "ok": True,
        "stats": {
            "total_verifications": total_verifications,
            "avg_trust_score": avg_trust_score,
            "reliable_count": reliable_count,
            "suspicious_count": suspicious_count,
            "unreliable_count": unreliable_count
        },
        "history": history_list,
        "pagination": {
            "page": page,
            "per_page": per_page,
            "total_count": total_count,
            "total_pages": total_pages,
            "has_prev": has_prev,
            "has_next": has_next
        }
    })


@app.route("/api/history/<int:hid>")
def api_get_history(hid):
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401

    conn = get_db_connection()
    record = conn.execute(
        "SELECT * FROM history WHERE id = ? AND user_id = ?", 
        (hid, session["user_id"])
    ).fetchone()
    conn.close()

    if not record:
        return jsonify({"ok": False, "error": "NOT_FOUND"}), 404

    try:
        result_json = json.loads(record["result_json"])
        return jsonify({"ok": True, "result": result_json})
    except:
        return jsonify({"ok": False, "error": "INVALID_RESULT"}), 500


@app.route("/api/recent-verifications")
def api_recent_verifications():
    """실시간 검증 뉴스 (최근 5개)"""
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401
    
    conn = get_db_connection()
    
    # 모든 사용자의 최근 검증 기록 (개인정보 제외하고 가져오기)
    recent_records = conn.execute("""
        SELECT h.id, h.input_type, h.input_text, h.result_json, h.created_at
        FROM history h
        ORDER BY h.created_at DESC 
        LIMIT 10
    """).fetchall()
    
    recent_list = []
    for record in recent_records:
        try:
            result_data = json.loads(record["result_json"])
            trust_score = result_data.get("trustScore", 50)
            
            # 제목 생성
            if record["input_type"] == "url":
                try:
                    from urllib.parse import urlparse
                    parsed = urlparse(record["input_text"])
                    title = f"{parsed.netloc} 뉴스"
                except:
                    title = "URL 뉴스 검증"
            else:
                # 텍스트의 첫 문장을 제목으로
                first_sentence = record["input_text"].split('.')[0]
                title = first_sentence[:40] + "..." if len(first_sentence) > 40 else first_sentence
            
            # 시간 계산 (상대시간)
            from datetime import datetime, timedelta
            created_time = datetime.strptime(record["created_at"], "%Y-%m-%d %H:%M:%S")
            time_diff = datetime.now() - created_time
            
            if time_diff.days > 0:
                time_ago = f"{time_diff.days}일 전"
            elif time_diff.seconds > 3600:
                hours = time_diff.seconds // 3600
                time_ago = f"{hours}시간 전"
            elif time_diff.seconds > 60:
                minutes = time_diff.seconds // 60
                time_ago = f"{minutes}분 전"
            else:
                time_ago = "방금 전"
            
            # 신뢰도 태그
            if trust_score >= 65:
                tag = "신뢰함"
                tag_class = "reliable"
            elif trust_score >= 45:
                tag = "주의"
                tag_class = "suspicious"
            else:
                tag = "위험"
                tag_class = "unreliable"
            
            recent_list.append({
                "id": record["id"],
                "title": title,
                "time_ago": time_ago,
                "tag": tag,
                "tag_class": tag_class,
                "input_type": record["input_type"]
            })
            
            if len(recent_list) >= 5:  # 최대 5개만
                break
                
        except:
            continue
    
    conn.close()
    return jsonify({"ok": True, "recent": recent_list})

@app.route("/api/trending-keywords")
def api_trending_keywords():
    """트렌딩 키워드"""
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401
    
    conn = get_db_connection()
    
    # 최근 7일간의 검증 기록에서 키워드 추출
    from datetime import datetime, timedelta
    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    
    recent_records = conn.execute("""
        SELECT result_json FROM history 
        WHERE created_at >= ?
        ORDER BY created_at DESC
    """, (week_ago,)).fetchall()
    
    # 키워드 빈도 계산
    keyword_count = {}
    for record in recent_records:
        try:
            result_data = json.loads(record["result_json"])
            patterns = result_data.get('patterns', [])
            
            for pattern in patterns:
                # 패턴에서 키워드 추출 (예: "과장 패턴 탐지" -> "과장")
                if '패턴' in pattern:
                    keyword = pattern.split(' ')[0]
                    keyword_count[keyword] = keyword_count.get(keyword, 0) + 1
            
            # keywords에서도 추출
            keywords = result_data.get('keywords', [])
            for keyword in keywords:
                if '(' in keyword:
                    clean_keyword = keyword.split('(')[0]
                    keyword_count[clean_keyword] = keyword_count.get(clean_keyword, 0) + 1
                    
        except:
            continue
    
    # 상위 8개 키워드 선택
    trending_keywords = []
    sorted_keywords = sorted(keyword_count.items(), key=lambda x: x[1], reverse=True)
    
    for keyword, count in sorted_keywords[:8]:
        if count >= 2 and keyword not in ['탐지', '패턴', '분석']:  # 의미없는 키워드 제외
            trending_keywords.append({
                "keyword": keyword,
                "count": count,
                "trend": "hot" if count >= 5 else "normal"
            })
    
    # 기본 키워드 (데이터가 부족할 때)
    if len(trending_keywords) < 4:
        default_keywords = [
            {"keyword": "코로나19", "count": 10, "trend": "hot"},
            {"keyword": "경제", "count": 8, "trend": "normal"},
            {"keyword": "정치", "count": 6, "trend": "normal"},
            {"keyword": "건강", "count": 5, "trend": "normal"},
            {"keyword": "기술", "count": 4, "trend": "normal"},
            {"keyword": "사회", "count": 3, "trend": "normal"}
        ]
        trending_keywords.extend(default_keywords[:6-len(trending_keywords)])
    
    conn.close()
    return jsonify({"ok": True, "keywords": trending_keywords[:6]})

@app.route("/api/daily-stats")
def api_daily_stats():
    """오늘의 검증 현황"""
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401
    
    conn = get_db_connection()
    
    # 오늘 날짜
    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")
    
    # 오늘의 검증 통계
    today_records = conn.execute("""
        SELECT result_json FROM history 
        WHERE date(created_at) = ?
    """, (today,)).fetchall()
    
    total_today = len(today_records)
    reliable_today = 0
    avg_score_today = 0
    
    if total_today > 0:
        scores = []
        for record in today_records:
            try:
                result_data = json.loads(record["result_json"])
                trust_score = result_data.get("trustScore", 50)
                scores.append(trust_score)
                if trust_score >= 75:
                    reliable_today += 1
            except:
                continue
        
        avg_score_today = round(sum(scores) / len(scores)) if scores else 0
    
    # 전체 검증 수 (비교용)
    total_all = conn.execute("SELECT COUNT(*) as count FROM history").fetchone()["count"]
    
    conn.close()
    
    return jsonify({
        "ok": True,
        "stats": {
            "today_total": total_today,
            "today_reliable": reliable_today,
            "today_avg_score": avg_score_today,
            "total_all": total_all
        }
    })
    
# =============================================================================
# 추가 유틸리티 API
# =============================================================================
@app.route("/api/test-models", methods=["GET"])
def test_models():
    """모델 상태 테스트 API"""
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401
    
    status = {
        "nlp_model": nlp_model is not None,
        "sbert_model": sbert_model is not None,
        "faiss_index": faiss_index is not None,
        "news_count": faiss_index.ntotal if faiss_index else 0,
        "openai_configured": bool(openai.api_key)
    }
    
    return jsonify({"ok": True, "status": status})

@app.route("/api/analyze-text", methods=["POST"])
def analyze_text_only():
    """텍스트만 분석하는 API (디버깅용)"""
    if "user_id" not in session:
        return jsonify({"ok": False, "error": "UNAUTH"}), 401
    
    data = request.get_json()
    text = data.get("text", "").strip()
    
    if not text:
        return jsonify({"ok": False, "error": "텍스트가 필요합니다."}), 400
    
    try:
        # NLP 분석만 수행
        nlp_results = analyze_text_with_kcelectra(text)
        
        return jsonify({
            "ok": True, 
            "nlp_results": nlp_results,
            "text_length": len(text)
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# =============================================================================
# 에러 핸들러
# =============================================================================
@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

# =============================================================================
# 헬스체크 및 시스템 정보
# =============================================================================
@app.route("/health")
def health_check():
    """시스템 상태 확인"""
    try:
        # DB 연결 테스트
        conn = get_db_connection()
        conn.execute("SELECT 1")
        conn.close()
        db_status = True
    except:
        db_status = False
    
    health_status = {
        "status": "healthy" if all([
            nlp_model is not None,
            sbert_model is not None,
            faiss_index is not None,
            db_status,
            bool(openai.api_key)
        ]) else "degraded",
        "components": {
            "database": db_status,
            "nlp_model": nlp_model is not None,
            "sbert_model": sbert_model is not None,
            "faiss_index": faiss_index is not None,
            "openai_api": bool(openai.api_key),
            "news_count": faiss_index.ntotal if faiss_index else 0
        },
        "timestamp": datetime.now().isoformat()
    }
    
    return jsonify(health_status)

# =============================================================================
# 개발용 디버그 라우트들
# =============================================================================
@app.route("/debug/nlp", methods=["POST"])
def debug_nlp():
    """NLP 모델 디버깅용"""
    if not app.debug:
        return jsonify({"error": "Debug mode only"}), 403
    
    data = request.get_json()
    text = data.get("text", "")
    
    if not text:
        return jsonify({"error": "텍스트가 필요합니다."}), 400
    
    result = analyze_text_with_kcelectra(text)
    return jsonify(result)

@app.route("/debug/similarity", methods=["POST"])
def debug_similarity():
    """유사도 검색 디버깅용"""
    if not app.debug:
        return jsonify({"error": "Debug mode only"}), 403
    
    data = request.get_json()
    text = data.get("text", "")
    
    if not text:
        return jsonify({"error": "텍스트가 필요합니다."}), 400
    
    # Faiss 검색
    faiss_results = get_similar_news_from_faiss(text, top_k=5, similarity_threshold=0.5)
    
    # 네이버 API 검색
    naver_results = get_similar_news_from_naver(text, required_count=3)
    
    return jsonify({
        "faiss_results": faiss_results,
        "naver_results": naver_results,
        "total_count": len(faiss_results) + len(naver_results)
    })

@app.route("/debug/llm", methods=["POST"])
def debug_llm():
    """LLM 설명 생성 디버깅용"""
    if not app.debug:
        return jsonify({"error": "Debug mode only"}), 403
    
    data = request.get_json()
    text = data.get("text", "")
    
    if not text:
        return jsonify({"error": "텍스트가 필요합니다."}), 400
    
    # 간단한 NLP 분석 수행
    nlp_results = analyze_text_with_kcelectra(text)
    similar_news = get_similar_news(text, top_k=3)
    
    # 신뢰도 점수 계산
    scores = calculate_improved_trust_score(nlp_results, similar_news)
    
    # LLM 설명 생성
    explanation = generate_llm_explanation(text, nlp_results, similar_news, scores['trust_score'])
    
    return jsonify({
        "nlp_results": nlp_results,
        "similar_news_count": len(similar_news),
        "llm_explanation": explanation
    })

# =============================================================================
# 관리자 기능 (선택사항)
# =============================================================================
@app.route("/admin/stats")
def admin_stats():
    """관리자 통계 (간단한 구현)"""
    if "user_id" not in session:
        return redirect(url_for("login"))
    
    # 간단한 통계만 제공 (실제로는 관리자 권한 체크 필요)
    conn = get_db_connection()
    
    # 사용자 수
    user_count = conn.execute("SELECT COUNT(*) as count FROM users").fetchone()["count"]
    
    # 분석 기록 수
    analysis_count = conn.execute("SELECT COUNT(*) as count FROM history").fetchone()["count"]
    
    # 최근 분석들
    recent_analyses = conn.execute("""
        SELECT h.created_at, h.input_type, u.username 
        FROM history h 
        JOIN users u ON h.user_id = u.id 
        ORDER BY h.created_at DESC 
        LIMIT 10
    """).fetchall()
    
    conn.close()
    
    stats = {
        "user_count": user_count,
        "analysis_count": analysis_count,
        "recent_analyses": [dict(row) for row in recent_analyses],
        "model_status": {
            "nlp_loaded": nlp_model is not None,
            "sbert_loaded": sbert_model is not None,
            "faiss_loaded": faiss_index is not None,
            "openai_configured": bool(openai.api_key),
            "news_count": faiss_index.ntotal if faiss_index else 0
        }
    }
    
    return jsonify(stats)

# =============================================================================
# 실행부
# =============================================================================
if __name__ == "__main__":
    print("🌐 서버 시작: http://localhost:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)