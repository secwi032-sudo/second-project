# update_faiss_index.py

import os, sqlite3, pandas as pd, numpy as np, faiss
from datetime import datetime
from sentence_transformers import SentenceTransformer
from numpy.linalg import norm
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# 경로
BASE_PATH  = "C:/Users/User/OneDrive/Desktop/project"
DB_PATH    = os.path.join(BASE_PATH, "news.db")
INDEX_PATH = os.path.join(BASE_PATH, "faiss_index/news_faiss.index")
META_PATH  = os.path.join(BASE_PATH, "faiss_index/news_metadata.csv")
TIME_PATH  = os.path.join(BASE_PATH, "faiss_index/last_indexed.txt")
os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)

# 모델
MODEL_NAME = "snunlp/KR-SBERT-V40K-klueNLI-augSTS"
model = SentenceTransformer(MODEL_NAME)

def to_unit(x: np.ndarray) -> np.ndarray:
    """벡터 정규화"""
    x = x.astype("float32")
    x /= (norm(x, axis=1, keepdims=True) + 1e-12)
    return x

def get_last_indexed_time():
    """마지막 인덱싱 시간 가져오기"""
    if os.path.exists(TIME_PATH):
        with open(TIME_PATH, "r", encoding="utf-8") as f:
            return f.read().strip()
    return None

def save_last_indexed_time(time_str):
    """마지막 인덱싱 시간 저장"""
    with open(TIME_PATH, "w", encoding="utf-8") as f:
        f.write(str(time_str))

def incremental_update():
   
    # 1. 마지막 인덱싱 시간 확인
    last_indexed = get_last_indexed_time()
    
    # 2. 기존 인덱스와 메타데이터 로드
    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH) and last_indexed:
        # 기존 인덱스 로드
        index = faiss.read_index(INDEX_PATH)
        existing_meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
        logger.info(f"기존 인덱스 로드: {index.ntotal:,}개 벡터")
        logger.info(f"마지막 인덱싱: {last_indexed}")
        
        # 새로운 데이터만 조회
        conn = sqlite3.connect(DB_PATH)
        query = """
        SELECT id, title, content, date, link, press_id, category, collected_at
        FROM news
        WHERE collected_at > ?
        ORDER BY collected_at ASC, id ASC
        """
        new_data = pd.read_sql(query, conn, params=[last_indexed])
        conn.close()
        
        if new_data.empty:
            logger.info("새로운 뉴스가 없습니다. 업데이트 불필요.")
            return
        
        logger.info(f"새로운 뉴스: {len(new_data):,}건 발견")
        
    else:
        # 처음 실행이거나 파일이 없는 경우 - 전체 빌드
        logger.info("🔨 인덱스 파일이 없습니다. 전체 빌드 시작...")
        
        conn = sqlite3.connect(DB_PATH)
        query = """
        SELECT id, title, content, date, link, press_id, category, collected_at
        FROM news
        ORDER BY collected_at ASC, id ASC
        """
        new_data = pd.read_sql(query, conn)
        conn.close()
        
        if new_data.empty:
            logger.error("뉴스 데이터가 없습니다.")
            return
        
        # 새 인덱스 생성
        dim = 768  # SBERT 차원
        index = faiss.IndexFlatIP(dim)
        existing_meta = pd.DataFrame()  # 빈 데이터프레임
        
        logger.info(f"전체 뉴스: {len(new_data):,}건 처리")
    
    # 3. 새 데이터 임베딩
    texts = (new_data["title"].fillna("") + " " + new_data["content"].fillna("")).tolist()
    
    logger.info(f"임베딩 시작 ({len(texts)}건)...")
    
    # 배치 처리로 임베딩
    emb_list = []
    BATCH = 256
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i+BATCH]
        embs = model.encode(batch, convert_to_numpy=True, show_progress_bar=False, batch_size=32)
        emb_list.append(embs)
        
        if i % (BATCH * 5) == 0 and i > 0:
            logger.info(f"  - 진행: {min(i+BATCH, len(texts)):,}/{len(texts):,}")
    
    new_embeddings = np.vstack(emb_list) if emb_list else np.array([])
    new_embeddings = to_unit(new_embeddings)  # 정규화
    
    # 4. 인덱스에 추가
    index.add(new_embeddings)
    logger.info(f"인덱스에 {len(new_embeddings):,}개 벡터 추가")
    
    # 5. 메타데이터 업데이트
    if not existing_meta.empty:
        updated_meta = pd.concat([existing_meta, new_data], ignore_index=True)
    else:
        updated_meta = new_data
    
    # 6. 저장
    faiss.write_index(index, INDEX_PATH)
    updated_meta.to_csv(META_PATH, index=False, encoding="utf-8-sig")
    
    # 7. 마지막 시간 업데이트
    latest_time = new_data["collected_at"].max()
    save_last_indexed_time(latest_time)
    
    logger.info(f" 업데이트 완료!")
    logger.info(f"   - 전체 벡터: {index.ntotal:,}개")
    logger.info(f"   - 전체 메타: {len(updated_meta):,}행")
    logger.info(f"   - 최신 시간: {latest_time}")

def full_rebuild():
    """전체 재빌드 (필요시 사용)"""
    logger.info(" 전체 재빌드 시작...")
    
    # 기존 파일 삭제
    for path in [INDEX_PATH, META_PATH, TIME_PATH]:
        if os.path.exists(path):
            os.remove(path)
            logger.info(f"   - 삭제: {os.path.basename(path)}")
    
    # 증분 업데이트 실행 (파일이 없으므로 전체 빌드됨)
    incremental_update()

def check_index_health():
    """인덱스 상태 확인"""
    if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
        logger.error(" 인덱스 파일이 없습니다.")
        return False
    
    try:
        index = faiss.read_index(INDEX_PATH)
        meta = pd.read_csv(META_PATH, encoding="utf-8-sig")
        
        if index.ntotal != len(meta):
            logger.error(f"불일치: 인덱스 {index.ntotal}개, 메타 {len(meta)}행")
            return False
        
        logger.info(f"✅ 인덱스 정상: {index.ntotal:,}개 뉴스")
        
        # 최근 업데이트 시간
        if os.path.exists(TIME_PATH):
            with open(TIME_PATH, "r") as f:
                last_time = f.read().strip()
                logger.info(f"마지막 업데이트: {last_time}")
        
        # DB의 최신 뉴스와 비교
        conn = sqlite3.connect(DB_PATH)
        latest_db = pd.read_sql("SELECT MAX(collected_at) as latest FROM news", conn).iloc[0]['latest']
        conn.close()
        
        if os.path.exists(TIME_PATH):
            with open(TIME_PATH, "r") as f:
                last_indexed = f.read().strip()
                if last_indexed < latest_db:
                    logger.warning(f"⚠️ DB에 새 데이터 있음 (DB: {latest_db})")
                    return True
        
        return True
        
    except Exception as e:
        logger.error(f"인덱스 확인 실패: {e}")
        return False

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "rebuild":
            # 전체 재빌드
            full_rebuild()
        elif command == "check":
            # 상태 확인만
            check_index_health()
        elif command == "update":
            # 증분 업데이트
            incremental_update()
        else:
            print("사용법:")
            print("  python update_faiss_index_incremental.py update   # 업데이트 ")
            print("  python update_faiss_index_incremental.py rebuild  # 전체 재빌드")
            print("  python update_faiss_index_incremental.py check    # 상태 확인")
    else:
        # 기본: 업데이트
        logger.info("=== 업데이트 모드 ===")
        incremental_update()