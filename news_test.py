import json
import sqlite3
import random
import torch
import torch.nn as nn
from transformers import AutoTokenizer, ElectraModel
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd
import numpy as np
from numpy.linalg import norm
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# ===== 경로 설정 =====
DB_PATH = "C:/Users/User/OneDrive/Desktop/project/news.db"
NLP_MODEL_PATH = r"C:\Users\User\OneDrive\Desktop\project\kcelectra_best_model.pt"
INDEX_PATH = "C:/Users/User/OneDrive/Desktop/project/faiss_index/news_faiss.index"
META_PATH = "C:/Users/User/OneDrive/Desktop/project/faiss_index/news_metadata.csv"

# ===== KcELECTRA 모델 정의 =====
class KcELECTRAMultiLabel(nn.Module):
    def __init__(self):
        super().__init__()
        self.electra = ElectraModel.from_pretrained("beomi/KcELECTRA-base")
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(self.electra.config.hidden_size, 4)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.electra(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        return torch.sigmoid(self.classifier(cls_output))


class NewsValidator:
    def __init__(self):
        """검증기 초기화"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"사용 디바이스: {self.device}")
        self._load_models()
    
    def _load_models(self):
        """모델 로드"""
        print("\n모델 로딩 중...")
        
        try:
            self.nlp_tokenizer = AutoTokenizer.from_pretrained("beomi/KcELECTRA-base")
            self.nlp_model = KcELECTRAMultiLabel()
            self.nlp_model.load_state_dict(torch.load(NLP_MODEL_PATH, map_location=self.device))
            self.nlp_model.to(self.device)
            self.nlp_model.eval()
            print("KcELECTRA 모델 로드 완료")
        except Exception as e:
            print(f"KcELECTRA 로드 실패: {e}")
            self.nlp_model = None
        
        try:
            self.sbert_model = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS")
            print("SBERT 모델 로드 완료")
        except Exception as e:
            print(f"SBERT 로드 실패: {e}")
            self.sbert_model = None
        
        try:
            self.faiss_index = faiss.read_index(INDEX_PATH)
            self.news_metadata = pd.read_csv(META_PATH)
            print(f"Faiss 인덱스 로드 완료 (뉴스 {self.faiss_index.ntotal}개)")
        except Exception as e:
            print(f"Faiss 로드 실패: {e}")
            self.faiss_index = None
            self.news_metadata = None
    
    def extract_real_news_from_db(self, sample_size=100):
        """DB에서 진짜 뉴스 추출"""
        print(f"\nDB에서 진짜 뉴스 {sample_size}개 추출 중...")
        
        try:
            conn = sqlite3.connect(DB_PATH)
            
            # DB 구조 확인
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()
            print(f"발견된 테이블: {tables}")
            
            # 뉴스 테이블 찾기 (일반적인 이름들)
            possible_tables = ['news', 'articles', 'news_data', 'crawled_news']
            news_table = None
            
            for table_name in possible_tables:
                try:
                    cursor.execute(f"SELECT * FROM {table_name} LIMIT 1")
                    news_table = table_name
                    print(f"뉴스 테이블 발견: {news_table}")
                    break
                except:
                    continue
            
            if not news_table:
                # 첫 번째 테이블 사용
                news_table = tables[0][0]
                print(f"기본 테이블 사용: {news_table}")
            
            # 컬럼 확인
            cursor.execute(f"PRAGMA table_info({news_table})")
            columns = [col[1] for col in cursor.fetchall()]
            print(f"컬럼: {columns}")
            
            # 전체 뉴스 수 확인
            total_count = conn.execute(f"SELECT COUNT(*) FROM {news_table}").fetchone()[0]
            print(f"총 뉴스 개수: {total_count}개")
            
            # 랜덤 샘플링
            actual_sample = min(sample_size, total_count)
            
            # 뉴스 추출 (title, content 컬럼 찾기)
            title_col = 'title' if 'title' in columns else columns[1]
            content_col = 'content' if 'content' in columns else columns[2]
            
            query = f"""
                SELECT {title_col}, {content_col}
                FROM {news_table}
                WHERE {content_col} IS NOT NULL 
                AND LENGTH({content_col}) > 100
                ORDER BY RANDOM()
                LIMIT {actual_sample}
            """
            
            cursor.execute(query)
            rows = cursor.fetchall()
            conn.close()
            
            # JSON 형식으로 변환
            real_news = []
            for idx, row in enumerate(rows, 1):
                title = row[0] or ""
                content = row[1] or ""
                
                real_news.append({
                    "id": idx,
                    "title": title.strip(),
                    "content": content.strip()[:500]  # 너무 길면 500자로 제한
                })
            
            print(f"{len(real_news)}개의 진짜 뉴스 추출 완료")
            return real_news
            
        except Exception as e:
            print(f"DB 추출 실패: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def save_to_json(self, news_list, filename="real_news_sample.json"):
        """JSON 파일로 저장"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(news_list, f, ensure_ascii=False, indent=2)
        print(f"JSON 파일 저장 완료: {filename}")
        return filename
    
    def _to_unit(self, x):
        """벡터 정규화"""
        x = x.astype("float32")
        x /= (norm(x, axis=1, keepdims=True) + 1e-12)
        return x
    
    def analyze_nlp(self, text, threshold=0.5):
        """NLP 분석"""
        if not self.nlp_model or not self.nlp_tokenizer:
            return {"error": "NLP 모델이 로드되지 않았습니다."}
        
        try:
            labels = ['과장', '혐오', '출처불명', '감탄사']
            
            inputs = self.nlp_tokenizer(
                text, truncation=True, padding=True,
                max_length=512, return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.nlp_model(**inputs)
                probabilities = outputs.cpu().numpy()[0]
                predictions = (probabilities > threshold).astype(int)
            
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
            return {'error': f'NLP 분석 실패: {str(e)}'}
    
    def get_similar_news(self, text, top_k=5, similarity_threshold=0.50):
        """유사뉴스 검색"""
        if not self.faiss_index or not self.sbert_model or self.news_metadata is None:
            return []
        
        try:
            qv = self._to_unit(self.sbert_model.encode([text], convert_to_numpy=True))
            D, I = self.faiss_index.search(qv, top_k)
            D, I = D[0], I[0]
            
            results = []
            for rank, (cos_sim, idx) in enumerate(zip(D, I), start=1):
                if cos_sim < similarity_threshold:
                    continue
                
                if idx >= len(self.news_metadata):
                    continue
                
                row = self.news_metadata.iloc[idx]
                results.append({
                    "title": str(row.get("title", "")),
                    "similarity": round(float(cos_sim), 4),
                    "source": "DB (Faiss)",
                    "rank": rank
                })
            
            return results
        
        except Exception as e:
            print(f"유사뉴스 검색 실패: {e}")
            return []
    
    def calculate_trust_score(self, nlp_results, similar_news):
        """신뢰도 점수 계산"""
        nlp_score = nlp_results.get('nlp_score', 0.5)
        nlp_confidence = nlp_results.get('nlp_confidence', 0.5)
        
        if not similar_news or len(similar_news) == 0:
            return {
                'trust_score': 15,
                'nlp_score': int(nlp_score * 100),
                'similarity_score': 0,
                'verification_score': 0,
                'confidence': 20,
                'details': {
                    'high_similarity_news': 0,
                    'total_similar_news': 0,
                    'nlp_confidence': round(nlp_confidence, 3)
                }
            }
        
        high_similarity_count = len([n for n in similar_news if n['similarity'] >= 0.7])
        medium_similarity_count = len([n for n in similar_news if 0.5 <= n['similarity'] < 0.7])
        
        sources = set([n.get('source', 'unknown') for n in similar_news])
        source_diversity = min(1.0, len(sources) / 2)
        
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
        
        base_trust = (nlp_score * 0.15) + (verification_score * 0.85)
        
        if base_trust >= 0.75:
            final_score = 80 + (base_trust - 0.75) * 60
        elif base_trust >= 0.5:
            final_score = 50 + (base_trust - 0.5) * 120
        else:
            final_score = 20 + base_trust * 60
        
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
            'confidence': min(100, 50 + len(similar_news) * 8),
            'details': {
                'high_similarity_news': high_similarity_count,
                'total_similar_news': len(similar_news),
                'nlp_confidence': round(nlp_confidence, 3)
            }
        }
    
    def test_news_list(self, news_list, label="진짜"):
        """뉴스 리스트 테스트"""
        results = []
        total = len(news_list)
        
        print(f"\n{label} 뉴스 {total}개 테스트 시작")
        print("="*60)
        
        for idx, item in enumerate(news_list, 1):
            print(f"\n[{idx}/{total}]")
            
            news_id = item.get('id')
            title = item.get('title', '')
            content = item.get('content', '')
            full_text = f"{title} {content}".strip()
            
            print(f"분석 중: {title[:50]}...")
            
            # NLP 분석
            nlp_results = self.analyze_nlp(full_text)
            if 'error' in nlp_results:
                print(f"NLP 분석 실패: {nlp_results['error']}")
                continue
            
            # 유사뉴스 검색
            similar_news = self.get_similar_news(full_text, top_k=5)
            
            # 신뢰도 계산
            scores = self.calculate_trust_score(nlp_results, similar_news)
            
            print(f"신뢰도: {scores['trust_score']}%")
            print(f"NLP: {scores['nlp_score']}% | 유사도: {scores['similarity_score']}%")
            print(f"유사뉴스: {len(similar_news)}개")
            
            results.append({
                'id': news_id,
                'label': label,
                'title': title[:50],
                'trust_score': scores['trust_score'],
                'nlp_score': scores['nlp_score'],
                'similarity_score': scores['similarity_score'],
                'confidence': scores['confidence'],
                'similar_count': len(similar_news),
                'patterns': ', '.join(nlp_results.get('patterns', [])),
                'high_similarity_news': scores['details']['high_similarity_news']
            })
        
        return pd.DataFrame(results)
    
    def print_statistics(self, df, news_type="진짜"):
        """통계 출력"""
        print(f"\n{'='*60}")
        print(f"{news_type} 뉴스 테스트 결과 통계")
        print("="*60)
        
        valid_df = df[df['trust_score'].notna()]
        
        print(f"\n총 테스트: {len(df)}개")
        print(f"성공: {len(valid_df)}개")
        
        if len(valid_df) == 0:
            return
        
        print(f"\n신뢰도 통계:")
        print(f"  평균: {valid_df['trust_score'].mean():.2f}%")
        print(f"  중앙값: {valid_df['trust_score'].median():.2f}%")
        print(f"  최소: {valid_df['trust_score'].min():.0f}%")
        print(f"  최대: {valid_df['trust_score'].max():.0f}%")
        print(f"  표준편차: {valid_df['trust_score'].std():.2f}")
        
        print(f"\n신뢰도 분포:")
        fake_count = len(valid_df[valid_df['trust_score'] < 50])
        uncertain_count = len(valid_df[(valid_df['trust_score'] >= 50) & (valid_df['trust_score'] < 75)])
        real_count = len(valid_df[valid_df['trust_score'] >= 75])
        
        print(f"  가짜 의심 (50% 미만): {fake_count}개 ({fake_count/len(valid_df)*100:.1f}%)")
        print(f"  불확실 (50-75%): {uncertain_count}개 ({uncertain_count/len(valid_df)*100:.1f}%)")
        print(f"  진짜 (75% 이상): {real_count}개 ({real_count/len(valid_df)*100:.1f}%)")
        
        print(f"\n평균 유사뉴스 개수: {valid_df['similar_count'].mean():.1f}개")


def main():
    """메인 실행"""
    validator = NewsValidator()
    
    # 1. DB에서 진짜 뉴스 추출
    real_news = validator.extract_real_news_from_db(sample_size=500)
    
    if not real_news:
        print("뉴스 추출 실패")
        return
    
    # 2. JSON으로 저장 (선택사항)
    json_file = validator.save_to_json(real_news, "real_news_sample.json")
    
    # 3. 테스트 실행
    results_df = validator.test_news_list(real_news, label="진짜")
    
    # 4. 통계 출력
    validator.print_statistics(results_df, news_type="진짜")
    
    # 5. 결과 저장
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"real_news_test_results_{timestamp}.csv"
    results_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n결과 저장: {output_file}")


if __name__ == "__main__":
    main()