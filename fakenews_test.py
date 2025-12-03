import json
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
import logging

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)

# ===== 경로 설정 (실제 경로로 수정하세요) =====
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


class FakeNewsAnalyzer:
    def __init__(self):
        """분석기 초기화 및 모델 로드"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🖥️  사용 디바이스: {self.device}")
        
        # 모델 로드
        self._load_models()
    
    def _load_models(self):
        """모든 모델 로드"""
        print("\n📦 모델 로딩 중...")
        
        # 1. KcELECTRA 로드
        try:
            self.nlp_tokenizer = AutoTokenizer.from_pretrained("beomi/KcELECTRA-base")
            self.nlp_model = KcELECTRAMultiLabel()
            self.nlp_model.load_state_dict(torch.load(NLP_MODEL_PATH, map_location=self.device))
            self.nlp_model.to(self.device)
            self.nlp_model.eval()
            print("✅ KcELECTRA 모델 로드 완료")
        except Exception as e:
            print(f"❌ KcELECTRA 로드 실패: {e}")
            self.nlp_model = None
        
        # 2. SBERT 로드
        try:
            self.sbert_model = SentenceTransformer("snunlp/KR-SBERT-V40K-klueNLI-augSTS")
            print("✅ SBERT 모델 로드 완료")
        except Exception as e:
            print(f"❌ SBERT 로드 실패: {e}")
            self.sbert_model = None
        
        # 3. Faiss 인덱스 로드
        try:
            self.faiss_index = faiss.read_index(INDEX_PATH)
            self.news_metadata = pd.read_csv(META_PATH)
            print(f"✅ Faiss 인덱스 로드 완료 (뉴스 {self.faiss_index.ntotal}개)")
        except Exception as e:
            print(f"❌ Faiss 로드 실패: {e}")
            self.faiss_index = None
            self.news_metadata = None
    
    def _to_unit(self, x):
        """벡터 정규화"""
        x = x.astype("float32")
        x /= (norm(x, axis=1, keepdims=True) + 1e-12)
        return x
    
    def analyze_nlp(self, text, threshold=0.5):
        """NLP 분석 (app.py의 analyze_text_with_kcelectra 함수)"""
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
        """유사뉴스 검색 (app.py의 get_similar_news_from_faiss 함수)"""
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
            print(f"❌ 유사뉴스 검색 실패: {e}")
            return []
    
    def calculate_trust_score(self, nlp_results, similar_news):
        """신뢰도 점수 계산 (app.py의 calculate_improved_trust_score 함수)"""
        nlp_score = nlp_results.get('nlp_score', 0.5)
        nlp_confidence = nlp_results.get('nlp_confidence', 0.5)
        
        # 유사뉴스 없으면 낮은 점수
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
        
        # 유사도 분석
        high_similarity_count = len([n for n in similar_news if n['similarity'] >= 0.7])
        medium_similarity_count = len([n for n in similar_news if 0.5 <= n['similarity'] < 0.7])
        
        sources = set([n.get('source', 'unknown') for n in similar_news])
        source_diversity = min(1.0, len(sources) / 2)
        
        # 검증 점수 계산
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
        
        # NLP 문제 감점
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
    
    def analyze_single(self, text):
        """단일 뉴스 분석"""
        print(f"\n분석 중: {text[:50]}...")
        
        # 1. NLP 분석
        nlp_results = self.analyze_nlp(text)
        if 'error' in nlp_results:
            print(f"❌ NLP 분석 실패: {nlp_results['error']}")
            return None
        
        # 2. 유사뉴스 검색
        similar_news = self.get_similar_news(text, top_k=5)
        
        # 3. 신뢰도 계산
        scores = self.calculate_trust_score(nlp_results, similar_news)
        
        return {
            'trust_score': scores['trust_score'],
            'nlp_score': scores['nlp_score'],
            'similarity_score': scores['similarity_score'],
            'confidence': scores['confidence'],
            'patterns': nlp_results.get('patterns', []),
            'similar_count': len(similar_news),
            'details': scores['details']
        }
    
    def test_dataset(self, json_file):
        """데이터셋 일괄 테스트"""
        print(f"\n📂 데이터셋 로드: {json_file}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        results = []
        total = len(dataset)
        
        print(f"총 {total}개 뉴스 테스트 시작\n" + "="*60)
        
        for idx, item in enumerate(dataset, 1):
            print(f"\n[{idx}/{total}]")
            
            news_id = item.get('id')
            title = item.get('title', '')
            content = item.get('content', '')
            full_text = f"{title} {content}".strip()
            
            # 분석 실행
            result = self.analyze_single(full_text)
            
            if result:
                print(f"✅ 신뢰도: {result['trust_score']}%")
                print(f"   NLP: {result['nlp_score']}% | 유사도: {result['similarity_score']}%")
                print(f"   유사뉴스: {result['similar_count']}개")
                if result['patterns']:
                    print(f"   탐지 패턴: {', '.join(result['patterns'][:2])}")
                
                results.append({
                    'id': news_id,
                    'title': title[:50],
                    'trust_score': result['trust_score'],
                    'nlp_score': result['nlp_score'],
                    'similarity_score': result['similarity_score'],
                    'confidence': result['confidence'],
                    'similar_count': result['similar_count'],
                    'patterns': ', '.join(result['patterns']),
                    'high_similarity_news': result['details']['high_similarity_news']
                })
            else:
                print("❌ 분석 실패")
                results.append({
                    'id': news_id,
                    'title': title[:50],
                    'trust_score': None,
                    'nlp_score': None,
                    'similarity_score': None,
                    'confidence': None,
                    'similar_count': None,
                    'patterns': 'ERROR',
                    'high_similarity_news': None
                })
        
        return pd.DataFrame(results)
    
    def print_statistics(self, df):
        """결과 통계 출력"""
        print("\n" + "="*60)
        print("📊 테스트 결과 통계")
        print("="*60)
        
        valid_df = df[df['trust_score'].notna()]
        
        print(f"\n총 테스트: {len(df)}개")
        print(f"성공: {len(valid_df)}개")
        print(f"실패: {len(df) - len(valid_df)}개")
        
        if len(valid_df) == 0:
            print("유효한 결과가 없습니다.")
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
    # 분석기 초기화
    analyzer = FakeNewsAnalyzer()
    
    # 데이터셋 테스트
    json_file = r"C:\Users\User\OneDrive\Desktop\project\fake_news_dataset.json"
    
    try:
        results_df = analyzer.test_dataset(json_file)
        
        # 통계 출력
        analyzer.print_statistics(results_df)
        
        # 결과 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"test_results_{timestamp}.csv"
        results_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n💾 결과 저장: {output_file}")
        
    except FileNotFoundError:
        print(f"❌ 파일을 찾을 수 없습니다: {json_file}")
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()