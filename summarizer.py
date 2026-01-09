"""
LLM 기반 논문 요약 모듈
Gemini API를 사용하여 클러스터별 요약 생성
"""
import os
import logging
from typing import Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Gemini 모델 옵션
GEMINI_MODELS = {
    'gemini-2.0-flash': 'Gemini 2.0 Flash (빠름, 무료)',
    'gemini-2.0-flash-lite': 'Gemini 2.0 Flash Lite (가장 빠름, 무료)',
    'gemini-1.5-flash': 'Gemini 1.5 Flash (안정적, 무료)',
    'gemini-1.5-pro': 'Gemini 1.5 Pro (고품질, 유료)',
}

DEFAULT_MODEL = 'gemini-2.0-flash'


class GeminiSummarizer:
    """Gemini API를 사용한 논문 요약기"""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        """
        Args:
            model_name: 사용할 Gemini 모델명
        """
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        logging.info(f"Gemini Summarizer initialized with model: {model_name}")

    def summarize_cluster(self, cluster_info: dict, max_papers: int = 10) -> dict:
        """
        클러스터의 논문들을 분석하여 요약을 생성합니다.

        Args:
            cluster_info: 클러스터 정보 (titles, abstracts 포함)
            max_papers: 요약에 사용할 최대 논문 수

        Returns:
            요약 정보 딕셔너리
        """
        titles = cluster_info.get('titles', [])[:max_papers]
        abstracts = cluster_info.get('abstracts', [])[:max_papers]

        if not titles or not abstracts:
            return self._empty_summary()

        # 논문 정보 텍스트 구성
        papers_text = ""
        for i, (title, abstract) in enumerate(zip(titles, abstracts), 1):
            # 너무 긴 abstract는 잘라냄
            abstract_truncated = abstract[:1000] if abstract else "N/A"
            papers_text += f"\n### Paper {i}\n**Title:** {title}\n**Abstract:** {abstract_truncated}\n"

        prompt = f"""다음은 관련된 학술 논문들의 제목과 초록입니다. 이 논문들을 분석하여 아래 형식으로 요약해주세요.

{papers_text}

---
위 논문들을 분석하여 다음 형식으로 JSON 응답해주세요:

{{
    "research_topic": "이 클러스터의 주요 연구 주제 (1-2문장)",
    "problem": "이 논문들이 해결하려는 핵심 문제 (1-2문장)",
    "methodology": "주로 사용된 방법론/접근법 (1-2문장)",
    "results": "주요 결과 및 기여 (1-2문장)",
    "keywords": ["키워드1", "키워드2", "키워드3", "키워드4", "키워드5"]
}}

JSON만 반환하고 다른 텍스트는 포함하지 마세요."""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,
                    max_output_tokens=1000,
                )
            )

            # JSON 파싱
            response_text = response.text.strip()
            # JSON 블록 추출 (```json ... ``` 형식 처리)
            if response_text.startswith('```'):
                lines = response_text.split('\n')
                response_text = '\n'.join(lines[1:-1])

            import json
            summary = json.loads(response_text)

            logging.info(f"클러스터 요약 생성 완료: {summary.get('research_topic', '')[:50]}...")
            return summary

        except Exception as e:
            logging.error(f"Gemini API 호출 실패: {e}")
            return self._empty_summary()

    def _empty_summary(self) -> dict:
        """빈 요약 반환"""
        return {
            "research_topic": "요약을 생성할 수 없습니다.",
            "problem": "-",
            "methodology": "-",
            "results": "-",
            "keywords": []
        }

    def summarize_all_clusters(self, clusters: dict, max_papers_per_cluster: int = 10) -> dict:
        """
        모든 클러스터의 요약을 생성합니다.

        Args:
            clusters: 클러스터 정보 딕셔너리 {cluster_id: cluster_info}
            max_papers_per_cluster: 클러스터당 최대 논문 수

        Returns:
            클러스터별 요약 딕셔너리
        """
        summaries = {}

        for cluster_id, cluster_info in clusters.items():
            # 노이즈 클러스터(-1)는 건너뜀
            if cluster_id == -1:
                summaries[cluster_id] = {
                    "research_topic": "분류되지 않은 논문들",
                    "problem": "-",
                    "methodology": "-",
                    "results": "-",
                    "keywords": ["uncategorized"]
                }
                continue

            logging.info(f"클러스터 {cluster_id} 요약 생성 중... ({cluster_info.get('count', 0)}개 논문)")
            summaries[cluster_id] = self.summarize_cluster(cluster_info, max_papers_per_cluster)

        return summaries


def get_available_models() -> dict:
    """사용 가능한 Gemini 모델 목록 반환"""
    return GEMINI_MODELS


def create_summarizer(model_name: str = DEFAULT_MODEL) -> Optional[GeminiSummarizer]:
    """
    Summarizer 인스턴스를 생성합니다.
    API 키가 없으면 None을 반환합니다.

    Args:
        model_name: 사용할 Gemini 모델명

    Returns:
        GeminiSummarizer 인스턴스 또는 None
    """
    try:
        return GeminiSummarizer(model_name=model_name)
    except ValueError as e:
        logging.warning(f"Summarizer 생성 실패: {e}")
        return None
