"""
기존 논문의 인용 정보를 업데이트하는 스크립트
Semantic Scholar Batch API 사용 (500개씩 처리)
"""
import sqlite3
import requests
import json
import logging
import time
import os
from tqdm import tqdm
from dotenv import load_dotenv

# --- 설정 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
load_dotenv()

PUBLIC_DB_PATH = 'papers.db'
PRIVATE_DB_PATH = 'papers_private.db'
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
BATCH_API_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
BATCH_SIZE = 500  # Semantic Scholar 배치 API 최대 크기
API_DELAY_SECONDS = 1.0  # 배치 요청 간 딜레이

def get_papers_needing_update():
    """인용 정보 업데이트가 필요한 논문 목록을 가져옵니다."""
    with sqlite3.connect(PUBLIC_DB_PATH) as public_conn, \
         sqlite3.connect(PRIVATE_DB_PATH) as private_conn:

        # 모든 논문 ID 가져오기
        public_cursor = public_conn.cursor()
        public_cursor.execute("SELECT id FROM papers")
        all_papers = {row[0] for row in public_cursor.fetchall()}

        # 이미 20개 이상의 인용 정보가 있는 논문 찾기
        private_cursor = private_conn.cursor()
        private_cursor.execute("""
            SELECT source_paper_id, COUNT(*) as cnt
            FROM citations
            GROUP BY source_paper_id
            HAVING cnt >= 40
        """)
        papers_with_full_citations = {row[0] for row in private_cursor.fetchall()}

        # 업데이트가 필요한 논문 = 전체 - 이미 충분한 인용이 있는 논문
        papers_needing_update = all_papers - papers_with_full_citations

        return list(papers_needing_update)


def fetch_citations_batch(arxiv_ids):
    """배치 API로 여러 논문의 인용 정보를 한 번에 가져옵니다."""
    headers = {'x-api-key': SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}

    # arXiv ID를 Semantic Scholar 형식으로 변환
    paper_ids = [f"ArXiv:{aid.split('v')[0]}" for aid in arxiv_ids]

    params = {
        "fields": "citationCount,references.paperId,references.title,references.externalIds,citations.paperId,citations.title,citations.externalIds"
    }

    try:
        response = requests.post(
            BATCH_API_URL,
            headers=headers,
            params=params,
            json={"ids": paper_ids},
            timeout=60
        )

        if response.status_code == 200:
            return response.json()
        elif response.status_code == 429:
            logging.warning("Rate limit hit. Waiting 60 seconds...")
            time.sleep(60)
            return None
        else:
            logging.error(f"Batch API error: {response.status_code}")
            return None

    except requests.exceptions.RequestException as e:
        logging.error(f"Network error: {e}")
        return None


def process_batch_response(arxiv_ids, batch_results, private_conn):
    """배치 응답을 처리하여 DB에 저장합니다."""
    cursor = private_conn.cursor()
    total_citations_added = 0

    for arxiv_id, result in zip(arxiv_ids, batch_results):
        if result is None:
            continue

        paper_id = arxiv_id  # 원본 arXiv ID 사용

        # 기존 인용 정보 삭제 (새로 업데이트)
        cursor.execute("DELETE FROM citations WHERE source_paper_id = ?", (paper_id,))

        # References 저장
        for ref in result.get('references', []) or []:
            if ref and ref.get('paperId'):
                arxiv_ext_id = None
                if ref.get('externalIds') and ref['externalIds'].get('ArXiv'):
                    arxiv_ext_id = ref['externalIds']['ArXiv']
                cursor.execute(
                    "INSERT OR IGNORE INTO citations (source_paper_id, target_paper_id, target_title, target_arxiv_id, direction) VALUES (?, ?, ?, ?, ?)",
                    (paper_id, ref['paperId'], ref.get('title', ''), arxiv_ext_id, 'references')
                )
                total_citations_added += 1

        # Citations 저장
        for cit in result.get('citations', []) or []:
            if cit and cit.get('paperId'):
                arxiv_ext_id = None
                if cit.get('externalIds') and cit['externalIds'].get('ArXiv'):
                    arxiv_ext_id = cit['externalIds']['ArXiv']
                cursor.execute(
                    "INSERT OR IGNORE INTO citations (source_paper_id, target_paper_id, target_title, target_arxiv_id, direction) VALUES (?, ?, ?, ?, ?)",
                    (paper_id, cit['paperId'], cit.get('title', ''), arxiv_ext_id, 'cited_by')
                )
                total_citations_added += 1

        # citation_count 업데이트
        citation_count = result.get('citationCount', 0)
        with sqlite3.connect(PUBLIC_DB_PATH) as public_conn:
            public_conn.execute(
                "UPDATE papers SET citation_count = ? WHERE id = ?",
                (citation_count, paper_id)
            )

    private_conn.commit()
    return total_citations_added


def main():
    logging.info("인용 정보 업데이트 스크립트 시작")

    # 업데이트가 필요한 논문 찾기
    papers_to_update = get_papers_needing_update()
    logging.info(f"업데이트가 필요한 논문: {len(papers_to_update)}편")

    if not papers_to_update:
        logging.info("모든 논문의 인용 정보가 이미 최신 상태입니다.")
        return

    total_citations = 0

    with sqlite3.connect(PRIVATE_DB_PATH) as private_conn:
        # 배치 단위로 처리
        for i in tqdm(range(0, len(papers_to_update), BATCH_SIZE), desc="Updating citations"):
            batch_ids = papers_to_update[i:i + BATCH_SIZE]

            # 배치 API 호출
            results = fetch_citations_batch(batch_ids)

            if results:
                added = process_batch_response(batch_ids, results, private_conn)
                total_citations += added
                logging.info(f"배치 {i//BATCH_SIZE + 1}: {added}개 인용 관계 추가")

            # Rate limit 방지
            time.sleep(API_DELAY_SECONDS)

    logging.info(f"완료! 총 {total_citations}개 인용 관계 추가됨")


if __name__ == '__main__':
    main()
