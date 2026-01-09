"""
기존 DB의 논문 데이터로 FAISS 인덱스를 재빌드하는 스크립트
SPECTER2 모델 (adapters) + 코사인 유사도 사용
"""
import sqlite3
import faiss
import numpy as np
import json
import logging
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel
from tqdm import tqdm

# --- 설정 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

PUBLIC_DB_PATH = 'papers.db'
PRIVATE_DB_PATH = 'papers_private.db'
FAISS_INDEX_PATH = 'arxiv_faiss.index'
# SPECTER2: 학술 논문에 특화된 임베딩 모델
SPECTER2_BASE_MODEL = 'allenai/specter2_base'
SPECTER2_ADAPTER = 'allenai/specter2'  # proximity/retrieval 어댑터
BATCH_SIZE = 32  # GPU 메모리에 따라 조절

def get_device():
    """GPU 사용 가능 여부를 확인합니다."""
    if torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


class Specter2Embedder:
    """SPECTER2 모델을 사용한 임베딩 생성기"""
    def __init__(self, device='cpu'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(SPECTER2_BASE_MODEL)
        self.model = AutoAdapterModel.from_pretrained(SPECTER2_BASE_MODEL)
        self.model.load_adapter(SPECTER2_ADAPTER, source="hf", load_as="specter2", set_active=True)
        self.model.to(device)
        self.model.eval()

    def encode_batch(self, titles, abstracts):
        """논문 배치를 임베딩으로 변환합니다."""
        # 제목 + [SEP] + 초록 형식으로 결합
        texts = [
            t + self.tokenizer.sep_token + (a or '')
            for t, a in zip(titles, abstracts)
        ]

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            return_token_type_ids=False,
            max_length=512
        ).to(self.device)

        with torch.no_grad():
            output = self.model(**inputs)
            # [CLS] 토큰의 임베딩 사용
            embeddings = output.last_hidden_state[:, 0, :].cpu().numpy()

        return embeddings


def main():
    device = get_device()
    logging.info(f"Using device: {device}")
    if device == 'cuda':
        logging.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # 모델 로드
    logging.info(f"Loading SPECTER2 model with adapter...")
    model = Specter2Embedder(device=device)
    logging.info("Model loaded successfully!")

    # DB에서 논문 데이터 로드
    logging.info("Loading papers from database...")
    with sqlite3.connect(PUBLIC_DB_PATH) as public_conn, \
         sqlite3.connect(PRIVATE_DB_PATH) as private_conn:

        public_cursor = public_conn.cursor()
        private_cursor = private_conn.cursor()

        # 모든 논문 ID와 제목 가져오기
        public_cursor.execute("SELECT id, title FROM papers")
        papers = public_cursor.fetchall()

        # 요약 가져오기
        private_cursor.execute("SELECT id, summary_en FROM summaries")
        summaries = {row[0]: row[1] for row in private_cursor.fetchall()}

    logging.info(f"Found {len(papers)} papers in database")

    if not papers:
        logging.error("No papers found in database. Run fetch_papers.py first.")
        return

    # 데이터 준비
    paper_ids = []
    titles = []
    abstracts = []

    for paper_id, title in papers:
        abstract = summaries.get(paper_id, "")
        paper_ids.append(paper_id)
        titles.append(title)
        abstracts.append(abstract)

    # 배치로 임베딩 생성 (GPU 활용)
    logging.info(f"Generating embeddings with batch size {BATCH_SIZE}...")
    all_embeddings = []

    for i in tqdm(range(0, len(titles), BATCH_SIZE), desc="Embedding"):
        batch_titles = titles[i:i + BATCH_SIZE]
        batch_abstracts = abstracts[i:i + BATCH_SIZE]
        batch_embeddings = model.encode_batch(batch_titles, batch_abstracts)
        all_embeddings.extend(batch_embeddings)

    # numpy 배열로 변환
    vectors = np.array(all_embeddings).astype('float32')

    # 코사인 유사도를 위한 L2 정규화
    logging.info("Normalizing vectors for cosine similarity...")
    faiss.normalize_L2(vectors)

    # FAISS 인덱스 생성
    dimension = vectors.shape[1]
    logging.info(f"Building FAISS index with dimension {dimension}...")
    index = faiss.IndexFlatIP(dimension)  # 코사인 유사도 (내적)
    index.add(vectors)

    # 저장
    faiss.write_index(index, FAISS_INDEX_PATH)
    with open(f"{FAISS_INDEX_PATH}.map", 'w') as f:
        json.dump(paper_ids, f)

    logging.info(f"FAISS index saved to {FAISS_INDEX_PATH}")
    logging.info(f"Index contains {index.ntotal} vectors (dimension: {dimension})")
    logging.info("Done!")


if __name__ == '__main__':
    main()
