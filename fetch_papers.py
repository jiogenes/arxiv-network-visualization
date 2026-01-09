import arxiv
import sqlite3
import pandas as pd
from tqdm import tqdm
import logging
import faiss
import numpy as np
import json
import time
import os
import requests
from dotenv import load_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

# --- 로깅 및 환경변수 설정 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
load_dotenv()

# --- 상수 정의 ---
PUBLIC_DB_PATH = 'papers.db'
PRIVATE_DB_PATH = 'papers_private.db'
FAISS_INDEX_PATH = 'arxiv_faiss.index'
# SPECTER2: 학술 논문에 특화된 임베딩 모델
SPECTER2_BASE_MODEL = 'allenai/specter2_base'
SPECTER2_ADAPTER = 'allenai/specter2'  # proximity/retrieval 어댑터
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
S2_BATCH_API_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
CHECKPOINT_PATH = 'fetch_checkpoint.json'
API_BATCH_SIZE = 50  # Semantic Scholar API 배치 크기

# Rate limit: 100 requests per 5 minutes for batch endpoint
API_DELAY_SECONDS = 3  # 배치 호출 후 지연 시간

# --- 전역 변수 (모델 로드) ---
def get_device():
    """GPU 사용 가능 여부를 확인하고 적절한 디바이스를 반환합니다."""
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

    def encode(self, titles, abstracts, batch_size=32):
        """논문 제목과 초록을 임베딩으로 변환합니다."""
        all_embeddings = []

        for i in range(0, len(titles), batch_size):
            batch_titles = titles[i:i + batch_size]
            batch_abstracts = abstracts[i:i + batch_size]

            # 제목 + [SEP] + 초록 형식으로 결합
            texts = [
                t + self.tokenizer.sep_token + (a or '')
                for t, a in zip(batch_titles, batch_abstracts)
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
                all_embeddings.extend(embeddings)

        return np.array(all_embeddings)

try:
    device = get_device()
    embedding_model = Specter2Embedder(device=device)
    logging.info(f"Loaded SPECTER2 model with adapter on {device}")
    if device == 'cuda':
        logging.info(f"GPU: {torch.cuda.get_device_name(0)}")
except Exception as e:
    logging.error(f"Failed to load SPECTER2 model: {e}")
    embedding_model = None

# --- 데이터베이스 초기화 ---
def initialize_databases():
    """데이터베이스와 테이블을 초기화합니다."""
    # Public DB
    with sqlite3.connect(PUBLIC_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS papers (
            id TEXT PRIMARY KEY,
            title TEXT,
            published_date TEXT,
            primary_category TEXT,
            categories TEXT,
            pdf_link TEXT,
            year INTEGER,
            citation_count INTEGER DEFAULT 0
        )
        ''')
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS authors (
            paper_id TEXT,
            author_name TEXT,
            PRIMARY KEY (paper_id, author_name),
            FOREIGN KEY (paper_id) REFERENCES papers (id)
        )
        ''')
        conn.commit()
    logging.info(f"Public database '{PUBLIC_DB_PATH}' initialized.")

    # Private DB
    with sqlite3.connect(PRIVATE_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS summaries (
            id TEXT PRIMARY KEY,
            summary_en TEXT,
            summary_ko TEXT,
            related_papers TEXT,
            FOREIGN KEY (id) REFERENCES papers (id)
        )
        ''')
        # 인용 관계 테이블 (Private DB에 저장)
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS citations (
            source_paper_id TEXT,
            target_paper_id TEXT,
            target_title TEXT,
            target_arxiv_id TEXT,
            direction TEXT,
            PRIMARY KEY (source_paper_id, target_paper_id, direction)
        )
        ''')
        conn.commit()
    logging.info(f"Private database '{PRIVATE_DB_PATH}' initialized.")


class RateLimitException(Exception):
    """API Rate Limit(429) 발생 시 재시도를 위한 커스텀 예외"""
    pass


# --- 체크포인트 관리 ---
def load_checkpoint():
    """이전 실행 상태를 로드합니다."""
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, 'r') as f:
            return json.load(f)
    return {'processed_keywords': [], 'processed_paper_ids': []}


def save_checkpoint(processed_keywords, processed_paper_ids):
    """현재 실행 상태를 저장합니다."""
    with open(CHECKPOINT_PATH, 'w') as f:
        json.dump({
            'processed_keywords': list(processed_keywords),
            'processed_paper_ids': list(processed_paper_ids)
        }, f)


# --- API 호출 함수 (배치 버전) ---
@retry(
    wait=wait_exponential(multiplier=2, min=5, max=60),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type(RateLimitException)
)
def get_batch_paper_info_with_citations(arxiv_ids):
    """Semantic Scholar API를 배치로 호출하여 여러 논문의 정보를 가져옵니다."""
    if not arxiv_ids:
        return {}

    logging.info(f"Requesting info for {len(arxiv_ids)} papers from Semantic Scholar.")
    try:
        headers = {'x-api-key': SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}
        params = {
            'fields': 'citationCount,references.paperId,references.title,references.externalIds,citations.paperId,citations.title,citations.externalIds'
        }
        # API는 "arXiv:" 접두사를 요구합니다.
        s2_ids = [f"arXiv:{id}" for id in arxiv_ids]

        response = requests.post(S2_BATCH_API_URL, headers=headers, params=params, json={"ids": s2_ids}, timeout=30)

        # Rate limit 준수를 위한 대기
        time.sleep(API_DELAY_SECONDS)

        if response.status_code == 200:
            data = response.json()
            results = {}
            for i, paper_data in enumerate(data):
                arxiv_id = arxiv_ids[i]
                if paper_data:  # API가 일부 ID에 대해 null을 반환할 수 있음
                    # References
                    references = []
                    for ref in paper_data.get('references', []) or []:
                        if ref and ref.get('paperId'):
                            arxiv_ext_id = ref.get('externalIds', {}).get('ArXiv')
                            references.append({
                                'paper_id': ref['paperId'],
                                'title': ref.get('title'),
                                'arxiv_id': arxiv_ext_id
                            })
                    # Citations
                    citations = []
                    for cit in paper_data.get('citations', []) or []:
                        if cit and cit.get('paperId'):
                            arxiv_ext_id = cit.get('externalIds', {}).get('ArXiv')
                            citations.append({
                                'paper_id': cit['paperId'],
                                'title': cit.get('title'),
                                'arxiv_id': arxiv_ext_id
                            })
                    results[arxiv_id] = {
                        'citation_count': paper_data.get('citationCount', 0),
                        'references': references,
                        'citations': citations
                    }
                else:
                    results[arxiv_id] = {'citation_count': 0, 'references': [], 'citations': []}
            return results

        elif response.status_code == 429:
            logging.warning(f"Rate limit hit for batch. Retrying with exponential backoff...")
            time.sleep(10)  # 추가 대기
            raise RateLimitException("API rate limit exceeded.")

        else:
            logging.error(f"S2 API batch error: {response.status_code} - {response.text}")
            return {arxiv_id: {'citation_count': 0, 'references': [], 'citations': []} for arxiv_id in arxiv_ids}

    except requests.exceptions.RequestException as e:
        logging.error(f"Network exception for batch request: {e}")
        return {arxiv_id: {'citation_count': 0, 'references': [], 'citations': []} for arxiv_id in arxiv_ids}


# --- arXiv 논문 스크래핑 ---
def fetch_papers_by_keyword(keyword, max_results=250):
    """지정된 키워드로 논문을 검색하고 관련도 순으로 정렬합니다."""
    logging.info(f"Fetching {max_results} papers for keyword: '{keyword}'")

    query = f'all:"{keyword}"'

    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    try:
        results = list(client.results(search))
        logging.info(f"Successfully fetched {len(results)} papers for '{keyword}'.")
        return results
    except Exception as e:
        logging.error(f"Error fetching papers for keyword '{keyword}': {e}")
        return []

def insert_papers_batch(papers_batch, public_conn, private_conn):
    """논문 배치 데이터를 데이터베이스에 삽입하고 FAISS용 데이터를 반환합니다."""
    papers_info = get_batch_paper_info_with_citations([p['id_versionless'] for p in papers_batch])
    
    new_vectors = []
    new_paper_ids_for_faiss = []
    processed_ids = set()

    public_cursor = public_conn.cursor()
    private_cursor = private_conn.cursor()

    for paper_data in papers_batch:
        paper_id = paper_data['id_raw']
        id_versionless = paper_data['id_versionless']
        info = papers_info.get(id_versionless, {'citation_count': 0, 'references': [], 'citations': []})

        try:
            public_cursor.execute(
                "INSERT INTO papers (id, title, published_date, primary_category, categories, pdf_link, year, citation_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (paper_id, paper_data['title'], paper_data['published_date'], paper_data['primary_category'],
                 paper_data['categories'], paper_data['pdf_link'], paper_data['year'], info['citation_count'])
            )

            for author in paper_data['authors']:
                public_cursor.execute(
                    "INSERT OR IGNORE INTO authors (paper_id, author_name) VALUES (?, ?)",
                    (paper_id, str(author))
                )

            # 인용 관계 저장 (References)
            for ref in info['references']:
                private_cursor.execute(
                    "INSERT OR IGNORE INTO citations (source_paper_id, target_paper_id, target_title, target_arxiv_id, direction) VALUES (?, ?, ?, ?, ?)",
                    (paper_id, ref['paper_id'], ref.get('title'), ref.get('arxiv_id'), 'references')
                )

            # 인용 관계 저장 (Citations)
            for cit in info['citations']:
                private_cursor.execute(
                    "INSERT OR IGNORE INTO citations (source_paper_id, target_paper_id, target_title, target_arxiv_id, direction) VALUES (?, ?, ?, ?, ?)",
                    (paper_id, cit['paper_id'], cit.get('title'), cit.get('arxiv_id'), 'cited_by')
                )
            
            summary_ko = f"[번역 예정] {paper_data['summary_en'][:100]}..."
            related_papers = json.dumps([])
            private_cursor.execute(
                "INSERT OR IGNORE INTO summaries (id, summary_en, summary_ko, related_papers) VALUES (?, ?, ?, ?)",
                (paper_id, paper_data['summary_en'], summary_ko, related_papers)
            )

            if embedding_model:
                embedding = embedding_model.encode([paper_data['title']], [paper_data['summary_en']])[0]
                new_vectors.append(embedding)
                new_paper_ids_for_faiss.append(paper_id)

            processed_ids.add(id_versionless)

        except sqlite3.IntegrityError:
            logging.warning(f"Integrity error for paper ID: {paper_id}, skipping batch entry.")
            processed_ids.add(id_versionless) # 이미 처리된 것으로 간주
            continue

    public_conn.commit()
    private_conn.commit()

    return processed_ids, new_vectors, new_paper_ids_for_faiss


def build_faiss_index(vector_data, paper_ids_for_faiss, append=False):
    """FAISS 인덱스를 빌드하거나 업데이트합니다."""
    if not vector_data:
        logging.warning("No new vector data to build FAISS index.")
        return

    vectors = np.array(vector_data).astype('float32')
    faiss.normalize_L2(vectors)
    dimension = vectors.shape[1]

    if append and os.path.exists(FAISS_INDEX_PATH):
        logging.info(f"Appending {len(vectors)} new vectors to existing FAISS index.")
        index = faiss.read_index(FAISS_INDEX_PATH)
        index.add(vectors)
    else:
        logging.info(f"Building new FAISS index with {len(vectors)} vectors.")
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)

    faiss.write_index(index, FAISS_INDEX_PATH)

    # ID 맵 업데이트
    if append and os.path.exists(f"{FAISS_INDEX_PATH}.map"):
         with open(f"{FAISS_INDEX_PATH}.map", 'r') as f:
            existing_ids = json.load(f)
         paper_ids_for_faiss = existing_ids + paper_ids_for_faiss
    
    with open(f"{FAISS_INDEX_PATH}.map", 'w') as f:
        json.dump(paper_ids_for_faiss, f)

    logging.info(f"FAISS index now contains {index.ntotal} vectors.")


def main():
    """메인 실행 함수"""
    # 확장된 키워드 목록 (10,000편 목표)
    keywords = [
        # 기존 키워드
        "Dynamic Inference", "Early Exiting", "Sample-level Early Exiting", "Token-level Early Exiting",
        "Confidence scores", "Consistency of predictions", "Early exit classifiers", "Output heads",
        "Linguistic information", "Future feature estimation", "Model confidence estimation",
        "Non-parametric decision-making", "Unified exit point", "Monotonic decrease in exit points",
        "SkipDecode", "Pipeline-level dynamic inference", "KV cache copying", "Large Language Models", "LLMs",
        "Transformer Architecture", "Auto-regressive decoding", "Key-Value Cache", "KV Cache",
        "Prefilling Stage", "Decoding Stage", "Input Compression", "Prompt Pruning", "Prompt Summary",
        "Soft Prompt-based Compression", "Retrieval-Augmented Generation", "RAG", "Skeleton-of-Thought",
        "Mixture-of-Experts", "MoE", "Multi-Query Attention", "Grouped-Query Attention", "MQA", "GQA",
        "Low-Complexity Attention", "State Space Model", "SSM", "Quantization", "Sparsification",
        "Weight Pruning", "Knowledge Distillation", "Speculative Decoding", "Offloading",
        "Kernel Fusion", "FlashAttention", "Continuous Batching", "PagedAttention",
        # 추가 키워드 - LLM/NLP 관련
        "GPT", "BERT", "Language Model Fine-tuning", "Instruction Tuning", "RLHF",
        "Chain-of-Thought", "In-Context Learning", "Few-Shot Learning", "Zero-Shot Learning",
        "Prompt Engineering", "Neural Machine Translation", "Text Generation",
        "Question Answering", "Summarization", "Sentiment Analysis",
        # 추가 키워드 - 딥러닝 최적화
        "Model Compression", "Neural Network Pruning", "Low-Rank Adaptation", "LoRA",
        "Adapter Tuning", "Parameter Efficient Fine-tuning", "PEFT", "Gradient Checkpointing",
        "Mixed Precision Training", "Distributed Training", "Model Parallelism", "Data Parallelism",
        "Pipeline Parallelism", "Tensor Parallelism", "DeepSpeed", "Megatron",
        # 추가 키워드 - 어텐션 메커니즘
        "Self-Attention", "Cross-Attention", "Sparse Attention", "Linear Attention",
        "Sliding Window Attention", "Local Attention", "Global Attention", "Longformer",
        "BigBird", "Performer", "Linformer", "Reformer",
        # 추가 키워드 - 추론 최적화
        "Inference Optimization", "Model Serving", "TensorRT", "ONNX Runtime",
        "Triton Inference Server", "vLLM", "Text Generation Inference", "Batched Inference",
        "Token Batching", "Request Scheduling", "Memory Management",
        # 추가 키워드 - 아키텍처
        "Encoder-Decoder", "Decoder-Only", "Causal Language Model", "Masked Language Model",
        "Vision Transformer", "ViT", "Multimodal Learning", "Vision-Language Model",
        "CLIP", "LLaVA", "GPT-4V", "Multimodal LLM"
    ]

    # 중복 제거
    keywords = list(dict.fromkeys(keywords))

    initialize_databases()

    # 체크포인트 로드
    checkpoint = load_checkpoint()
    processed_keywords = set(checkpoint['processed_keywords'])
    processed_paper_ids = set(checkpoint['processed_paper_ids'])

    logging.info(f"Resuming from checkpoint: {len(processed_keywords)} keywords, {len(processed_paper_ids)} papers processed.")

    public_conn = sqlite3.connect(PUBLIC_DB_PATH)
    private_conn = sqlite3.connect(PRIVATE_DB_PATH)

    total_new_papers = 0
    target_papers = 10000
    
    papers_to_process_batch = []
    
    try:
        for keyword in tqdm(keywords, desc="Processing keywords"):
            if keyword in processed_keywords:
                logging.info(f"Skipping already processed keyword: {keyword}")
                continue

            if len(processed_paper_ids) >= target_papers:
                logging.info(f"Target of {target_papers} papers reached. Stopping.")
                break
            
            arxiv_papers = fetch_papers_by_keyword(keyword, max_results=250)
            
            for paper in arxiv_papers:
                id_raw = paper.entry_id.split('/')[-1]
                id_versionless = id_raw.split('v')[0]
                
                if id_versionless in processed_paper_ids:
                    continue

                public_cursor = public_conn.cursor()
                public_cursor.execute("SELECT id FROM papers WHERE id LIKE ?", (f"{id_versionless}%",))
                if public_cursor.fetchone():
                    processed_paper_ids.add(id_versionless) # DB에 있지만 체크포인트에 없는 경우
                    continue
                
                papers_to_process_batch.append({
                    'id_raw': id_raw,
                    'id_versionless': id_versionless,
                    'title': paper.title,
                    'published_date': paper.published.isoformat(),
                    'primary_category': paper.primary_category,
                    'categories': ", ".join(paper.categories),
                    'pdf_link': paper.pdf_url,
                    'year': paper.published.year,
                    'summary_en': paper.summary,
                    'authors': paper.authors
                })
                
                # 배치 크기에 도달하면 처리
                if len(papers_to_process_batch) >= API_BATCH_SIZE:
                    logging.info(f"Processing a batch of {len(papers_to_process_batch)} papers.")
                    newly_processed_ids, new_vectors, new_faiss_ids = insert_papers_batch(papers_to_process_batch, public_conn, private_conn)
                    
                    if new_vectors:
                         build_faiss_index(new_vectors, new_faiss_ids, append=True)

                    processed_paper_ids.update(newly_processed_ids)
                    total_new_papers += len(newly_processed_ids)
                    logging.info(f"Progress: {total_new_papers} new papers added. Total in DB: {len(processed_paper_ids)}")
                    
                    papers_to_process_batch = []
                    save_checkpoint(list(processed_keywords), processed_paper_ids)

            processed_keywords.add(keyword)
            save_checkpoint(list(processed_keywords), processed_paper_ids)

        # 남은 논문 처리
        if papers_to_process_batch:
            logging.info(f"Processing final batch of {len(papers_to_process_batch)} papers.")
            newly_processed_ids, new_vectors, new_faiss_ids = insert_papers_batch(papers_to_process_batch, public_conn, private_conn)

            if new_vectors:
                build_faiss_index(new_vectors, new_faiss_ids, append=True)

            processed_paper_ids.update(newly_processed_ids)
            total_new_papers += len(newly_processed_ids)

        logging.info(f"Completed! Total papers in database: {len(processed_paper_ids)}")

    except KeyboardInterrupt:
        logging.info("Interrupted by user. Saving progress...")
        save_checkpoint(list(processed_keywords), processed_paper_ids)
    
    finally:
        public_conn.close()
        private_conn.close()


if __name__ == '__main__':
    main()
