import streamlit as st
import streamlit.components.v1 as components
import sqlite3
import faiss
import numpy as np
import json
import logging
import os
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

# 새 모듈 import
from clustering import perform_clustering, get_cluster_info, get_paper_embeddings
from summarizer import create_summarizer, get_available_models, DEFAULT_MODEL
from visualization import create_network_visualization, get_cluster_color, CLUSTER_COLORS

# --- 로깅 설정 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 상수 정의 ---
PUBLIC_DB_PATH = 'papers.db'
PRIVATE_DB_PATH = 'papers_private.db'
FAISS_INDEX_PATH = 'arxiv_faiss.index'
FAISS_MAP_PATH = f"{FAISS_INDEX_PATH}.map"
SPECTER2_BASE_MODEL = 'allenai/specter2_base'
SPECTER2_ADAPTER = 'allenai/specter2'


# --- GPU 디바이스 설정 ---
def get_device():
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

    def encode_query(self, query):
        text = query + self.tokenizer.sep_token
        inputs = self.tokenizer(
            [text], padding=True, truncation=True,
            return_tensors="pt", return_token_type_ids=False, max_length=512
        ).to(self.device)

        with torch.no_grad():
            output = self.model(**inputs)
            embedding = output.last_hidden_state[:, 0, :].cpu().numpy()
        return embedding.astype('float32')


# --- 리소스 로드 ---
@st.cache_resource
def load_resources():
    try:
        index = faiss.read_index(FAISS_INDEX_PATH)
        device = get_device()
        model = Specter2Embedder(device=device)
        with open(FAISS_MAP_PATH, 'r') as f:
            id_map = json.load(f)
        logging.info("Successfully loaded resources.")
        return index, model, id_map
    except Exception as e:
        st.error(f"리소스 로딩 실패: {e}")
        return None, None, None


def search_papers(query, index, model, id_map, k=10):
    if not query or index is None or model is None:
        return []
    query_vector = model.encode_query(query)
    faiss.normalize_L2(query_vector)
    distances, indices = index.search(query_vector, k)
    return [id_map[i] for i in indices[0] if i < len(id_map)]


def get_paper_details(paper_ids):
    if not paper_ids:
        return []
    placeholders = ','.join('?' for _ in paper_ids)

    with sqlite3.connect(PUBLIC_DB_PATH) as public_conn, \
         sqlite3.connect(PRIVATE_DB_PATH) as private_conn:

        public_cursor = public_conn.cursor()
        query = f"""
        SELECT p.id, p.title, p.published_date, p.pdf_link,
               GROUP_CONCAT(a.author_name, ', ') as authors, p.citation_count
        FROM papers p
        LEFT JOIN authors a ON p.id = a.paper_id
        WHERE p.id IN ({placeholders})
        GROUP BY p.id
        """
        public_cursor.execute(query, paper_ids)
        public_results = {row[0]: row[1:] for row in public_cursor.fetchall()}

        private_cursor = private_conn.cursor()
        query_private = f"SELECT id, summary_en, summary_ko FROM summaries WHERE id IN ({placeholders})"
        private_cursor.execute(query_private, paper_ids)
        private_results = {row[0]: row[1:] for row in private_cursor.fetchall()}

    detailed_results = []
    for paper_id in paper_ids:
        public_data = public_results.get(paper_id)
        private_data = private_results.get(paper_id)
        if public_data:
            title, published_date, pdf_link, authors, citation_count = public_data
            summary_en, summary_ko = private_data if private_data else ("N/A", "N/A")
            detailed_results.append({
                "id": paper_id,
                "title": title,
                "published_date": published_date,
                "pdf_link": pdf_link,
                "authors": authors or "",
                "citation_count": citation_count or 0,
                "summary_en": summary_en,
                "summary_ko": summary_ko,
            })
    return detailed_results


def get_citation_relations(paper_ids):
    if not paper_ids:
        return []
    placeholders = ','.join('?' for _ in paper_ids)
    with sqlite3.connect(PRIVATE_DB_PATH) as conn:
        cursor = conn.cursor()
        query = f"""
        SELECT source_paper_id, target_paper_id, target_title, target_arxiv_id, direction
        FROM citations WHERE source_paper_id IN ({placeholders})
        """
        cursor.execute(query, paper_ids)
        return cursor.fetchall()


# --- Streamlit UI ---
st.set_page_config(page_title="arXiv 논문 네트워크 시각화", layout="wide")

st.markdown("""
<style>
.cluster-card {
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
    background: white;
    box-shadow: 0 2px 8px rgba(0,0,0,0.1);
}
.paper-item {
    padding: 8px 0;
    border-bottom: 1px solid #eee;
}
.paper-item:last-child {
    border-bottom: none;
}
</style>
""", unsafe_allow_html=True)

st.title("arXiv 논문 네트워크 시각화")

# 리소스 로드
faiss_index, embedding_model, paper_id_map = load_resources()

# --- 사이드바 ---
with st.sidebar:
    st.header("검색 설정")
    search_query = st.text_input("키워드 입력:", placeholder="예: large language model")
    num_results = st.slider("검색 결과 수:", min_value=10, max_value=100, value=30)

    st.markdown("---")
    st.header("클러스터링 설정")

    clustering_method = st.selectbox(
        "클러스터링 방법:",
        options=['kmeans', 'dbscan', 'louvain'],
        format_func=lambda x: {
            'kmeans': 'KMeans (클러스터 수 지정)',
            'dbscan': 'DBSCAN (자동 클러스터)',
            'louvain': 'Louvain (인용 기반)'
        }[x]
    )

    if clustering_method == 'kmeans':
        n_clusters = st.slider("클러스터 수:", min_value=2, max_value=10, value=5)
    elif clustering_method == 'dbscan':
        eps = st.slider("eps (이웃 반경):", min_value=0.1, max_value=2.0, value=0.5, step=0.1)
        min_samples = st.slider("min_samples:", min_value=2, max_value=10, value=3)

    st.markdown("---")
    st.header("LLM 요약 설정")

    gemini_models = get_available_models()
    selected_model = st.selectbox(
        "Gemini 모델:",
        options=list(gemini_models.keys()),
        format_func=lambda x: gemini_models[x],
        index=list(gemini_models.keys()).index(DEFAULT_MODEL) if DEFAULT_MODEL in gemini_models else 0
    )

    generate_summary = st.button("클러스터 요약 생성", type="primary")

# --- 메인 영역 ---
if search_query and faiss_index:
    with st.spinner("논문을 검색 중입니다..."):
        found_paper_ids = search_papers(search_query, faiss_index, embedding_model, paper_id_map, k=num_results)

        if found_paper_ids:
            paper_details = get_paper_details(found_paper_ids)
            citation_relations = get_citation_relations(found_paper_ids)

            st.subheader(f"'{search_query}' 검색 결과: {len(paper_details)}편")

            # 클러스터링 수행
            with st.spinner("클러스터링 중..."):
                kwargs = {}
                if clustering_method == 'kmeans':
                    kwargs['n_clusters'] = n_clusters
                elif clustering_method == 'dbscan':
                    kwargs['eps'] = eps
                    kwargs['min_samples'] = min_samples

                labels, valid_paper_ids = perform_clustering(
                    found_paper_ids,
                    faiss_index,
                    paper_id_map,
                    method=clustering_method,
                    citation_relations=citation_relations,
                    **kwargs
                )

                # 클러스터 정보 생성
                cluster_info = get_cluster_info(labels, valid_paper_ids, paper_details)

            # 세션 상태에 요약 저장
            if 'cluster_summaries' not in st.session_state:
                st.session_state.cluster_summaries = {}

            # LLM 요약 생성
            if generate_summary:
                summarizer = create_summarizer(model_name=selected_model)
                if summarizer:
                    with st.spinner("LLM으로 클러스터 요약 생성 중..."):
                        st.session_state.cluster_summaries = summarizer.summarize_all_clusters(cluster_info)
                        st.success("요약 생성 완료!")
                else:
                    st.error("GEMINI_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")

            # 네트워크 시각화 생성
            st.markdown("### 논문 네트워크 시각화")
            st.caption("왼쪽 상단 범례를 클릭하여 클러스터 필터링 | 노드 더블클릭: PDF 열기")

            with st.spinner("네트워크 시각화 생성 중..."):
                network_html = create_network_visualization(
                    papers=paper_details,
                    citation_relations=citation_relations,
                    labels=labels,
                    paper_ids=valid_paper_ids,
                    cluster_summaries=st.session_state.cluster_summaries,
                    height="600px"
                )

                # PyVis 네트워크 표시
                components.html(network_html, height=620, scrolling=True)

            # 클러스터 요약 카드 표시
            if st.session_state.cluster_summaries:
                st.markdown("### 클러스터 요약")

                cols = st.columns(min(3, len([c for c in cluster_info.keys() if c != -1])))
                col_idx = 0

                for cluster_id in sorted(cluster_info.keys()):
                    if cluster_id == -1:
                        continue

                    summary = st.session_state.cluster_summaries.get(cluster_id, {})
                    info = cluster_info[cluster_id]
                    color = get_cluster_color(cluster_id)

                    with cols[col_idx % len(cols)]:
                        st.markdown(f"""
                        <div class="cluster-card" style="border-left: 4px solid {color};">
                            <h4 style="color: {color}; margin: 0;">Cluster {cluster_id}</h4>
                            <p style="color: #666; font-size: 12px;">{info['count']} papers | Avg. Citations: {info['avg_citations']:.1f}</p>
                            <p><strong>Research Topic:</strong><br>{summary.get('research_topic', '-')}</p>
                            <p><strong>Problem:</strong><br><span style="font-size: 14px; color: #666;">{summary.get('problem', '-')}</span></p>
                            <p><strong>Methodology:</strong><br><span style="font-size: 14px; color: #666;">{summary.get('methodology', '-')}</span></p>
                            <p><strong>Results:</strong><br><span style="font-size: 14px; color: #666;">{summary.get('results', '-')}</span></p>
                            <p><strong>Keywords:</strong><br>
                            {''.join([f'<span style="background: {color}22; color: {color}; padding: 2px 8px; border-radius: 12px; font-size: 12px; margin: 2px; display: inline-block;">{kw}</span>' for kw in summary.get('keywords', [])])}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    col_idx += 1

            # 클러스터별 논문 목록
            st.markdown("---")
            st.markdown("### 클러스터별 논문 목록")

            # 클러스터 선택 탭
            cluster_tabs = st.tabs([f"Cluster {cid} ({info['count']}편)" for cid, info in sorted(cluster_info.items()) if cid != -1])

            for tab_idx, (cluster_id, info) in enumerate([(cid, info) for cid, info in sorted(cluster_info.items()) if cid != -1]):
                with cluster_tabs[tab_idx]:
                    color = get_cluster_color(cluster_id)

                    for paper_id in info['papers']:
                        paper = next((p for p in paper_details if p['id'] == paper_id), None)
                        if paper:
                            with st.container():
                                col1, col2 = st.columns([5, 1])
                                with col1:
                                    st.markdown(f"**[{paper['title']}]({paper['pdf_link']})**")
                                    authors = paper.get('authors', '')
                                    if authors and len(authors) > 100:
                                        authors = authors[:100] + '...'
                                    st.caption(f"Authors: {authors}")
                                with col2:
                                    st.metric("Citations", paper.get('citation_count', 0))

                                st.caption(f"Published: {paper.get('published_date', '')[:10]}")

                                with st.expander("Abstract"):
                                    st.write(paper.get('summary_en', 'N/A'))
                                st.markdown("---")

        else:
            st.warning("관련 논문을 찾을 수 없습니다.")

elif not faiss_index:
    st.info("검색을 시작하려면 먼저 데이터를 준비해야 합니다.")
    st.code("python fetch_papers.py", language="bash")

    if os.path.exists(PUBLIC_DB_PATH):
        with sqlite3.connect(PUBLIC_DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM papers")
            count = cursor.fetchone()[0]
            st.info(f"현재 DB에 {count}편의 논문이 있습니다.")
else:
    st.info("키워드를 입력하고 Enter를 누르면 관련 논문을 검색합니다.")
