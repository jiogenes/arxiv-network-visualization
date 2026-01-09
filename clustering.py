"""
논문 클러스터링 모듈
KMeans, DBSCAN, Louvain 알고리즘 지원
"""
import numpy as np
import faiss
import json
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
import networkx as nx
import community as community_louvain
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 상수 ---
FAISS_INDEX_PATH = 'arxiv_faiss.index'
FAISS_MAP_PATH = f"{FAISS_INDEX_PATH}.map"


def get_paper_embeddings(paper_ids: list, index, id_map: list) -> np.ndarray:
    """
    논문 ID 목록에 해당하는 임베딩 벡터를 FAISS 인덱스에서 추출합니다.

    Args:
        paper_ids: 논문 ID 목록
        index: FAISS 인덱스
        id_map: 인덱스 ID → 논문 ID 매핑

    Returns:
        논문 임베딩 벡터 배열 (N x D)
    """
    # id_map의 역매핑 생성 (paper_id → index)
    paper_to_idx = {pid: idx for idx, pid in enumerate(id_map)}

    embeddings = []
    valid_paper_ids = []

    for paper_id in paper_ids:
        if paper_id in paper_to_idx:
            idx = paper_to_idx[paper_id]
            # FAISS에서 벡터 추출
            vector = index.reconstruct(idx)
            embeddings.append(vector)
            valid_paper_ids.append(paper_id)

    if not embeddings:
        return np.array([]), []

    return np.array(embeddings), valid_paper_ids


def cluster_kmeans(embeddings: np.ndarray, n_clusters: int = 5) -> np.ndarray:
    """
    KMeans 클러스터링을 수행합니다.

    Args:
        embeddings: 논문 임베딩 벡터 배열 (N x D)
        n_clusters: 클러스터 수

    Returns:
        각 논문의 클러스터 라벨 배열
    """
    if len(embeddings) < n_clusters:
        n_clusters = max(1, len(embeddings))

    # 정규화
    scaler = StandardScaler()
    scaled_embeddings = scaler.fit_transform(embeddings)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_embeddings)

    logging.info(f"KMeans: {n_clusters}개 클러스터로 {len(embeddings)}개 논문 분류")
    return labels


def cluster_dbscan(embeddings: np.ndarray, eps: float = 0.5, min_samples: int = 3) -> np.ndarray:
    """
    DBSCAN 클러스터링을 수행합니다.
    밀도 기반으로 자동으로 클러스터 수를 결정합니다.

    Args:
        embeddings: 논문 임베딩 벡터 배열 (N x D)
        eps: 이웃 반경
        min_samples: 최소 샘플 수

    Returns:
        각 논문의 클러스터 라벨 배열 (-1은 노이즈)
    """
    # 정규화
    scaler = StandardScaler()
    scaled_embeddings = scaler.fit_transform(embeddings)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine')
    labels = dbscan.fit_predict(scaled_embeddings)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    logging.info(f"DBSCAN: {n_clusters}개 클러스터 발견, {n_noise}개 노이즈")
    return labels


def cluster_louvain(paper_ids: list, citation_relations: list) -> np.ndarray:
    """
    Louvain 알고리즘으로 인용 관계 기반 커뮤니티를 탐지합니다.

    Args:
        paper_ids: 논문 ID 목록
        citation_relations: 인용 관계 리스트 [(source, target, ...), ...]

    Returns:
        각 논문의 커뮤니티 라벨 배열
    """
    # 그래프 생성
    G = nx.Graph()
    G.add_nodes_from(paper_ids)

    # 인용 관계를 엣지로 추가
    paper_id_set = set(paper_ids)
    for relation in citation_relations:
        source_id = relation[0]
        target_arxiv_id = relation[3] if len(relation) > 3 else None

        if target_arxiv_id and target_arxiv_id in paper_id_set:
            G.add_edge(source_id, target_arxiv_id)

    # 연결이 없는 경우 처리
    if G.number_of_edges() == 0:
        logging.warning("Louvain: 인용 관계가 없어서 단일 클러스터로 처리")
        return np.zeros(len(paper_ids), dtype=int)

    # Louvain 커뮤니티 탐지
    partition = community_louvain.best_partition(G)

    # 논문 ID 순서대로 라벨 배열 생성
    labels = np.array([partition.get(pid, -1) for pid in paper_ids])

    n_communities = len(set(partition.values()))
    logging.info(f"Louvain: {n_communities}개 커뮤니티 발견")

    return labels


def perform_clustering(
    paper_ids: list,
    index,
    id_map: list,
    method: str = 'kmeans',
    citation_relations: list = None,
    **kwargs
) -> tuple:
    """
    지정된 방법으로 클러스터링을 수행합니다.

    Args:
        paper_ids: 논문 ID 목록
        index: FAISS 인덱스
        id_map: 인덱스 ID → 논문 ID 매핑
        method: 클러스터링 방법 ('kmeans', 'dbscan', 'louvain')
        citation_relations: 인용 관계 (Louvain용)
        **kwargs: 각 알고리즘별 파라미터

    Returns:
        (labels, valid_paper_ids): 클러스터 라벨과 유효한 논문 ID 목록
    """
    if method == 'louvain':
        if citation_relations is None:
            raise ValueError("Louvain 클러스터링에는 citation_relations가 필요합니다.")
        labels = cluster_louvain(paper_ids, citation_relations)
        return labels, paper_ids

    # 임베딩 기반 클러스터링 (KMeans, DBSCAN)
    embeddings, valid_paper_ids = get_paper_embeddings(paper_ids, index, id_map)

    if len(embeddings) == 0:
        logging.warning("클러스터링할 임베딩이 없습니다.")
        return np.array([]), []

    if method == 'kmeans':
        n_clusters = kwargs.get('n_clusters', 5)
        labels = cluster_kmeans(embeddings, n_clusters=n_clusters)
    elif method == 'dbscan':
        eps = kwargs.get('eps', 0.5)
        min_samples = kwargs.get('min_samples', 3)
        labels = cluster_dbscan(embeddings, eps=eps, min_samples=min_samples)
    else:
        raise ValueError(f"알 수 없는 클러스터링 방법: {method}")

    return labels, valid_paper_ids


def get_cluster_info(labels: np.ndarray, paper_ids: list, papers: list) -> dict:
    """
    클러스터별 논문 정보를 정리합니다.

    Args:
        labels: 클러스터 라벨 배열
        paper_ids: 논문 ID 목록
        papers: 논문 상세 정보 리스트

    Returns:
        클러스터별 정보 딕셔너리
    """
    # paper_id → paper 매핑
    paper_dict = {p['id']: p for p in papers}

    clusters = {}
    for label, paper_id in zip(labels, paper_ids):
        label = int(label)
        if label not in clusters:
            clusters[label] = {
                'papers': [],
                'titles': [],
                'abstracts': [],
                'citation_counts': []
            }

        paper = paper_dict.get(paper_id, {})
        clusters[label]['papers'].append(paper_id)
        clusters[label]['titles'].append(paper.get('title', ''))
        clusters[label]['abstracts'].append(paper.get('summary_en', ''))
        clusters[label]['citation_counts'].append(paper.get('citation_count', 0))

    # 클러스터별 통계 추가
    for label, info in clusters.items():
        info['count'] = len(info['papers'])
        info['avg_citations'] = np.mean(info['citation_counts']) if info['citation_counts'] else 0

    return clusters
