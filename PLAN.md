# 시각화 개선 계획

## 사용자 요구사항

### Major
1. 검색된 논문들을 자동으로 카테고리화/클러스터링
2. 카테고리별로 다른 색상으로 벤다이어그램처럼 그룹 시각화
3. 그룹별 요약 및 키워드 추출
4. 연구주제, 문제, 방법론, 결과를 한눈에 볼 수 있는 시각화

### Minor
1. pyvis 툴팁에서 `<br>` 같은 HTML 태그 제거
2. 노드 클릭 시 해당 논문으로 스크롤

---

## 기술 선택

| 항목 | 선택 | 이유 |
|------|------|------|
| 클러스터링 | KMeans / DBSCAN / Louvain (UI에서 선택) | 유연성 제공 |
| 요약/키워드 | LLM API (Claude/OpenAI) | 고품질 요약 |
| 시각화 | Plotly | 인터랙티브, 줌/팬/선택 기능 |

---

## 구현 계획

### Phase 1: 클러스터링 모듈 구현
**파일**: `clustering.py` (신규)

```python
# 제공할 클러스터링 옵션
1. KMeans: 사용자가 클러스터 수 지정 (슬라이더)
2. DBSCAN: 자동 클러스터 수 결정, eps/min_samples 조절 가능
3. Louvain: 인용 관계 그래프 기반 커뮤니티 탐지
```

**구현 내용**:
- FAISS 인덱스에서 논문 임베딩 벡터 추출
- sklearn의 KMeans, DBSCAN 사용
- networkx + community 라이브러리로 Louvain 구현
- 각 논문에 cluster_id 할당

### Phase 2: LLM 요약 모듈 구현
**파일**: `summarizer.py` (신규)

```python
# 클러스터별 요약 생성
1. 클러스터 내 논문들의 abstract 수집
2. LLM API 호출하여 요약 생성:
   - 연구 주제 (Research Topic)
   - 해결하려는 문제 (Problem)
   - 방법론 (Methodology)
   - 주요 결과 (Results)
   - 대표 키워드 (Keywords)
```

**API 선택**:
- Claude API (anthropic 라이브러리)
- 또는 OpenAI API (openai 라이브러리)
- 환경변수로 API 키 관리

### Phase 3: Plotly 시각화 구현
**파일**: `app.py` 수정

```python
# Plotly scatter plot 구성
1. x, y: UMAP/t-SNE로 2D 축소된 임베딩 좌표
2. color: 클러스터별 색상
3. hover: 논문 제목, 저자, 인용수
4. click: 해당 논문 상세 정보로 스크롤
```

**시각화 요소**:
- 클러스터별 convex hull 또는 contour로 그룹 영역 표시
- 클러스터 중심에 요약 키워드 라벨 표시
- 사이드바에 클러스터별 요약 패널

### Phase 4: UI 통합
**파일**: `app.py` 수정

```
┌─────────────────────────────────────────────────────────┐
│  사이드바                                                │
│  ├─ 검색 키워드 입력                                     │
│  ├─ 검색 결과 수 (슬라이더)                              │
│  ├─ 클러스터링 방식 (라디오: KMeans/DBSCAN/Louvain)      │
│  ├─ 클러스터 수 (KMeans 선택 시)                         │
│  └─ LLM 요약 버튼                                        │
├─────────────────────────────────────────────────────────┤
│  메인 영역                                               │
│  ├─ Plotly 시각화 (클러스터별 색상, 그룹 영역)           │
│  ├─ 클러스터 요약 카드들 (연구주제/문제/방법론/결과)     │
│  └─ 논문 목록 (클러스터별 탭 또는 필터)                  │
└─────────────────────────────────────────────────────────┘
```

---

## 필요한 추가 라이브러리

```bash
uv pip install plotly umap-learn python-louvain anthropic
```

| 라이브러리 | 용도 |
|-----------|------|
| plotly | 인터랙티브 시각화 |
| umap-learn | 고차원 임베딩을 2D로 축소 |
| python-louvain | 커뮤니티 탐지 알고리즘 |
| anthropic | Claude API 호출 |

---

## 파일 구조 변경

```
arxiv-network-visualization/
├── app.py              # 메인 Streamlit 앱 (수정)
├── clustering.py       # 클러스터링 모듈 (신규)
├── summarizer.py       # LLM 요약 모듈 (신규)
├── visualization.py    # Plotly 시각화 모듈 (신규)
├── fetch_papers.py     # 논문 수집 (기존)
├── rebuild_index.py    # 인덱스 재빌드 (기존)
└── update_citations.py # 인용 정보 업데이트 (기존)
```

---

## 작업 순서

1. [ ] 추가 라이브러리 설치
2. [ ] `clustering.py` 구현
   - KMeans 클러스터링
   - DBSCAN 클러스터링
   - Louvain 커뮤니티 탐지
3. [ ] `summarizer.py` 구현
   - Claude API 연동
   - 클러스터별 요약 프롬프트
4. [ ] `visualization.py` 구현
   - UMAP 차원 축소
   - Plotly scatter plot
   - 클러스터 영역 표시
5. [ ] `app.py` 수정
   - UI 레이아웃 변경
   - 모듈 통합
6. [ ] Minor 수정사항 적용
   - 툴팁 정리
   - 클릭 이벤트

---

## 예상 결과물

검색 후 화면:
- **시각화**: 2D 공간에 논문들이 점으로 표시되고, 클러스터별로 다른 색상
- **그룹 영역**: 각 클러스터를 감싸는 반투명 영역
- **요약 카드**: 각 클러스터의 연구주제/문제/방법론/결과 요약
- **인터랙션**: 점 클릭 시 논문 상세 정보, 영역 클릭 시 해당 클러스터 필터링
