# arXiv 논문 검색 및 시각화

주요 키워드를 바탕으로 arXiv에서 관련 논문을 검색하고, Semantic Scholar API를 통해 얻은 피인용수 정보를 함께 표시해주는 웹 애플리케이션입니다. Streamlit을 사용하여 간단한 UI를 제공하며, FAISS를 이용한 벡터 검색으로 내용의 관련성이 높은 문서를 찾습니다.

## 주요 기능

- **키워드 기반 검색:** 사용자가 입력한 여러 키워드에 대해 관련성 높은 논문을 arXiv에서 검색합니다.
- **피인용수 정보:** Semantic Scholar API와 연동하여 각 논문의 피인용수(citation count)를 가져옵니다.
- **관련도/인용수 정렬:** 검색 결과를 내용 관련도 또는 피인용수 순으로 정렬하여 볼 수 있습니다.
- **벡터 검색:** `sentence-transformers`와 `FAISS`를 사용하여 빠르고 의미적으로 유사한 논문을 검색합니다.
- **간단한 실행 환경:** `uv`와 `.env` 파일을 통해 쉽게 환경을 설정하고 실행할 수 있습니다.

## 설치 및 실행 방법

### 1. 저장소 복제

```bash
git clone https://github.com/your-username/arxiv-network-visualization.git
cd arxiv-network-visualization
```

### 2. 가상환경 설정 및 패키지 설치

이 프로젝트는 `uv`를 사용하여 Python 환경을 관리합니다.

```bash
# uv를 사용하여 가상환경 생성
uv venv

# 가상환경 활성화
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate

# requirements.txt 파일로부터 패키지 설치
uv pip install -r requirements.txt
```

### 3. Semantic Scholar API 키 설정

피인용수 정보를 정상적으로 가져오려면 Semantic Scholar API 키가 필요합니다.

1.  **[Semantic Scholar API 페이지](https://www.semanticscholar.org/product/api)**에 방문하여 API 키를 발급받으세요.
2.  프로젝트 루트 디렉토리에 `.env.example` 파일을 복사하여 `.env` 파일을 생성합니다.
3.  `.env` 파일을 열고 발급받은 API 키를 입력합니다.

    ```dotenv
    # .env 파일 내용
    SEMANTIC_SCHOLAR_API_KEY="YOUR_API_KEY_HERE"
    ```

### 4. 데이터베이스 구축

앱을 실행하기 전에, 키워드 검색을 통해 논문 데이터를 수집하고 검색 인덱스를 생성해야 합니다.

```bash
python fetch_papers.py
```

- 이 스크립트는 `keywords` 목록에 있는 모든 키워드에 대해 논문을 검색하고, 각 논문의 피인용수를 조회하여 데이터베이스(`papers.db`)와 FAISS 인덱스(`arxiv_faiss.index`)를 생성합니다.
- **참고:** 논문 데이터가 많을 경우 시간이 다소 소요될 수 있습니다. (논문 1개당 약 1초의 API 딜레이)

### 5. 애플리케이션 실행

데이터베이스 구축이 완료되면, Streamlit 앱을 실행할 수 있습니다.

```bash
streamlit run app.py
```

이제 웹 브라우저가 열리며 검색 화면이 나타납니다. 원하는 키워드를 입력하여 논문을 검색하고, '관련성' 또는 '인용수' 기준으로 결과를 정렬해볼 수 있습니다.
