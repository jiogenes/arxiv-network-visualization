"""
PyVis 기반 논문 네트워크 시각화 모듈
인용 관계를 엣지로 표시하고, 클러스터별로 노드 색상 구분
검색 결과 외 인용된 논문은 회색으로 표시
"""
import numpy as np
from pyvis.network import Network
import logging
import tempfile
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 클러스터별 색상 팔레트
CLUSTER_COLORS = [
    '#4A90D9',  # 파랑
    '#E74C3C',  # 빨강
    '#2ECC71',  # 초록
    '#F39C12',  # 주황
    '#9B59B6',  # 보라
    '#1ABC9C',  # 청록
    '#E91E63',  # 분홍
    '#00BCD4',  # 시안
    '#FF5722',  # 딥 오렌지
    '#795548',  # 갈색
    '#607D8B',  # 블루 그레이
    '#8BC34A',  # 라임
]

# 외부 논문 (인용 관계에만 있는 논문) 색상
EXTERNAL_PAPER_COLOR = '#CCCCCC'


def get_cluster_color(cluster_id: int) -> str:
    """클러스터 ID에 해당하는 색상 반환"""
    if cluster_id == -1:
        return '#AAAAAA'  # 노이즈는 회색
    return CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]


def create_network_visualization(
    papers: list,
    citation_relations: list,
    labels: np.ndarray = None,
    paper_ids: list = None,
    cluster_summaries: dict = None,
    height: str = "700px",
    width: str = "100%"
) -> str:
    """
    PyVis를 사용하여 논문 네트워크 시각화를 생성합니다.
    """
    # 네트워크 생성
    net = Network(
        height=height,
        width=width,
        bgcolor="#ffffff",
        font_color="#333333",
        directed=True,
        select_menu=False,
        filter_menu=False
    )

    # 물리 엔진 설정 - 더 넓게 퍼지도록
    net.barnes_hut(
        gravity=-5000,
        central_gravity=0.2,
        spring_length=200,
        spring_strength=0.008,
        damping=0.09
    )

    # paper_id → cluster_id 매핑 생성
    paper_to_cluster = {}
    if labels is not None and paper_ids is not None:
        for pid, label in zip(paper_ids, labels):
            paper_to_cluster[pid] = int(label)

    # paper_id → paper 매핑 (검색 결과)
    paper_dict = {p['id']: p for p in papers}
    search_result_ids = set(paper_dict.keys())

    # 클러스터별 노드 정보 수집 (범례용)
    cluster_nodes = {}

    # 외부 논문 (인용 관계에 있지만 검색 결과에 없는 논문) 수집
    external_papers = {}
    for relation in citation_relations:
        target_arxiv_id = relation[3] if len(relation) > 3 else None
        target_title = relation[2] if len(relation) > 2 else None

        if target_arxiv_id and target_arxiv_id not in search_result_ids:
            if target_arxiv_id not in external_papers:
                external_papers[target_arxiv_id] = {
                    'id': target_arxiv_id,
                    'title': target_title or target_arxiv_id,
                    'is_external': True
                }

    # 검색 결과 논문 노드 추가
    for paper in papers:
        paper_id = paper['id']
        title = paper.get('title', 'Unknown')
        authors = paper.get('authors', '')
        citations = paper.get('citation_count', 0)
        published = paper.get('published_date', '')[:10]
        pdf_link = paper.get('pdf_link', '')

        # 클러스터 색상
        cluster_id = paper_to_cluster.get(paper_id, -1)
        color = get_cluster_color(cluster_id)

        # 클러스터별 노드 수집
        if cluster_id not in cluster_nodes:
            cluster_nodes[cluster_id] = []
        cluster_nodes[cluster_id].append(paper_id)

        # 클러스터 키워드 (있으면)
        cluster_keywords = ""
        if cluster_summaries and cluster_id in cluster_summaries:
            keywords = cluster_summaries[cluster_id].get('keywords', [])
            if keywords:
                cluster_keywords = f"<br><b>Cluster Keywords:</b> {', '.join(keywords[:3])}"

        # 노드 크기 (인용수 기반) - 더 크게
        size = min(50, max(25, 25 + np.log1p(citations) * 5))

        # 툴팁 (title 속성)
        tooltip = (
            f"<b>{title}</b><br>"
            f"<b>Authors:</b> {authors[:100]}{'...' if len(authors) > 100 else ''}<br>"
            f"<b>Published:</b> {published}<br>"
            f"<b>Citations:</b> {citations}<br>"
            f"<b>Cluster:</b> {cluster_id if cluster_id != -1 else 'Uncategorized'}"
            f"{cluster_keywords}"
        )

        # 라벨 (제목 축약)
        label = title[:30] + "..." if len(title) > 30 else title

        net.add_node(
            paper_id,
            label=label,
            title=tooltip,
            color=color,  # 단순 색상 문자열 사용
            size=size,
            font={'size': 12, 'color': '#333333', 'face': 'arial'},
            borderWidth=3,
            borderWidthSelected=5,
            url=pdf_link,
            group=f"cluster_{cluster_id}",
            cluster_id=cluster_id  # 클러스터 ID 저장
        )

    # 외부 논문 노드 추가 (회색)
    for ext_id, ext_paper in external_papers.items():
        title = ext_paper.get('title', ext_id)
        label = title[:25] + "..." if len(title) > 25 else title

        tooltip = (
            f"<b>{title}</b><br>"
            f"<i>(검색 결과 외 인용 논문)</i><br>"
            f"<b>arXiv ID:</b> {ext_id}"
        )

        arxiv_link = f"https://arxiv.org/abs/{ext_id}"

        # 외부 논문 노드 수집
        if 'external' not in cluster_nodes:
            cluster_nodes['external'] = []
        cluster_nodes['external'].append(ext_id)

        net.add_node(
            ext_id,
            label=label,
            title=tooltip,
            color=EXTERNAL_PAPER_COLOR,  # 단순 색상 문자열 사용
            size=15,
            font={'size': 9, 'color': '#888888', 'face': 'arial'},
            borderWidth=1,
            borderWidthSelected=3,
            url=arxiv_link,
            group="external",
            cluster_id="external"  # 외부 논문 표시
        )

    # 인용 관계를 엣지로 추가
    edge_count = 0
    all_node_ids = search_result_ids | set(external_papers.keys())

    for relation in citation_relations:
        source_id = relation[0]
        target_arxiv_id = relation[3] if len(relation) > 3 else None
        direction = relation[4] if len(relation) > 4 else 'reference'

        if source_id in search_result_ids and target_arxiv_id and target_arxiv_id in all_node_ids:
            is_external_edge = target_arxiv_id in external_papers
            edge_color = '#DDDDDD' if is_external_edge else '#AAAAAA'
            edge_width = 1 if is_external_edge else 2

            if direction == 'reference':
                net.add_edge(source_id, target_arxiv_id, arrows='to', color=edge_color, width=edge_width)
            else:
                net.add_edge(target_arxiv_id, source_id, arrows='to', color=edge_color, width=edge_width)
            edge_count += 1

    logging.info(f"네트워크 생성: {len(papers)}개 검색 결과 + {len(external_papers)}개 외부 논문, {edge_count}개 엣지")

    # HTML 생성
    html = net.generate_html()

    # 범례 및 필터링 스크립트 (노드에서 직접 클러스터 정보 추출)
    legend_and_filter_script = f"""
    <style>
    #cluster-legend {{
        position: absolute;
        top: 10px;
        left: 10px;
        background: rgba(255,255,255,0.95);
        padding: 12px;
        border-radius: 8px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.15);
        z-index: 1000;
        max-width: 300px;
    }}
    .legend-item {{
        display: flex;
        align-items: center;
        padding: 6px 10px;
        margin: 4px 0;
        border-radius: 20px;
        cursor: pointer;
        transition: all 0.2s;
        border: 2px solid transparent;
    }}
    .legend-item:hover {{
        transform: scale(1.02);
    }}
    .legend-item.active {{
        border-color: #333;
    }}
    .legend-item.dimmed {{
        opacity: 0.4;
    }}
    .legend-dot {{
        width: 16px;
        height: 16px;
        border-radius: 50%;
        margin-right: 10px;
        flex-shrink: 0;
    }}
    .legend-text {{
        font-size: 13px;
        font-weight: 500;
    }}
    .legend-title {{
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 8px;
        color: #333;
    }}
    .legend-hint {{
        font-size: 11px;
        color: #888;
        margin-top: 8px;
    }}
    </style>

    <div id="cluster-legend">
        <div class="legend-title">클러스터 필터</div>
        <div id="legend-items"></div>
        <div class="legend-hint">클릭: 필터 / 더블클릭: 리셋</div>
    </div>

    <script type="text/javascript">
    var activeCluster = null;
    var originalNodes = {{}};
    var originalEdges = {{}};
    var clusterInfo = {{}};  // 클러스터별 정보 (노드에서 직접 추출)

    // 원본 노드/엣지 상태 저장 및 클러스터 정보 수집
    network.body.data.nodes.forEach(function(node) {{
        var clusterId = String(node.cluster_id !== undefined ? node.cluster_id : -1);
        var nodeColor = node.color;

        // 색상이 객체인 경우 background 추출
        if (typeof nodeColor === 'object' && nodeColor !== null) {{
            nodeColor = nodeColor.background || nodeColor.color || '#888888';
        }}

        originalNodes[node.id] = {{
            color: node.color,
            font: node.font,
            size: node.size,
            hidden: false,
            clusterId: clusterId,
            hexColor: nodeColor
        }};

        // 클러스터 정보 수집
        if (!clusterInfo[clusterId]) {{
            clusterInfo[clusterId] = {{
                nodes: [],
                color: nodeColor,
                name: clusterId === 'external' ? '인용 논문' :
                      (clusterId === '-1' ? 'Uncategorized' : 'Cluster ' + clusterId)
            }};
        }}
        clusterInfo[clusterId].nodes.push(node.id);
    }});

    network.body.data.edges.forEach(function(edge) {{
        originalEdges[edge.id] = {{
            color: edge.color,
            width: edge.width,
            hidden: false
        }};
    }});

    // 범례 생성 (노드에서 추출한 실제 색상 사용)
    var legendContainer = document.getElementById('legend-items');
    var sortedKeys = Object.keys(clusterInfo).sort(function(a, b) {{
        if (a === 'external') return 1;
        if (b === 'external') return -1;
        if (a === '-1') return 1;
        if (b === '-1') return -1;
        return parseInt(a) - parseInt(b);
    }});

    sortedKeys.forEach(function(clusterId) {{
        var cluster = clusterInfo[clusterId];
        var item = document.createElement('div');
        item.className = 'legend-item';
        item.dataset.cluster = clusterId;
        item.style.backgroundColor = cluster.color + '22';

        item.innerHTML = '<div class="legend-dot" style="background:' + cluster.color + ';border:2px solid ' + cluster.color + '"></div>' +
                        '<span class="legend-text" style="color:' + cluster.color + '">' +
                        cluster.name + ' (' + cluster.nodes.length + ')</span>';

        item.addEventListener('click', function(e) {{
            e.stopPropagation();
            toggleCluster(clusterId);
        }});

        item.addEventListener('dblclick', function(e) {{
            e.stopPropagation();
            resetFilter();
        }});

        legendContainer.appendChild(item);
    }});

    function toggleCluster(clusterId) {{
        var items = document.querySelectorAll('.legend-item');

        if (activeCluster === clusterId) {{
            // 같은 클러스터 다시 클릭 - 리셋
            resetFilter();
            return;
        }}

        activeCluster = clusterId;
        var activeNodes = clusterInfo[clusterId].nodes;

        // 범례 스타일 업데이트
        items.forEach(function(item) {{
            if (item.dataset.cluster === clusterId) {{
                item.classList.add('active');
                item.classList.remove('dimmed');
            }} else {{
                item.classList.remove('active');
                item.classList.add('dimmed');
            }}
        }});

        // 노드 업데이트
        var updates = [];
        network.body.data.nodes.forEach(function(node) {{
            var isActive = activeNodes.indexOf(node.id) !== -1;
            if (isActive) {{
                updates.push({{
                    id: node.id,
                    hidden: false,
                    color: originalNodes[node.id].color,
                    font: originalNodes[node.id].font,
                    size: originalNodes[node.id].size
                }});
            }} else {{
                // 선택되지 않은 노드는 투명하게
                var dimColor = {{
                    background: '#f0f0f0',
                    border: '#e0e0e0',
                    highlight: {{background: '#f0f0f0', border: '#e0e0e0'}},
                    hover: {{background: '#f0f0f0', border: '#e0e0e0'}}
                }};
                updates.push({{
                    id: node.id,
                    hidden: false,
                    color: dimColor,
                    font: {{size: 8, color: '#ccc'}},
                    size: originalNodes[node.id].size * 0.6
                }});
            }}
        }});
        network.body.data.nodes.update(updates);

        // 엣지 업데이트
        var edgeUpdates = [];
        network.body.data.edges.forEach(function(edge) {{
            var fromActive = activeNodes.indexOf(edge.from) !== -1;
            var toActive = activeNodes.indexOf(edge.to) !== -1;

            if (fromActive || toActive) {{
                edgeUpdates.push({{
                    id: edge.id,
                    hidden: false,
                    color: fromActive && toActive ? originalEdges[edge.id].color : '#eee',
                    width: fromActive && toActive ? originalEdges[edge.id].width : 0.5
                }});
            }} else {{
                edgeUpdates.push({{
                    id: edge.id,
                    hidden: true
                }});
            }}
        }});
        network.body.data.edges.update(edgeUpdates);
    }}

    function resetFilter() {{
        activeCluster = null;

        // 범례 스타일 리셋
        document.querySelectorAll('.legend-item').forEach(function(item) {{
            item.classList.remove('active', 'dimmed');
        }});

        // 노드 원복
        var updates = [];
        network.body.data.nodes.forEach(function(node) {{
            var orig = originalNodes[node.id];
            updates.push({{
                id: node.id,
                hidden: false,
                color: orig.color,
                font: orig.font,
                size: orig.size
            }});
        }});
        network.body.data.nodes.update(updates);

        // 엣지 원복
        var edgeUpdates = [];
        network.body.data.edges.forEach(function(edge) {{
            var orig = originalEdges[edge.id];
            edgeUpdates.push({{
                id: edge.id,
                hidden: false,
                color: orig.color,
                width: orig.width
            }});
        }});
        network.body.data.edges.update(edgeUpdates);
    }}

    // 노드 더블클릭 시 URL 열기
    network.on("doubleClick", function(params) {{
        if (params.nodes.length > 0) {{
            var nodeId = params.nodes[0];
            var node = network.body.data.nodes.get(nodeId);
            if (node && node.url) {{
                window.open(node.url, '_blank');
            }}
        }}
    }});
    </script>
    """

    # </body> 태그 앞에 스크립트 삽입
    html = html.replace('</body>', legend_and_filter_script + '</body>')

    return html


def create_legend_html(cluster_info: dict, cluster_summaries: dict = None, external_count: int = 0) -> str:
    """
    클러스터 범례 HTML을 생성합니다 (Streamlit 용).
    """
    items = []

    for cluster_id in sorted(cluster_info.keys()):
        if cluster_id == -1:
            continue

        color = get_cluster_color(cluster_id)
        count = cluster_info[cluster_id].get('count', 0)

        keywords = ""
        if cluster_summaries and cluster_id in cluster_summaries:
            kw_list = cluster_summaries[cluster_id].get('keywords', [])
            if kw_list:
                keywords = f": {', '.join(kw_list[:2])}"

        items.append(
            f'<div style="display:flex;align-items:center;padding:4px 12px;'
            f'background:{color}22;border:2px solid {color};border-radius:16px;">'
            f'<span style="width:12px;height:12px;background:{color};'
            f'border-radius:50%;margin-right:8px;"></span>'
            f'<span style="font-size:13px;color:{color};font-weight:500;">'
            f'Cluster {cluster_id} ({count}){keywords}</span></div>'
        )

    if -1 in cluster_info:
        count = cluster_info[-1].get('count', 0)
        items.append(
            f'<div style="display:flex;align-items:center;padding:4px 12px;'
            f'background:#AAAAAA22;border:2px solid #AAAAAA;border-radius:16px;">'
            f'<span style="width:12px;height:12px;background:#AAAAAA;'
            f'border-radius:50%;margin-right:8px;"></span>'
            f'<span style="font-size:13px;color:#666666;font-weight:500;">'
            f'Uncategorized ({count})</span></div>'
        )

    if external_count > 0:
        items.append(
            f'<div style="display:flex;align-items:center;padding:4px 12px;'
            f'background:{EXTERNAL_PAPER_COLOR}44;border:2px solid {EXTERNAL_PAPER_COLOR};border-radius:16px;">'
            f'<span style="width:12px;height:12px;background:{EXTERNAL_PAPER_COLOR};'
            f'border-radius:50%;margin-right:8px;"></span>'
            f'<span style="font-size:13px;color:#888888;font-weight:500;">'
            f'인용 논문 ({external_count})</span></div>'
        )

    html = '<div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px;">' + ''.join(items) + '</div>'
    return html


def count_external_papers(citation_relations: list, search_result_ids: set) -> int:
    """검색 결과에 없는 외부 인용 논문 수를 계산합니다."""
    external_ids = set()
    for relation in citation_relations:
        target_arxiv_id = relation[3] if len(relation) > 3 else None
        if target_arxiv_id and target_arxiv_id not in search_result_ids:
            external_ids.add(target_arxiv_id)
    return len(external_ids)


def save_network_html(html: str, filename: str = None) -> str:
    """네트워크 HTML을 파일로 저장합니다."""
    if filename is None:
        fd, filename = tempfile.mkstemp(suffix='.html', prefix='network_')
        os.close(fd)

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(html)

    logging.info(f"네트워크 HTML 저장: {filename}")
    return filename
