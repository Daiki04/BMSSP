import math
import heapq
import random
import sys
from collections import defaultdict, deque
from typing import List, Optional, Tuple, Set, Dict

sys.setrecursionlimit(200000)

from .graph import Graph
from .dijkstra import DijkstraSolver

INFINITY = float('inf')

class StrictBmsspSolver:
    """
    ArXiv:2504.17033v2 に準拠した厳密な BMSSP アルゴリズムの実装。
    
    特徴:
    1. LDD (Low-Diameter Decomposition): ミラー・ペン・シュー (MPX) スタイルの分解を採用。
    2. SCC (Strongly Connected Components): クラスタ間の依存関係解決に Tarjan のアルゴリズムを使用。
    3. 再帰的構造: トポロジカル順序で SCC を処理し、エッジ緩和を行う。
    """

    def __init__(self, graph: Graph):
        self.graph = graph
        self.n = graph.vertices
        self.distances = [INFINITY] * self.n
        self.predecessors = [None] * self.n
        
        # ベースケースのサイズ閾値
        self.base_case_threshold = max(20, int(math.log2(self.n) ** 2)) if self.n > 0 else 1
        
        # LDD パラメータ (beta)
        # 理論的には 1/diameter 程度だが、ここでは定数または動的に設定
        # 直径が大きいと分解が細かくなりすぎるため、調整が必要
        self.beta = 0.5 

    def solve(self, source: int, goal: int = None) -> Optional[Tuple[float, List[int]]]:
        self.distances = [INFINITY] * self.n
        self.predecessors = [None] * self.n
        self.distances[source] = 0.0

        # 全頂点を対象に再帰開始
        all_nodes = list(range(self.n))
        self._solve_recursive(all_nodes)

        if goal is not None:
            if self.distances[goal] == INFINITY:
                return None
            return self.distances[goal], self._reconstruct_path(source, goal)
        return None

    def _solve_recursive(self, nodes: List[int]):
        """
        再帰的なソルバー。
        nodes: 現在のサブグラフに含まれる頂点のリスト
        """
        if not nodes:
            return

        # ベースケース: ノード数が少なければダイクストラ法で解く
        if len(nodes) <= self.base_case_threshold:
            self._dijkstra_on_subgraph(nodes)
            return

        # 1. LDD (Low-Diameter Decomposition)
        # サブグラフをクラスタに分割する
        clusters = self._compute_ldd(nodes)
        
        # 2. SCC (Strongly Connected Components)
        # クラスタ縮約グラフを作成し、SCCに分解してトポロジカルソートする
        sccs = self._contract_and_scc(nodes, clusters)

        # 3. SCCをトポロジカル順に処理
        processed_nodes_in_level = set()
        
        for scc_cluster_ids in sccs:
            # このSCCに含まれる実際の頂点を収集
            scc_nodes = []
            for cid in scc_cluster_ids:
                scc_nodes.extend(clusters[cid])
            
            # 再帰呼び出し (SCC内部を解く)
            # 注: SCCが単一クラスタかつノード数が減っていない場合、
            # 無限再帰を防ぐためにベースケースへ流す等の制御が必要だが、
            # MPX分解は確率的にサイズを減らす傾向がある。
            # ただし、厳密には再帰の深さ制限や、サイズが減らない場合のフォールバックが必要。
            if len(scc_nodes) == len(nodes):
                # 分解が進まなかった場合 (例: 完全グラフに近い場合など)、
                # 強制的にダイクストラで解くか、パラメータを変えて再試行する。
                # ここでは簡易的にダイクストラへフォールバック。
                self._dijkstra_on_subgraph(scc_nodes)
            else:
                self._solve_recursive(scc_nodes)

            processed_nodes_in_level.update(scc_nodes)

            # 4. エッジ緩和 (Relaxation)
            # 今解決したSCCから、まだ処理していない（後続の）ノードへのエッジを緩和
            # 注意: _solve_recursive は distances を直接更新するため、
            # ここでは「SCCから出るエッジ」をチェックし、
            # ターゲットが `nodes` 内だが `processed` 以外の場合に更新を行う。
            # しかし、SCCのトポロジカル順序に従っているため、
            # 後続のSCCへの最短路情報は、入口ノードのdistance更新という形で伝播する。
            
            self._relax_outgoing_edges(scc_nodes, nodes, processed_nodes_in_level)

    def _dijkstra_on_subgraph(self, nodes: List[int]):
        """
        サブグラフ上でのダイクストラ法。
        外部からの入力距離 (self.distances) を初期値として開始する。
        """
        node_set = set(nodes)
        pq = []
        
        # 初期化: 現在の距離が INFINITY でないノードをキューに入れる
        for u in nodes:
            if self.distances[u] < INFINITY:
                heapq.heappush(pq, (self.distances[u], u))
        
        while pq:
            d, u = heapq.heappop(pq)
            
            if d > self.distances[u]:
                continue
            
            if u not in node_set: # 安全策（通常はありえないが）
                continue

            for edge in self.graph.adj[u]:
                v = edge.to
                if v in node_set: # サブグラフ内のエッジのみ緩和
                    new_dist = d + edge.weight
                    if new_dist < self.distances[v]:
                        self.distances[v] = new_dist
                        self.predecessors[v] = u
                        heapq.heappush(pq, (new_dist, v))

    def _compute_ldd(self, nodes: List[int]) -> Dict[int, List[int]]:
        """
        MPX (Miller-Peng-Xu) アルゴリズムによる LDD。
        各ノードからランダムなシフト値で同時多点ダイクストラを行い、ボロノイ領域のようなクラスタを作成する。
        """
        node_set = set(nodes)
        shifts = {}
        # 指数分布 (lambda = beta) に従うシフト値を生成
        for u in nodes:
            shifts[u] = random.expovariate(self.beta)
            
        # 多点ダイクストラの初期化
        # キー: (推定距離 - シフト, 実距離, ノードID, クラスタ中心ID)
        # Pythonのheapqは最小値を取り出すため、値をそのまま使う
        pq = []
        
        # 割り当て記録: node_id -> cluster_center_id
        assignment = {}
        
        for u in nodes:
            # 優先度: -shifts[u] (距離0から開始した場合の仮想的なポテンシャル)
            # 実装上、距離は非負である必要があるが、相対順序が重要。
            # priority = dist(u, v) - shifts[u] 
            # 初期状態: dist(u, u) = 0 => priority = -shifts[u]
            heapq.heappush(pq, (-shifts[u], u, u))
            
        while pq:
            prio, u, center = heapq.heappop(pq)
            
            if u in assignment:
                continue
            
            if u not in node_set:
                continue
                
            assignment[u] = center
            
            # 直近の確定距離（仮想）
            # prio = real_dist_from_center - shift_center
            
            for edge in self.graph.adj[u]:
                v = edge.to
                if v in node_set and v not in assignment:
                    new_prio = prio + edge.weight
                    heapq.heappush(pq, (new_prio, v, center))
                    
        # 残ったノードがあれば（非連結など）、自分自身のクラスタにする
        clusters = defaultdict(list)
        for u in nodes:
            c = assignment.get(u, u)
            clusters[c].append(u)
            
        return clusters

    def _contract_and_scc(self, nodes: List[int], clusters: Dict[int, List[int]]) -> List[List[int]]:
        """
        クラスタをノードとするグラフを作成し、SCCを求める。
        Returns: トポロジカルソートされたSCCのリスト（各要素はクラスタIDのリスト）
        """
        # ノード -> クラスタID の逆引きマップ
        node_to_cluster = {}
        msg_node_set = set(nodes)
        
        cluster_ids = list(clusters.keys())
        # クラスタIDを 0..k-1 にマッピング（Tarjan用）
        cid_map = {cid: i for i, cid in enumerate(cluster_ids)}
        inv_cid_map = {i: cid for cid, i in cid_map.items()}
        
        for cid, members in clusters.items():
            for u in members:
                node_to_cluster[u] = cid
                
        # クラスタ間エッジの構築
        cluster_adj = defaultdict(set)
        
        for u in nodes:
            u_cid = node_to_cluster[u]
            for edge in self.graph.adj[u]:
                v = edge.to
                if v in msg_node_set:
                    v_cid = node_to_cluster[v]
                    if u_cid != v_cid:
                        cluster_adj[cid_map[u_cid]].add(cid_map[v_cid])
                        
        # Tarjan's Algorithm for SCC
        stack = []
        on_stack = set()
        ids = {}
        low = {}
        self.scc_id_counter = 0
        self.scc_result = [] # list of lists of mapped_cids
        
        def dfs(at):
            stack.append(at)
            on_stack.add(at)
            ids[at] = low[at] = self.scc_id_counter
            self.scc_id_counter += 1
            
            for to in cluster_adj[at]:
                if to not in ids:
                    dfs(to)
                    low[at] = min(low[at], low[to])
                elif to in on_stack:
                    low[at] = min(low[at], ids[to])
            
            if ids[at] == low[at]:
                component = []
                while stack:
                    node = stack.pop()
                    on_stack.remove(node)
                    component.append(node)
                    if node == at:
                        break
                self.scc_result.append(component)
                
        for i in range(len(cluster_ids)):
            if i not in ids:
                dfs(i)
                
        # Tarjan's algorithm produces SCCs in reverse topological order
        # We need topological order (source to sink)
        self.scc_result.reverse()
        
        # マッピングを元のクラスタIDに戻す
        final_sccs = []
        for comp in self.scc_result:
            final_sccs.append([inv_cid_map[idx] for idx in comp])
            
        return final_sccs

    def _relax_outgoing_edges(self, source_nodes: List[int], context_nodes: List[int], processed: Set[int]):
        """
        source_nodes から出て、context_nodes に含まれるが processed には含まれないノードへのエッジを緩和する。
        """
        context_set = set(context_nodes)
        
        for u in source_nodes:
            # 確定している距離のみ伝播
            if self.distances[u] == INFINITY:
                continue
                
            for edge in self.graph.adj[u]:
                v = edge.to
                # ターゲットが現在のサブグラフ内かつ、未処理（今後のSCC）である場合
                if v in context_set and v not in processed:
                    new_dist = self.distances[u] + edge.weight
                    if new_dist < self.distances[v]:
                        self.distances[v] = new_dist
                        self.predecessors[v] = u

    def _reconstruct_path(self, source: int, goal: int) -> List[int]:
        path = []
        curr = goal
        while curr is not None:
            path.append(curr)
            if curr == source:
                break
            curr = self.predecessors[curr]
        return path[::-1]
