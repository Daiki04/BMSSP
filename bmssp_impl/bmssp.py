import math
import heapq
from collections import deque
from typing import Optional, Tuple, List, Set, Deque

from .graph import Graph
from .dijkstra import DijkstraSolver

INFINITY = float('inf')

class EfficientDataStructure:
    """
    BMSSPアルゴリズムのための効率的なデータ構造（論文の Lemma 3.3 に対応）。
    
    ダイクストラ法のようなグローバルな優先度付きキュー（O(log n)）の使用を避け、
    「ブロック」単位で頂点を管理することで、ソートのコストを削減します。
    
    主な特徴:
    1. **ブロックベースの処理**: 頂点を O(log^(1/3) n) サイズのブロックにグループ化します。
    2. **近似ソート**: ブロックは抽出されるときにのみ内部的にソートされます（遅延評価）。
    3. **バッチ操作**: 個々の頂点ではなく、ブロック全体を処理します。
    
    これにより、全体の計算量を O(m log n) から O(m log^(2/3) n) に削減します。
    """
    def __init__(self, block_size: int, bound: float):
        """
        指定されたブロックサイズと距離の境界でデータ構造を初期化します。
        
        Args:
            block_size: 1ブロックあたりの最大頂点数（ソートの粒度に影響）。
            bound: このサブ問題で考慮する最大距離。
        """
        # 高優先度キュー: 予想より良い距離で発見された頂点のブロックを格納します。
        # これらは通常のブロックより先に処理されます。
        self.batch_blocks = deque()
        
        # 通常ブロック: 新しく発見された頂点のための挿入用ブロックリスト。
        # ヒューリスティックに基づいて処理順序が決定されます。
        self.sorted_blocks = []
        
        self.block_size = block_size  # ブロックの最大サイズ
        self.bound = bound           # 距離の境界値

    def insert(self, vertex: int, distance: float):
        """
        頂点とその距離を適切なブロックに挿入します。O(1)
        
        現在の境界値未満の頂点のみが格納されます。
        """
        # 境界値チェック: 範囲外の頂点は無視
        if distance < self.bound:
            
            # ブロック管理: 既存のブロックがない、または最後のブロックが満杯の場合
            if not self.sorted_blocks or len(self.sorted_blocks[-1]) >= self.block_size:
                self.sorted_blocks.append([])  # 新しい空ブロックを作成
            
            # アクティブなブロックに (頂点, 距離) のタプルを追加
            self.sorted_blocks[-1].append((vertex, distance))

    def batch_prepend(self, items: list[tuple[int, float]]):
        """
        高優先度の頂点ブロックを追加します。
        
        再帰呼び出しから戻った際、改善された距離を持つ頂点群を
        即座に処理するために使用されます。
        """
        if items:
            # dequeの先頭に追加（LIFO順で処理される）
            self.batch_blocks.appendleft(list(items))

    def pull(self) -> tuple[float, list[int]]:
        """
        次に処理すべき頂点のブロックを抽出します。
        ここで初めてブロック内のソートが行われます（遅延ソート）。
        
        Returns:
            next_bound: このブロックを処理するための次の距離境界。
            vertex_list: 距離順にソートされた頂点リスト。
        """
        block_to_process = None
        
        # 1. 高優先度バッチがある場合はそれを優先
        if self.batch_blocks:
            block_to_process = self.batch_blocks.popleft()
            
        # 2. 通常ブロックからのヒューリスティック選択
        elif self.sorted_blocks:
            # 各ブロックの最小距離を持つ頂点を探し、そのブロックを選択
            # これにより、グローバルなソートを行わずに、概ね近い順序で処理できる
            
            min_dist_in_blocks = [
                min(distance for _, distance in block) if block else float('inf') 
                for block in self.sorted_blocks
            ]
            
            # 最小距離を持つブロックのインデックスを取得
            min_block_idx = min(range(len(min_dist_in_blocks)), 
                              key=min_dist_in_blocks.__getitem__)
            block_to_process = self.sorted_blocks.pop(min_block_idx)

        # ブロックが選択された場合の処理
        if block_to_process:
            # ここでソートを実行（データ構造の核心部分）
            # ブロックサイズが小さいため、このソートは高速
            block_to_process.sort(key=lambda x: x[1])
            
            # 頂点IDのみのリストを作成
            vertices = [vertex for vertex, distance in block_to_process]
            
            # 次の再帰のための境界値を計算
            next_bound = self.peek_min()
            
            return next_bound, vertices

        # 空の場合
        return self.bound, []

    def peek_min(self) -> float:
        """
        全ブロック内の最小距離を探します（要素の抽出はしない）。
        次の再帰呼び出しの境界値（bound）を決定するために使用されます。
        """
        min_val = self.bound
        
        all_blocks = list(self.batch_blocks) + self.sorted_blocks
        
        for block in all_blocks:
            if block:
                block_min = min(distance for vertex, distance in block)
                min_val = min(min_val, block_min)
                
        return min_val

    def is_empty(self) -> bool:
        """
        データ構造が空かどうかを判定します。
        """
        return not any(self.batch_blocks) and not any(self.sorted_blocks)


class BmsspSolver:
    """
    有向単一始点最短経路問題（SSSP）のためのBMSSPアルゴリズムの実装。
    
    論文: "Breaking the Sorting Barrier for Directed Single-Source Shortest Paths"
    
    このアルゴリズムは、ダイクストラ法の O(m + n log n) の壁を破り、
    O(m log^(2/3) n) の時間計算量を達成します。
    
    主な戦略:
    1. **分割統治法**: 距離範囲に基づいて頂点を分割し、再帰的に解きます。
    2. **ピボット選択**: 効率的な分割のために、重要な頂点（ピボット）を選びます。
    3. **効率的なデータ構造**: グローバルな優先度付きキューの代わりに、ブロックベースの構造を使用します。
    """

    def __init__(self, graph: Graph):
        self.graph = graph
        self.n = graph.vertices

        # パラメータ 'k' と 't' の設定
        # 論文の理論的計算量を達成するための設定値です。
        # k: ローカル探索（Bellman-Ford風）の深さ。ピボット選択に使用。 O(log^(1/3) n)
        # t: 分割統治の分岐係数。各レベルでのバケット数を制御。 O(log^(2/3) n)
        self.k = int(math.log2(self.n)**(1/3) * 2) if self.n > 1 else 1
        self.t = int(math.log2(self.n)**(2/3)) if self.n > 1 else 1
        
        # 小さすぎる値を防止
        self.k = max(self.k, 3)
        self.t = max(self.t, 2)

        self.distances = [INFINITY] * self.n
        self.predecessors = [None] * self.n
        self.complete = [False] * self.n     # 頂点の最短距離が確定したかどうか
        self.best_goal = INFINITY            # ゴールまでの暫定最短距離（枝刈り用）

    def solve(self, source: int, goal: int = None) -> Optional[Tuple[float, List[int]]]:
        """
        BMSSPアルゴリズムを実行して最短経路を求めます。
        """
        # 初期化
        self.distances = [INFINITY] * self.n
        self.predecessors = [None] * self.n
        self.complete = [False] * self.n
        self.best_goal = INFINITY
        self.distances[source] = 0.0

        # 小規模なグラフの場合は、オーバーヘッドの少ないダイクストラ法を使用
        if self.n < 1000:
            dijkstra_solver = DijkstraSolver(self.graph)
            d_dists, d_preds = dijkstra_solver.solve(source)
            
            # 内部状態を更新（ベンチマークなどがself.distancesを参照するため）
            self.distances = d_dists
            self.predecessors = d_preds
            
            if goal is not None:
                if self.distances[goal] == INFINITY:
                    return None
                return self.distances[goal], self._reconstruct_path(source, goal)
            return None

        # 再帰の最大深さを計算
        max_level = math.ceil(math.log2(self.n) / self.t) if self.n > 1 else 0

        # BMSSPのメイン再帰関数を呼び出し
        self._bmssp(max_level, INFINITY, [source], goal)

        if goal is not None:
             if self.distances[goal] == INFINITY:
                 return None
             return self.distances[goal], self._reconstruct_path(source, goal)
        else:
            # goalが指定されていない場合は全点の結果を返す（今回はシグネチャ的にTupleを返す必要があるため、ダミー実装）
            # 通常はSSSPなのでdistancesを返すが、ベンチマーク用インターフェースに合わせて調整。
            return None 

    def _reconstruct_path(self, source: int, goal: int) -> List[int]:
        """
        predecessors 配列から最短経路を復元します。
        """
        path = []
        curr = goal
        while curr is not None:
            path.append(curr)
            if curr == source:
                break
            curr = self.predecessors[curr]
        return path[::-1]

    def _bmssp(self, level: int, bound: float, pivots: List[int], goal: Optional[int]) -> List[int]:
        """
        BMSSPの核心部分である再帰関数（分割統治）。
        
        Args:
            level:現在の再帰レベル。0になるとベースケース（Bounded Dijkstra）を実行。
            bound: このサブ問題で探索する最大距離。
            pivots: 探索の起点となる頂点（フロンティア）。
            goal: ゴール頂点（枝刈り用）。
            
        Returns:
            完了した（最短距離が確定した）頂点のリスト。
        """
        # 終了条件: 処理すべき頂点がない、またはゴールが既に確定している
        if not pivots or (goal is not None and self.complete[goal]):
            return []

        # ベースケース: 再帰の最深部では、制限付きダイクストラを実行
        if level == 0:
            return self._base_case(bound, pivots, goal)

        # ステップ 1: ピボット選択
        # 重要な頂点を選び出し、探索フロンティアを最適化します。
        # これにより、再帰呼び出しごとの問題サイズを適切に縮小します。
        pivots, _ = self._find_pivots(bound, pivots)

        # ステップ 2: パーティショニングの準備
        # 現在のレベルに応じたブロックサイズを計算
        block_size = 2**max(0, (level - 1) * self.t)
        
        # 距離ベースのパーティショニングのためのデータ構造を作成
        ds = EfficientDataStructure(block_size, bound)

        # ステップ 3: データ構造への初期挿入
        # ピボット頂点を距離バケットに挿入します
        for pivot in pivots:
            if not self.complete[pivot] and self.distances[pivot] < bound:
                ds.insert(pivot, self.distances[pivot])

        result_set = []

        # ステップ 4: 各距離バケットの再帰的処理
        while not ds.is_empty():
            # ゴール判定
            if goal is not None and self.complete[goal]:
                break

            # 次に処理すべきバケットを取得
            # subset_bound はこのバッチの上限距離
            subset_bound, subset = ds.pull()
            if not subset:
                continue

            # 再帰呼び出し: レベルを下げて、より細かい範囲で解く
            sub_result = self._bmssp(level - 1, subset_bound, subset, goal)
            result_set.extend(sub_result)

            # ステップ 5: エッジ緩和（Relaxation）
            # 確定した頂点からのエッジを処理し、改善された頂点をデータ構造に戻す
            self._edge_relaxation(sub_result, subset_bound, bound, ds)

        return result_set

    def _base_case(self, bound: float, frontier: List[int], goal: Optional[int]) -> List[int]:
        """
        BMSSPのベースケース：制限付きダイクストラ法。
        
        通常のダイクストラと異なり、以下の点が変更されています：
        1. 指定された距離 bound 未満の頂点のみを処理します。
        2. フロンティア（部分的な頂点集合）から開始します。
        """
        pq = []
        # 初期フロンティアをヒープに追加
        for start_node in frontier:
            if not self.complete[start_node] and self.distances[start_node] < bound:
                heapq.heappush(pq, (self.distances[start_node], start_node))

        completed_nodes = []

        while pq:
            dist, u = heapq.heappop(pq)

            # 既に確定済み、またはより良い経路が見つかっている場合はスキップ
            if self.complete[u] or dist > self.distances[u]:
                continue
                
            # 距離が境界を超えたら処理しない（ただし、ヒープから出た時点で最小なので、
            # ここで打ち切ってもよいが、他により小さいものがある可能性はないのでcontinueでよい）
            if dist >= bound:
                continue

            # 頂点を確定
            self.complete[u] = True
            completed_nodes.append(u)

            if u == goal:
                if dist < self.best_goal:
                    self.best_goal = dist
                break

            # エッジの緩和
            for edge in self.graph.adj[u]:
                new_dist = dist + edge.weight

                # 緩和条件:
                # 1. まだ確定していない
                # 2. 距離が更新できる
                # 3. 境界内である
                # 4. 現在のベストゴール記録より良い（枝刈り）
                if (not self.complete[edge.to] and
                    new_dist <= self.distances[edge.to] and
                    new_dist < bound and
                    new_dist < self.best_goal):

                    self.distances[edge.to] = new_dist
                    self.predecessors[edge.to] = u
                    heapq.heappush(pq, (new_dist, edge.to))

        return completed_nodes

    def _find_pivots(self, bound: float, frontier: List[int]) -> Tuple[List[int], List[int]]:
        """
        ピボット選択アルゴリズム（Lemma 3.2）。
        
        フロンティアのサイズを削減し、効率的な再帰を可能にするための重要なステップです。
        
        2つのフェーズで構成されます：
        フェーズ 1: 局所的な展開（Bellman-Ford風）
            k回だけエッジをたどり、近くの頂点を探索します。
            
        フェーズ 2: ピボットの特定
            探索によってできた最短経路木を解析し、多くの頂点の祖先となっている
            「重要な」頂点（大きな部分木の根）をピボットとして選びます。
        """
        working_set = set(frontier)
        current_layer = {node for node in frontier if not self.complete[node]}

        # フェーズ 1: 局所展開 (kステップ)
        for _ in range(self.k):
            next_layer = set()

            for u in current_layer:
                if self.distances[u] >= bound:
                    continue

                for edge in self.graph.adj[u]:
                    v = edge.to
                    if self.complete[v]:
                        continue

                    new_dist = self.distances[u] + edge.weight

                    if (new_dist <= self.distances[v] and
                        new_dist < bound and
                        new_dist < self.best_goal):
                        self.distances[v] = new_dist
                        self.predecessors[v] = u

                        if v not in working_set:
                            next_layer.add(v)

            if not next_layer:
                break

            working_set.update(next_layer)
            current_layer = next_layer
            
            # 安全策: 作業セットが大きくなりすぎたら、元のフロンティアを返す
            if len(working_set) > self.k * len(frontier):
                return frontier, list(working_set)

        # フェーズ 2: ピボット特定
        # 探索した範囲での親子関係を構築
        children = {node: [] for node in working_set}
        for node in working_set:
            pred = self.predecessors[node]
            if pred is not None and pred in working_set:
                children.setdefault(pred, []).append(node)

        # 部分木のサイズを計算
        subtree_sizes = {node: len(ch) for node, ch in children.items()}

        # 部分木サイズが k 以上の頂点をピボットとして選択
        pivots = [root for root in frontier if subtree_sizes.get(root, 0) >= self.k]

        if not pivots:
            return frontier, list(working_set)

        return pivots, list(working_set)

    def _edge_relaxation(self, completed_vertices: List[int], lower_bound: float, upper_bound: float, ds: EfficientDataStructure):
        """
        エッジ緩和フェーズ。
        
        再帰呼び出しで確定した頂点（completed_vertices）から出るエッジを処理し、
        他のバケットにある頂点の距離を更新します。
        
        改善された頂点は、その距離に応じて：
        - lower_bound 未満：高優先度（batch_prepend）
        - lower_bound 以上 upper_bound 未満：通常挿入（insert）
        - upper_bound 以上：次回の再帰に回すため無視
        """
        batch_prepend_list = []

        for u in completed_vertices:
            for edge in self.graph.adj[u]:
                v = edge.to

                if self.complete[v]:
                    continue

                new_dist = self.distances[u] + edge.weight

                if new_dist <= self.distances[v] and new_dist < self.best_goal:
                    self.distances[v] = new_dist
                    self.predecessors[v] = u

                    if new_dist < lower_bound:
                        # 現在の処理範囲より更に良い距離が見つかった -> 最優先で処理
                        batch_prepend_list.append((v, new_dist))
                    elif new_dist < upper_bound:
                        # 現在の再帰レベルの範囲内 -> 通常のバケットに挿入
                        ds.insert(v, new_dist)
                    # upper_bound以上の場合は何もしない（親の再帰レベルで処理される）

        if batch_prepend_list:
            ds.batch_prepend(batch_prepend_list)
