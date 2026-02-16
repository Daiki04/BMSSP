from .fibonacci_heap import FibonacciHeap
from .graph import Graph

INFINITY = float('inf')

class DijkstraSolver:
    """
    フィボナッチヒープを使用したダイクストラ法の実装。
    
    理論的な時間計算量: O(m + n log n)
    ここで、mはエッジ数、nは頂点数です。
    フィボナッチヒープを使用することで、decrease_key操作が償却O(1)となり、
    密なグラフや大規模なグラフでバイナリヒープ（O(m log n)）よりも効率的になる可能性があります。
    """
    def __init__(self, graph: Graph):
        self.graph = graph
        self.n = graph.vertices

    def solve(self, source: int, target: int = None):
        """
        指定された始点から他のすべての頂点（または特定の終点）への最短経路を計算する。
        
        Args:
            source: 始点となる頂点のインデックス。
            target: 終点となる頂点のインデックス（オプション）。指定された場合、到達時点で終了する最適化は行わず、全点計算を行う設計とする（比較のため）。
        
        Returns:
            distances: 各頂点への最短距離のリスト。
            predecessors: 最短経路木における各頂点の親頂点のリスト。
        """
        # 距離の初期化：すべて無限大
        distances = [INFINITY] * self.n
        predecessors = [None] * self.n
        distances[source] = 0.0

        # フィボナッチヒープの初期化
        pq = FibonacciHeap()
        
        # ヒープノードへの参照を保持する配列（decrease_key操作のため）
        heap_nodes = [None] * self.n
        
        # 始点をヒープに追加
        heap_nodes[source] = pq.insert(0.0, source)
        
        # 他のすべての頂点もヒープに追加（無限大の距離で）
        # ※ 実装によっては、発見されたときに追加する方式もあるが、
        # 教科書的な実装では全頂点を最初に入れることが多い。
        # ここでは効率のため、非無限大の距離を持つ頂点だけを管理する「遅延追加」ではなく、
        # 必要に応じて追加・更新する方式をとる。
        # ただし、Fibonacci Heapの場合は decrease_key が高速なので、
        # 最初から全頂点を入れてもよいが、メモリ効率を考えて発見時に insert/decrease_key する。
        # ここでは、未確定の頂点を管理するために、visited フラグの代わりに
        # ヒープから取り出されたかどうかで判断する。
        
        # 処理済みの頂点を管理
        visited = [False] * self.n
        
        # 現在ヒープに入っている頂点を追跡（decrease_keyのため）
        in_heap = [False] * self.n
        in_heap[source] = True

        while not pq.is_empty():
            # 最小距離の頂点を取り出す
            u, dist_u = pq.extract_min()
            visited[u] = True
            
            # 取り出された距離が現在の最短距離より大きい場合はスキップ（遅延追加の場合、通常起こらないが念のため）
            if dist_u > distances[u]:
                continue
            
            # ターゲットに到達した場合でも、ベンチマーク目的のため全探索を続ける場合はここをコメントアウトするが、
            # 一般的なsolveとしてはここで返してもよい。今回は全点探索と比較する可能性もあるが、
            # 引数 target が指定されていれば早期終了することにする。
            if target is not None and u == target:
                 return distances[target], self._reconstruct_path(predecessors, source, target)

            # 隣接する頂点を緩和（Relaxation）
            for edge in self.graph.adj[u]:
                v = edge.to
                weight = edge.weight
                
                if visited[v]:
                    continue
                
                new_dist = distances[u] + weight
                
                if new_dist < distances[v]:
                    distances[v] = new_dist
                    predecessors[v] = u
                    
                    if in_heap[v]:
                        # すでにヒープにある場合はキーを減らす
                        pq.decrease_key(heap_nodes[v], new_dist)
                    else:
                        # まだヒープにない場合は挿入する
                        heap_nodes[v] = pq.insert(new_dist, v)
                        in_heap[v] = True
        
        if target is not None:
             # ループを抜けてもターゲットが見つからなかった場合
             if distances[target] == INFINITY:
                 return None
             return distances[target], self._reconstruct_path(predecessors, source, target)
             
        return distances, predecessors

    def _reconstruct_path(self, predecessors, source, target):
        """
        predecessors 配列からパスを復元する。
        """
        path = []
        curr = target
        while curr is not None:
            path.append(curr)
            if curr == source:
                break
            curr = predecessors[curr]
        
        if path[-1] != source:
            return [] # 到達不能
            
        return path[::-1]
