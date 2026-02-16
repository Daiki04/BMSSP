import random
from .graph import Graph

class GraphGenerator:
    """
    ベンチマーク用のグラフ生成クラス。
    """
    
    @staticmethod
    def generate_grid_graph(h: int, w: int, m: int, seed: int = 42) -> Graph:
        """
        指定されたサイズと密度でグリッド状のグラフを生成する。
        
        Args:
            h: 高さ（縦のノード数）
            w: 幅（横のノード数）
            m: 端（境界）以外のノードから出るエッジの数
            seed: 乱数シード
            
        Returns:
            生成されたGraphオブジェクト
        """
        random.seed(seed)
        num_vertices = h * w
        graph = Graph(num_vertices)
        
        print(f"Generating Grid Graph: H={h}, W={w}, M={m} (inner edges)")
        
        # ヘルパー関数: 座標からインデックスへ
        def get_idx(r, c):
            return r * w + c
        
        count_edges = 0
        
        for r in range(h):
            for c in range(w):
                u = get_idx(r, c)
                
                # 端（境界）の判定
                # 上下左右の端
                is_border = (r == 0 or r == h - 1 or c == 0 or c == w - 1)
                
                if not is_border:
                    # 端以外のノード: m本のエッジを生成
                    # 接続先候補: 近傍（半径を広げながら探す）
                    # 局所性を保つため、近いノードから優先的に選ぶ、またはランダムに選ぶ
                    # 論文のベンチマークに近い形にするため、前方へのフローだけでなく
                    # ランダムな近傍への接続を作成する。
                    
                    targets = set()
                    
                    # 候補として、まずは少し広い範囲の近傍をリストアップ
                    # mが近傍数(8)より大きい場合に対応するため、範囲を動的に決定
                    radius = 1
                    candidates = []
                    
                    while len(candidates) < m:
                        candidates = []
                        for dr in range(-radius, radius + 1):
                            for dc in range(-radius, radius + 1):
                                if dr == 0 and dc == 0:
                                    continue
                                
                                nr, nc = r + dr, c + dc
                                if 0 <= nr < h and 0 <= nc < w:
                                    candidates.append(get_idx(nr, nc))
                        
                        # 半径を広げる
                        radius += 1
                        if radius > max(h, w): # 全域
                             break
                    
                    # 候補からランダムにm個選ぶ
                    if len(candidates) >= m:
                        selected = random.sample(candidates, m)
                    else:
                        selected = candidates # 候補が足りない場合はすべてつなぐ
                        
                    for v in selected:
                        weight = random.uniform(1.0, 100.0) # 重みはランダム
                        graph.add_edge(u, v, weight)
                        count_edges += 1
                        
                else:
                    # 端のノード: 
                    # 連結性を保つため、最低限のエッジ（例: 格子状の隣接）を追加するか、
                    # ユーザー指定が「端以外」なので「端は0」と解釈するか。
                    # 通常、グラフとしての体をなすため、隣接するノードへ1本軽くつないでおくか、
                    # あるいは完全に孤立させないために標準的なグリッド接続(右と下など)を持たせる。
                    # ここでは、「端以外m」という強い指定に対し、端は「標準的なグリッド接続（隣接ノードへの接続）」とします。
                    # つまり、隣接する有効なノードへエッジを張る。
                    
                    # 4近傍
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < h and 0 <= nc < w:
                            v = get_idx(nr, nc)
                            # 確率的に追加、または全て追加。ここでは弱く全て追加しておく(連結性重視)
                            graph.add_edge(u, v, random.uniform(1.0, 100.0))
                            count_edges += 1

        print(f"Generated {num_vertices} vertices and {count_edges} edges.")
        return graph
