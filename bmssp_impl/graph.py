class Edge:
    """
    グラフの有向重み付きエッジを表すクラス。
    'to': エッジの行き先頂点。
    'weight': エッジの重み（コスト）。
    """
    def __init__(self, to: int, weight: float):
        self.to = to
        self.weight = weight

    def __repr__(self):
        return f"Edge(to={self.to}, weight={self.weight})"

class Graph:
    """
    隣接リストを使用したグラフ表現。
    疎なグラフ（エッジ数が頂点数の二乗より大幅に少ない）に効率的。
    'vertices': グラフの総頂点数。
    'adj': 隣接リスト。adj[u]は頂点uからのすべての出エッジを含むリスト。
    """
    def __init__(self, vertices: int):
        if vertices < 0:
            raise ValueError("vertices cannot be negative.")
        self.vertices = vertices
        self.adj = [[] for _ in range(vertices)]

    def add_edge(self, u: int, v: int, weight: float):
        """
        頂点 'u' から頂点 'v' への重み 'weight' の有向エッジを追加する。
        """
        if not (0 <= u < self.vertices and 0 <= v < self.vertices):
            raise IndexError("Vertex index out of bounds.")
        self.adj[u].append(Edge(v, weight))

    def __repr__(self):
        edge_count = sum(len(e) for e in self.adj)
        return f"Graph(vertices={self.vertices}, edges={edge_count})"
