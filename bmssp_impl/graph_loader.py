import os
from .graph import Graph

def load_dimacs_graph(file_path: str, is_directed: bool = True) -> Graph:
    """
    DIMACS形式（9th DIMACS Implementation Challenge）のグラフファイルを読み込む。
    最適化された読み込み処理。
    """
    print(f"Loading DIMACS file: {file_path}")
    
    graph = None
    edges = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # コメント行と空行をスキップ
            if not line or line.startswith('c') or line.isspace():
                continue
            
            parts = line.split()
            if not parts:
                continue
                
            line_type = parts[0]
            
            if line_type == 'p':
                # p sp <vertices> <edges>
                if len(parts) >= 3 and parts[1] == 'sp':
                    num_vertices = int(parts[2])
                    # DIMACSは1-basedだが、頂点数+1で確保するか、変換するか。
                    # 通常DIMACSは1...Nなので、サイズNの配列だとインデックスエラーになる。
                    # ここではサイズ N+1 ではなく、頂点を 0-based に変換して扱う。
                    graph = Graph(num_vertices)
                    print(f"  Vertices: {num_vertices}")
            
            elif line_type == 'a':
                # a <u> <v> <w>
                if len(parts) == 4:
                    u = int(parts[1]) - 1 # 1-based -> 0-based
                    v = int(parts[2]) - 1
                    w = float(parts[3])
                    edges.append((u, v, w))
                    
                    if not is_directed:
                        edges.append((v, u, w))

    if graph is None:
        # p行が見つからなかった場合、エッジから推定
        if not edges:
             raise ValueError("No graph data found.")
        max_v = 0
        for u, v, _ in edges:
            max_v = max(max_v, u, v)
        graph = Graph(max_v + 1)
        print(f"  Estimated Vertices: {max_v + 1}")

    print(f"  Adding {len(edges)} edges...")
    for u, v, w in edges:
        graph.add_edge(u, v, w)
        
    return graph

def load_snap_graph(file_path: str, is_directed: bool = True) -> Graph:
    """
    SNAP形式（Stanford Network Analysis Platform）のグラフファイルを読み込む。
    基本的にエッジリスト形式 (u v) または (u v w)。
    重みがない場合は 1.0 とする。
    """
    print(f"Loading SNAP file: {file_path}")
    
    edges = []
    max_node = 0
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # コメントをスキップ
            if line.startswith('#') or line.startswith('%'):
                continue
            if not line.strip():
                continue
                
            parts = line.split()
            if len(parts) < 2:
                continue
            
            try:
                u = int(parts[0])
                v = int(parts[1])
                w = float(parts[2]) if len(parts) > 2 else 1.0
                
                edges.append((u, v, w))
                max_node = max(max_node, u, v)
                
                if not is_directed:
                    edges.append((v, u, w))
            except ValueError:
                continue
                
    # SNAPのノードIDは飛び飛びの可能性があるが、
    # 簡素化のため max_node + 1 のサイズの配列を作成する（メモリ効率は悪いかもしれないが実装は楽）
    # メモリを節約するなら座標圧縮が必要だが、今回は速度比較が主なので配列アクセスを優先。
    num_vertices = max_node + 1
    graph = Graph(num_vertices)
    print(f"  Vertices: {num_vertices} (Max ID: {max_node})")
    print(f"  Adding {len(edges)} edges...")
    
    for u, v, w in edges:
        graph.add_edge(u, v, w)
        
    return graph

def get_file_size_mb(file_path: str) -> float:
    return os.path.getsize(file_path) / (1024 * 1024)
