import networkx as nx
import matplotlib.pyplot as plt
import argparse
from bmssp_impl.generator import GraphGenerator

def visualize(h, w, m, output_file="graph_layout.png"):
    print(f"Generating graph: H={h}, W={w}, M={m}...")
    graph = GraphGenerator.generate_grid_graph(h, w, m)
    
    # Convert custom Graph to NetworkX DiGraph
    G = nx.DiGraph()
    
    # Add nodes and positions based on grid (r, c)
    # y-axis is inverted for matrix-like visual (row 0 at top)
    pos = {}
    for r in range(h):
        for c in range(w):
            u = r * w + c
            G.add_node(u)
            pos[u] = (c, -r) 
            
    # Add edges
    edge_count = 0
    for u in range(graph.vertices):
        for edge in graph.adj[u]:
            G.add_edge(u, edge.to, weight=edge.weight)
            edge_count += 1
            
    print(f"Graph created with {graph.vertices} nodes and {edge_count} edges.")
    print("Plotting...")
    
    plt.figure(figsize=(20, 20)) # Large figure for many nodes
    
    # Draw nodes
    # Small node size to reduce clutter
    nx.draw_networkx_nodes(G, pos, node_size=10, node_color='skyblue')
    
    # Draw edges with arrows
    # arrowstyle='-|>' is a standard arrow
    # arrowsize=10 makes arrows visible but not huge
    # width=0.1 makes lines thin
    nx.draw_networkx_edges(G, pos, 
                           arrows=True, 
                           arrowstyle='-|>', 
                           arrowsize=8, 
                           edge_color='gray', 
                           width=0.3,
                           alpha=0.6)
    
    # Optional: Draw labels for corners only to orient
    labels = {}
    corners = [0, w-1, (h-1)*w, h*w-1]
    for u in corners:
        if u in G.nodes:
            labels[u] = str(u)
    nx.draw_networkx_labels(G, pos, labels, font_size=12, font_color='red', font_weight='bold')

    plt.title(f"Grid Layout Graph (H={h}, W={w}, m={m})\n{graph.vertices} Nodes, {edge_count} Edges", fontsize=16)
    plt.axis('off')
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Graph visualization saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--height', type=int, default=50)
    parser.add_argument('--width', type=int, default=50)
    parser.add_argument('--m', type=int, default=8)
    parser.add_argument('--output', type=str, default="graph_layout.png")
    args = parser.parse_args()
    
    visualize(args.height, args.width, args.m, args.output)
