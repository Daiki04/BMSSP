import time
import argparse
import matplotlib.pyplot as plt
import csv
from bmssp_impl.generator import GraphGenerator
from bmssp_impl.dijkstra import DijkstraSolver
from bmssp_impl.bmssp import BmsspSolver

def run_experiment(h=50, w=50, m_values=None):
    if m_values is None:
        # Default range: 2, 4, 8, 16, 32, 64, 128, 256
        m_values = [2, 4, 8, 16, 32, 64, 128, 256]
        # m_values = [50 * (i+1) for i in range(100)]
    
    results = []
    
    print(f"Running experiment on {h}x{w} grid (N={h*w}) with varying m={m_values}")
    
    for m in m_values:
        print(f"\nProcessing m={m}...")
        
        # 1. Generate Graph
        try:
            graph = GraphGenerator.generate_grid_graph(h, w, m)
        except Exception as e:
            print(f"Failed to generate graph for m={m}: {e}")
            continue
            
        source = 0
        total_edges = sum(len(adj) for adj in graph.adj)
        
        # 2. Run Dijkstra
        dijkstra = DijkstraSolver(graph)
        start_d = time.time()
        d_dists, _ = dijkstra.solve(source)
        d_time = time.time() - start_d
        
        # 3. Run BMSSP
        bmssp = BmsspSolver(graph)
        start_b = time.time()
        bmssp.solve(source)
        b_time = time.time() - start_b
        
        speedup = d_time / b_time if b_time > 0 else 0
        
        # Verification
        # d_dists is now available from return value
        # bmssp.distances is already available
        
        mismatches = 0
        max_diff = 0.0
        
        for i in range(graph.vertices):
            d_d = d_dists[i]
            b_d = bmssp.distances[i]
            
            if d_d == float('inf') and b_d != float('inf'):
                mismatches += 1
            elif d_d != float('inf') and b_d == float('inf'):
                mismatches += 1
            elif d_d != float('inf'):
                diff = abs(d_d - b_d)
                if diff > max_diff:
                    max_diff = diff
                if diff > 1e-9:
                    mismatches += 1

        print(f"  Edges: {total_edges}")
        print(f"  Dijkstra: {d_time:.5f}s")
        print(f"  BMSSP:    {b_time:.5f}s")
        print(f"  Speedup:  {speedup:.2f}x")
        
        if mismatches == 0:
            print(f"  Status:   ✅ Match (Max Diff: {max_diff:.2e})")
        else:
            print(f"  Status:   ❌ Mismatch ({mismatches} errors, Max Diff: {max_diff:.2e})")
        
        results.append({
            "m": m,
            "edges": total_edges,
            "dijkstra_time": d_time,
            "bmssp_time": b_time,
            "speedup": speedup,
            "mismatches": mismatches
        })

    # Save to CSV
    csv_file = "experiment_results.csv"
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["m", "edges", "dijkstra_time", "bmssp_time", "speedup", "mismatches"])
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {csv_file}")
    
    # Visualization
    try:
        plot_results(results, h, w)
    except Exception as e:
        print(f"Visualization failed: {e}")

def plot_results(results, h, w):
    m_vals = [r['m'] for r in results]
    d_times = [r['dijkstra_time'] for r in results]
    b_times = [r['bmssp_time'] for r in results]
    
    plt.figure(figsize=(10, 6))
    plt.plot(m_vals, d_times, marker='o', label='Dijkstra (Fibonacci Heap)', color='blue')
    plt.plot(m_vals, b_times, marker='s', label='BMSSP', color='red')
    
    plt.xlabel('m (Number of edges per inner node)')
    plt.ylabel('Execution Time (seconds)')
    plt.title(f'Performance Comparison: Dijkstra vs BMSSP (Grid {h}x{w})')
    plt.legend()
    plt.grid(True)
    plt.xscale('log', base=2) # m doubles each step
    plt.yscale('log') # Log scale for time as well often helps see crossover
    
    plot_file = "experiment_plot.png"
    plt.savefig(plot_file)
    print(f"Plot saved to {plot_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--height', type=int, default=50)
    parser.add_argument('--width', type=int, default=50)
    parser.add_argument('--m_list', type=int, nargs='+', help='List of m values to test')
    args = parser.parse_args()
    
    run_experiment(args.height, args.width, args.m_list)
