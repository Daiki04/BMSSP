import random
from bmssp_impl.graph import Graph
from bmssp_impl.bmssp_strict import StrictBmsspSolver
from bmssp_impl.dijkstra import DijkstraSolver

def test_strict_bmssp():
    # 1. Provide a seed for reproducibility
    random.seed(42)
    
    # 2. Generate a random graph
    n = 100
    m = 500
    graph = Graph(n)
    
    print(f"Generating graph with {n} nodes and {m} edges...")
    for _ in range(m):
        u = random.randint(0, n - 1)
        v = random.randint(0, n - 1)
        w = random.uniform(0.1, 10.0)
        graph.add_edge(u, v, w)
        
    source = 0
    
    # 3. Run Dijkstra (Ground Truth)
    print("Running Dijkstra...")
    dijkstra = DijkstraSolver(graph)
    d_dists, _ = dijkstra.solve(source)
    
    # 4. Run Strict BMSSP
    print("Running Strict BMSSP...")
    bmssp = StrictBmsspSolver(graph)
    # Configure beta slightly lower to force more levels if possible, 
    # though for n=100 it might hit base case quickly.
    bmssp.base_case_threshold = 10 # Force recursion
    
    # Solve returns (dist, path) for single goal, but we want all dists for verification.
    # The solver stores results in .distances
    bmssp.solve(source)
    b_dists = bmssp.distances
    
    # 5. Compare
    print("Comparing results...")
    match = True
    for i in range(n):
        d1 = d_dists[i]
        d2 = b_dists[i]
        
        # Handle unreachable nodes
        if d1 == float('inf') and d2 == float('inf'):
            continue
            
        if abs(d1 - d2) > 1e-9:
            print(f"Mismatch at node {i}: Dijkstra={d1}, BMSSP={d2}")
            match = False
            break
            
    if match:
        print("SUCCESS: Results match perfectly!")
    else:
        print("FAILURE: Results do not match.")

if __name__ == "__main__":
    test_strict_bmssp()
