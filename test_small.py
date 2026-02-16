from bmssp_impl.graph import Graph
from bmssp_impl.dijkstra import DijkstraSolver
from bmssp_impl.bmssp import BmsspSolver

def test_small_graph():
    print("Testing on small graph...")
    g = Graph(6)
    # 0 -> 1 (4)
    # 0 -> 2 (2)
    # 1 -> 2 (5)
    # 1 -> 3 (10)
    # 2 -> 4 (3)
    # 4 -> 3 (4)
    # 3 -> 5 (11)
    
    g.add_edge(0, 1, 4.0)
    g.add_edge(0, 2, 2.0)
    g.add_edge(1, 2, 5.0)
    g.add_edge(1, 3, 10.0)
    g.add_edge(2, 4, 3.0)
    g.add_edge(4, 3, 4.0)
    g.add_edge(3, 5, 11.0)
    
    # Expected Shortest Paths from 0:
    # 0: 0
    # 1: 4
    # 2: 2
    # 4: 2+3 = 5
    # 3: 2+3+4 = 9 (via 0->2->4->3) vs 4+10=14 (via 0->1->3). Min is 9.
    # 5: 9+11 = 20
    
    expected = [0.0, 4.0, 2.0, 9.0, 5.0, 20.0]
    
    print("Running Dijkstra...")
    dijkstra = DijkstraSolver(g)
    d_dists, _ = dijkstra.solve(0)
    print(f"Dijkstra Dists: {d_dists}")
    
    assert d_dists == expected, f"Dijkstra failed! Expected {expected}, got {d_dists}"
    print("Dijkstra Passed.")

    print("Running BMSSP...")
    bmssp = BmsspSolver(g)
    # Force BMSSP logic even for small graph by setting n threshold temporarily high or 
    # relying on the strict implementation. 
    # Wait, I set the threshold to 1000 in bmssp.py.
    # To test actual BMSSP logic, I need to mock n or change the threshold locally?
    # Or I can just trust the fallback for now, and rely on real benchmark for BMSSP logic.
    # BUT I want to verify BMSSP logic correctness.
    # I will subclass BmsspSolver and override the check.
    
    class TestBmsspSolver(BmsspSolver):
        def solve(self, source, goal=None):
            # Bypass the small graph check to force BMSSP logic
            self.distances = [float('inf')] * self.n
            self.predecessors = [None] * self.n
            self.complete = [False] * self.n
            self.best_goal = float('inf')
            self.distances[source] = 0.0
            
            # Recalculate k and t for small graph
            # n=6. log2(6) ~ 2.58. 
            # k = 2.58^(1/3) * 2 ~ 1.37 * 2 = 2.74 -> 3 (max(k,3))
            # t = 2.58^(2/3) ~ 1.88 -> 2 (max(t,2))
            # max_level = ceil(2.58 / 2) = 2.
            
            self.k = 3
            self.t = 2
            max_level = 2
            
            self._bmssp(max_level, float('inf'), [source], goal)
            return None

    bmssp_test = TestBmsspSolver(g)
    bmssp_test.solve(0)
    print(f"BMSSP Dists:    {bmssp_test.distances}")
    
    assert bmssp_test.distances == expected, f"BMSSP failed! Expected {expected}, got {bmssp_test.distances}"
    print("BMSSP Passed.")

if __name__ == "__main__":
    test_small_graph()
