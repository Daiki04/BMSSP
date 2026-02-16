import os
import time
import argparse
import urllib.request
import gzip
import shutil
import random

from bmssp_impl.graph import Graph
from bmssp_impl.dijkstra import DijkstraSolver
from bmssp_impl.bmssp import BmsspSolver
from bmssp_impl.bmssp_strict import StrictBmsspSolver
from bmssp_impl.graph_loader import load_dimacs_graph, load_snap_graph, get_file_size_mb

# データセットの定義
DATASETS = {
    "rome": {
        "url": "http://users.diag.uniroma1.it/challenge9/data/rome/rome99.gr", # DIMACS
        # "url": "https://github.com/bzantium/bmssp-python/raw/main/data/Rome99.txt", # Alternative if official is down, but sticking to logic
        # Actually rome99.gr is often used.
        "filename": "rome99.gr",
        "loader": load_dimacs_graph,
        "is_directed": True,
        "source": 0, # 0-based index
        "target": None # Run SSSP
    },
    "facebook": {
        "url": "https://snap.stanford.edu/data/facebook_combined.txt.gz",
        "filename": "facebook_combined.txt",
        "loader": load_snap_graph,
        "is_directed": False,
        "source": 0,
        "target": None
    },
    "california": {
        "url": "https://snap.stanford.edu/data/roadNet-CA.txt.gz",
        "filename": "roadNet-CA.txt",
        "loader": load_snap_graph,
        "is_directed": False,
        "source": 0,
        "target": None
    }
}

DATA_DIR = "data"

def prepare_dataset(name):
    if name not in DATASETS:
        print(f"Dataset {name} not found.")
        return None
    
    info = DATASETS[name]
    os.makedirs(DATA_DIR, exist_ok=True)
    filepath = os.path.join(DATA_DIR, info["filename"])
    
    if os.path.exists(filepath):
        print(f"Dataset {name} found at {filepath}")
        return filepath
        
    print(f"Downloading {name} from {info['url']}...")
    try:
        url = info['url']
        if url.endswith('.gz'):
            compressed_path = filepath + ".gz"
            urllib.request.urlretrieve(url, compressed_path)
            print(f"Extracting {compressed_path}...")
            with gzip.open(compressed_path, 'rb') as f_in:
                with open(filepath, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            os.remove(compressed_path)
        else:
            urllib.request.urlretrieve(url, filepath)
        print("Download complete.")
        return filepath
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None

def run_benchmark(dataset_name):
    print(f"\n{'='*50}")
    print(f"Running Benchmark: {dataset_name}")
    print(f"{'='*50}")

    info = DATASETS[dataset_name]
    filepath = prepare_dataset(dataset_name)
    if not filepath:
        return

    # Load Graph
    start_load = time.time()
    graph = info['loader'](filepath, info['is_directed'])
    print(f"Graph loaded in {time.time() - start_load:.4f} seconds.")
    
    source = info.get('source', 0)
    # Ensure source is valid
    if source >= graph.vertices:
        source = 0
        
    print(f"Source Node: {source}")
    print("-" * 30)

    # 1. Dijkstra (Fibonacci Heap)    
    print("Running Dijkstra (Fibonacci Heap)...")
    dijkstra = DijkstraSolver(graph)
    
    start_time = time.time()
    d_dists, d_preds = dijkstra.solve(source)
    dijkstra_time = time.time() - start_time
    print(f"Dijkstra Time: {dijkstra_time:.4f} seconds")

    # 2. Heuristic BMSSP
    print("Running Heuristic BMSSP...")
    bmssp = BmsspSolver(graph)
    
    start_time = time.time()
    bmssp.solve(source) 
    bmssp_time = time.time() - start_time
    print(f"Heuristic BMSSP Time: {bmssp_time:.4f} seconds")

    # 3. Strict BMSSP
    print("Running Strict BMSSP...")
    strict_bmssp = StrictBmsspSolver(graph)
    
    start_time = time.time()
    strict_bmssp.solve(source)
    strict_time = time.time() - start_time
    print(f"Strict BMSSP Time:    {strict_time:.4f} seconds")

    # Verification
    print("-" * 30)
    print("Verifying correctness...")
    
    # Randomly check 10 reachable nodes
    reachable_nodes = [i for i, d in enumerate(d_dists) if d != float('inf')]
    if not reachable_nodes:
        print("No reachable nodes found!")
    else:
        check_count = min(10, len(reachable_nodes))
        samples = random.sample(reachable_nodes, check_count)
        
        match_heuristic = True
        match_strict = True
        
        for v in samples:
            d_dist = d_dists[v]
            h_dist = bmssp.distances[v]
            s_dist = strict_bmssp.distances[v]
            
            # Check Heuristic
            if abs(d_dist - h_dist) > 1e-9:
                print(f"Heuristic Mismatch at node {v}: Dijkstra={d_dist}, BMSSP={h_dist}")
                match_heuristic = False

            # Check Strict
            if abs(d_dist - s_dist) > 1e-9:
                print(f"Strict Mismatch at node {v}: Dijkstra={d_dist}, Strict={s_dist}")
                match_strict = False
        
        if match_heuristic:
             print("✅ Heuristic BMSSP Results Match! (Sampled)")
        else:
             print("❌ Heuristic BMSSP Results Mismatch! (Sampled)")

        if match_strict:
             print("✅ Strict BMSSP Results Match! (Sampled)")
        else:
             print("❌ Strict BMSSP Results Mismatch! (Sampled)")

    print(f"\nSpeedup (Dijkstra / Heuristic BMSSP): {dijkstra_time / bmssp_time:.2f}x")
    print(f"Speedup (Dijkstra / Strict BMSSP):    {dijkstra_time / strict_time:.2f}x")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=DATASETS.keys(), default='rome', nargs='?')
    parser.add_argument('--height', type=int, help='Height of the generated grid graph')
    parser.add_argument('--width', type=int, help='Width of the generated grid graph')
    parser.add_argument('--m', type=int, help='Number of edges for inner nodes in generated graph')
    args = parser.parse_args()
    
    if args.height and args.width and args.m:
        from bmssp_impl.generator import GraphGenerator
        print(f"Generating custom graph: H={args.height}, W={args.width}, M={args.m}")
        graph = GraphGenerator.generate_grid_graph(args.height, args.width, args.m)
        
        # Run benchmark logic directly for generated graph
        print("-" * 30)
        source = 0
        
        # 1. Dijkstra
        print("Running Dijkstra (Fibonacci Heap)...")
        dijkstra = DijkstraSolver(graph)
        start_time = time.time()
        d_dists, d_preds = dijkstra.solve(source)
        dijkstra_time = time.time() - start_time
        print(f"Dijkstra Time: {dijkstra_time:.4f} seconds")

        # 2. Heuristic BMSSP
        print("Running Heuristic BMSSP...")
        bmssp = BmsspSolver(graph)
        start_time = time.time()
        bmssp.solve(source)
        bmssp_time = time.time() - start_time
        print(f"Heuristic BMSSP Time: {bmssp_time:.4f} seconds")

        # 3. Strict BMSSP
        print("Running Strict BMSSP...")
        strict_bmssp = StrictBmsspSolver(graph)
        start_time = time.time()
        strict_bmssp.solve(source)
        strict_time = time.time() - start_time
        print(f"Strict BMSSP Time:    {strict_time:.4f} seconds")

        # Verification
        print("-" * 30)
        print("Verifying correctness (Full Check)...")
        
        # Check all nodes
        max_diff_heuristic = 0.0
        max_diff_strict = 0.0
        mismatches_heuristic = 0
        mismatches_strict = 0
        total_reachable = 0
        
        for i in range(graph.vertices):
            d_dist = d_dists[i]
            h_dist = bmssp.distances[i]
            s_dist = strict_bmssp.distances[i]
            
            if d_dist != float('inf'):
                total_reachable += 1
            
            # Check Heuristic
            if abs(d_dist - h_dist) > 1e-9:
                mismatches_heuristic += 1
                max_diff_heuristic = max(max_diff_heuristic, abs(d_dist - h_dist))

            # Check Strict
            if abs(d_dist - s_dist) > 1e-9:
                mismatches_strict += 1
                max_diff_strict = max(max_diff_strict, abs(d_dist - s_dist))

        print(f"Heuristic BMSSP: {mismatches_heuristic} mismatches. Max diff: {max_diff_heuristic}")
        print(f"Strict BMSSP:    {mismatches_strict} mismatches. Max diff: {max_diff_strict}")

        print(f"\nSpeedup (Dijkstra / Heuristic BMSSP): {dijkstra_time / bmssp_time:.2f}x")
        print(f"Speedup (Dijkstra / Strict BMSSP):    {dijkstra_time / strict_time:.2f}x")
        
    else:
        run_benchmark(args.dataset)
