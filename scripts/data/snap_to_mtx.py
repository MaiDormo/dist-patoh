#!/usr/bin/env python3
"""Convert SNAP edge-list gzip files to Matrix Market format (.mtx).
Remaps node IDs to 0..N-1 to ensure contiguous 1-based Matrix Market indices.
Handles both directed and undirected graphs (with symmetric banner and upper triangular pairs).
"""
import gzip
import os
import sys

def convert_snap(src_gz, dst_mtx, force_symmetric=False):
    print(f"Converting {src_gz} -> {dst_mtx}...")
    is_undirected = force_symmetric
    node_map = {}
    edges = set()
    
    with gzip.open(src_gz, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if "undirected" in line.lower():
                    is_undirected = True
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u_raw, v_raw = int(parts[0]), int(parts[1])
            if u_raw not in node_map:
                node_map[u_raw] = len(node_map)
            if v_raw not in node_map:
                node_map[v_raw] = len(node_map)
            u, v = node_map[u_raw], node_map[v_raw]
            if u == v:
                continue
            if is_undirected:
                r, c = min(u, v), max(u, v)
                edges.add((r + 1, c + 1))
            else:
                edges.add((u + 1, v + 1))
            
    n = len(node_map)
    m = len(edges)
    sorted_edges = sorted(edges)
    print(f"  Parsed {n} vertices, {m} edges (is_undirected={is_undirected}).")
    
    qualifier = "symmetric" if is_undirected else "general"
    with open(dst_mtx, "w") as f:
        f.write(f"%%MatrixMarket matrix coordinate pattern {qualifier}\n")
        f.write(f"{n} {n} {m}\n")
        for u, v in sorted_edges:
            f.write(f"{u} {v}\n")
    print(f"  Saved {dst_mtx} ({os.path.getsize(dst_mtx):,} bytes).")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: snap_to_mtx.py input.txt.gz output.mtx [--symmetric]")
        sys.exit(1)
    force_sym = "--symmetric" in sys.argv
    convert_snap(sys.argv[1], sys.argv[2], force_symmetric=force_sym)
