import sys
import time
import random
from dataclasses import dataclass
from typing import Optional, Any

import networkx as nx
import matplotlib.pyplot as plt
from collections import deque

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

NODE_COUNTS: list[int] = [1, 10, 20, 50,
                          100, 200, 500, 1000, 2000, 5000, 10000]

sys.setrecursionlimit(200000)

REPEATS = 5

GraphType = dict[int, list[int]]

# ==========================================================
# 1) GENERATE TREE (Tree: connected, acyclic, E=V-1)
# ==========================================================


def generate_random_tree_adj(n_nodes: int, seed: int) -> tuple[GraphType, Optional[int]]:
    """
    Generate random labeled tree lalu ubah ke adjacency list python.
    Return: (adj_list, start_node) atau ({}, None) jika n_nodes=0.
    """
    if n_nodes <= 0:
        return {}, None

    T = nx.random_labeled_tree(n_nodes, seed=seed)
    adj_list: GraphType = nx.to_dict_of_lists(T)

    return adj_list, 0


# ==========================================================
# 2) BFS ITERATIVE
# ==========================================================
def bfs_iterative(graph: GraphType, start: int) -> int:
    """
    BFS iteratif (queue).
    Return jumlah node yang terkunjungi.
    """
    visited: set[int] = {start}
    q: deque[int] = deque([start])

    while q:
        u = q.popleft()
        for v in graph.get(u, []):
            if v not in visited:
                visited.add(v)
                q.append(v)

    return len(visited)


# ==========================================================
# 3) BFS RECURSIVE (queue-passing style)
# ==========================================================
def bfs_recursive(graph: GraphType, q: deque[int], visited: set[int]) -> None:
    """
    BFS rekursif berbasis queue.
    """
    if not q:
        return

    u = q.popleft()
    for v in graph.get(u, []):
        if v not in visited:
            visited.add(v)
            q.append(v)

    bfs_recursive(graph, q, visited)


# ==========================================================
# 4) BENCHMARK
# ==========================================================
@dataclass
class Row:
    n: int
    iter_s: float
    rec_s: Optional[float]
    note: str


def time_call(fn, *args, **kwargs) -> float:
    """
    Timing helper: pakai perf_counter untuk timing lebih presisi.
    """
    t0 = time.perf_counter()
    fn(*args, **kwargs)
    return time.perf_counter() - t0


def benchmark_one_n(n: int, repeats: int = REPEATS) -> Row:
    """
    Jalankan benchmark BFS iterative & recursive untuk ukuran n,
    ulang beberapa kali, ambil rata-rata.
    """
    iter_times: list[float] = []
    rec_times: list[float] = []
    rec_failed = False

    for r in range(repeats):
        # bedakan seed per repeat supaya tidak graph yang sama terus
        adj, start = generate_random_tree_adj(n, seed=RANDOM_SEED + r + n)
        if start is None:
            return Row(n=n, iter_s=0.0, rec_s=None, note="Empty graph")

        # ITERATIVE
        iter_times.append(time_call(bfs_iterative, adj, start))

        # RECURSIVE
        q = deque([start])
        visited = {start}
        try:
            rec_times.append(time_call(bfs_recursive, adj, q, visited))
        except RecursionError:
            rec_failed = True
            break

    iter_avg = sum(iter_times) / len(iter_times) if iter_times else 0.0

    if rec_failed or not rec_times:
        return Row(n=n, iter_s=iter_avg, rec_s=None, note="Recursive crashed (RecursionError)")

    rec_avg = sum(rec_times) / len(rec_times)

    if iter_avg < rec_avg:
        note = f"Iter faster ({(rec_avg - iter_avg) / rec_avg * 100:.1f}%)"
    elif rec_avg < iter_avg:
        note = f"Rec faster ({(iter_avg - rec_avg) / iter_avg * 100:.1f}%)"
    else:
        note = "Same"

    return Row(n=n, iter_s=iter_avg, rec_s=rec_avg, note=note)


def run_benchmark(node_counts: list[int]) -> list[Row]:
    print("\n" + "=" * 85)
    print("BENCHMARK BFS PADA RANDOM TREE (Iteratif vs Rekursif)".center(85))
    print("=" * 85)
    print(f"{'N':>8} | {'Iter avg (s)':>14} | {
          'Rec avg (s)':>14} | {'Keterangan':<35}")
    print("-" * 85)

    rows: list[Row] = []
    for n in node_counts:
        row = benchmark_one_n(n)
        rows.append(row)

        rec_str = f"{row.rec_s:.6f}" if row.rec_s is not None else "CRASH"
        print(f"{row.n:>8} | {row.iter_s:>14.6f} | {
              rec_str:>14} | {row.note:<35}")

    return rows


# ==========================================================
# 5) VISUALISASI
# ==========================================================
def plot_rows(rows: list[Row], filename: str = "tree_bfs_benchmark.png") -> None:
    x = [r.n for r in rows]
    y_iter = [r.iter_s for r in rows]

    x_rec = [r.n for r in rows if r.rec_s is not None]
    y_rec = [r.rec_s for r in rows if r.rec_s is not None]

    plt.figure(figsize=(10, 6))
    plt.plot(x, y_iter, marker="o", linestyle="-",
             label="Iterative BFS (Tree)")

    if x_rec:
        plt.plot(x_rec, y_rec, marker="x", linestyle="--",
                 label="Recursive BFS (Tree)")

    plt.title("Performance Benchmark: BFS on Random Trees")
    plt.xlabel("Jumlah Node (N)")
    plt.ylabel("Waktu Eksekusi Rata-rata (detik)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    plt.figtext(
        0.5, 0.01,
        "Catatan: Tree Graph (E = N-1). Versi rekursif bisa crash untuk N besar karena recursion depth.",
        wrap=True, ha="center", fontsize=9
    )

    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"\nGrafik disimpan: {filename}")
    plt.show()


# ==========================================================
# 6) MAIN
# ==========================================================
if __name__ == "__main__":
    rows = run_benchmark(NODE_COUNTS)
    plot_rows(rows)
