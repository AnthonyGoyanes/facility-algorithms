"""
algorithms.py — Facility Layout Optimization Algorithms
=========================================================
Implements: Adjacency Scoring, Z-Score, CRAFT, ALDEP, CORELAP,
            QAP, Simulated Annealing, Genetic Algorithm, Tabu Search.

Grid convention
---------------
- grid[r, c]  = department ID (integer, 1-indexed)
- 0           = empty cell
- flow[i, j]  = flow from dept (i+1) to dept (j+1)  [0-indexed matrix]
- rel[i, j]   = closeness rating dept (i+1) ↔ dept (j+1) [0-indexed]
"""

import numpy as np
import random
from itertools import permutations


# ─────────────────────────────────────────────────────────────────
# Shared utilities
# ─────────────────────────────────────────────────────────────────

def _euclidean(c1, c2) -> float:
    if c1 is None or c2 is None:
        return 0.0
    return float(np.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2))


def _centroids(grid: np.ndarray, n: int) -> dict:
    """Return {dept_id: np.array([row, col])} for depts 1..n present in grid."""
    out = {}
    for d in range(1, n + 1):
        pos = np.argwhere(grid == d)
        out[d] = pos.mean(axis=0) if len(pos) else None
    return out


def score_flow_distance(grid: np.ndarray, flow: np.ndarray, n: int) -> float:
    """
    Total weighted flow-distance cost.
      Cost = Σ_{i<j} (flow[i,j] + flow[j,i]) × Euclidean(centroid_i, centroid_j)
    Lower is better.
    """
    c = _centroids(grid, n)
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = _euclidean(c.get(i + 1), c.get(j + 1))
            total += (flow[i, j] + flow[j, i]) * d
    return total


def _placed_ids(grid: np.ndarray, n: int) -> list:
    return [d for d in range(1, n + 1) if np.any(grid == d)]


def _swap(grid: np.ndarray, a: int, b: int) -> np.ndarray:
    """Swap dept IDs a ↔ b everywhere in a copy of grid."""
    g = grid.copy()
    g[grid == a] = b
    g[grid == b] = a
    return g


# ─────────────────────────────────────────────────────────────────
# 1. Adjacency Score
# ─────────────────────────────────────────────────────────────────

def score_adjacency(grid: np.ndarray, rel: np.ndarray, n: int) -> float:
    """
    Sum relationship weights for all unique orthogonally adjacent dept pairs.
    Higher is better.
    """
    rows, cols = grid.shape
    total = 0.0
    seen = set()
    for r in range(rows):
        for c in range(cols):
            a = int(grid[r, c])
            if a == 0:
                continue
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    b = int(grid[nr, nc])
                    if b and b != a:
                        pair = (min(a, b) - 1, max(a, b) - 1)
                        if pair not in seen and pair[0] < n and pair[1] < n:
                            seen.add(pair)
                            total += rel[pair[0], pair[1]] + rel[pair[1], pair[0]]
    return total


# ─────────────────────────────────────────────────────────────────
# 2. Z-Score Analysis
# ─────────────────────────────────────────────────────────────────

def score_zscore(
    grid: np.ndarray,
    flow: np.ndarray,
    n: int,
    n_random: int = 200,
    seed: int = 42,
) -> tuple:
    """
    Compare current layout cost against n_random randomly shuffled assignments
    (cell shapes fixed, dept-ID assignment randomised).

    Returns (z_score, mean_random_cost, std_random_cost)
      z < 0  →  better than the average random layout
      z > 0  →  worse than the average random layout
    """
    rng = random.Random(seed)
    current_cost = score_flow_distance(grid, flow, n)

    dept_cells = {d: list(zip(*np.where(grid == d)))
                  for d in range(1, n + 1) if np.any(grid == d)}
    placed = sorted(dept_cells)
    k = len(placed)
    if k < 2:
        return 0.0, current_cost, 0.0

    groups = [dept_cells[d] for d in placed]
    random_costs = []
    for _ in range(n_random):
        perm = list(range(k))
        rng.shuffle(perm)
        rg = np.zeros_like(grid)
        for slot, src in enumerate(perm):
            did = placed[slot]
            for r, c in groups[src]:
                rg[r, c] = did
        random_costs.append(score_flow_distance(rg, flow, n))

    mean_r = float(np.mean(random_costs))
    std_r  = float(np.std(random_costs))
    z = (current_cost - mean_r) / std_r if std_r > 1e-9 else 0.0
    return z, mean_r, std_r


# ─────────────────────────────────────────────────────────────────
# 3. CRAFT
# ─────────────────────────────────────────────────────────────────

def craft_optimize(
    grid: np.ndarray,
    flow: np.ndarray,
    n: int,
) -> tuple:
    """
    CRAFT: repeatedly evaluate all pairwise dept swaps; accept the best
    improving swap; stop when no swap improves cost.
    """
    cur = grid.copy()
    cur_cost = score_flow_distance(cur, flow, n)

    improved = True
    while improved:
        improved = False
        ids = _placed_ids(cur, n)
        best_cost, best_swap = cur_cost, None

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                trial = _swap(cur, ids[i], ids[j])
                c = score_flow_distance(trial, flow, n)
                if c < best_cost:
                    best_cost, best_swap = c, (ids[i], ids[j])

        if best_swap:
            cur = _swap(cur, *best_swap)
            cur_cost = best_cost
            improved = True

    return cur, cur_cost


# ─────────────────────────────────────────────────────────────────
# 4. Simulated Annealing
# ─────────────────────────────────────────────────────────────────

def sa_optimize(
    grid: np.ndarray,
    flow: np.ndarray,
    n: int,
    T0: float = 1000.0,
    cooling: float = 0.995,
    max_iter: int = 5000,
    seed: int = 0,
) -> tuple:
    """SA over dept-swap neighbourhood with geometric cooling."""
    rng = random.Random(seed)
    cur = grid.copy()
    cur_cost = score_flow_distance(cur, flow, n)
    best, best_cost = cur.copy(), cur_cost

    ids = _placed_ids(cur, n)
    if len(ids) < 2:
        return cur, cur_cost

    T = T0
    for _ in range(int(max_iter)):
        a, b = rng.sample(ids, 2)
        trial = _swap(cur, a, b)
        tc = score_flow_distance(trial, flow, n)
        delta = tc - cur_cost
        if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-9)):
            cur, cur_cost = trial, tc
            if cur_cost < best_cost:
                best, best_cost = cur.copy(), cur_cost
        T *= cooling
        if T < 1e-6:
            break

    return best, best_cost


# ─────────────────────────────────────────────────────────────────
# 5. Tabu Search
# ─────────────────────────────────────────────────────────────────

def tabu_optimize(
    grid: np.ndarray,
    flow: np.ndarray,
    n: int,
    max_iter: int = 300,
    tabu_tenure: int = 20,
    seed: int = 0,
) -> tuple:
    """
    Tabu Search with aspiration criterion:
    a tabu move is accepted if it improves the global best.
    """
    cur = grid.copy()
    cur_cost = score_flow_distance(cur, flow, n)
    best, best_cost = cur.copy(), cur_cost
    ids = _placed_ids(cur, n)
    if len(ids) < 2:
        return cur, cur_cost

    tabu: list = []

    for _ in range(int(max_iter)):
        bn_cost = float("inf")
        best_move = best_nb = None

        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                move = (ids[i], ids[j])
                trial = _swap(cur, ids[i], ids[j])
                c = score_flow_distance(trial, flow, n)
                # Allow tabu move only via aspiration
                if move in tabu and c >= best_cost:
                    continue
                if c < bn_cost:
                    bn_cost, best_move, best_nb = c, move, trial

        if best_nb is None:
            break

        cur, cur_cost = best_nb, bn_cost
        tabu.append(best_move)
        if len(tabu) > tabu_tenure:
            tabu.pop(0)
        if cur_cost < best_cost:
            best, best_cost = cur.copy(), cur_cost

    return best, best_cost


# ─────────────────────────────────────────────────────────────────
# 6. Genetic Algorithm
# ─────────────────────────────────────────────────────────────────

def ga_optimize(
    grid: np.ndarray,
    flow: np.ndarray,
    n: int,
    pop_size: int = 50,
    generations: int = 100,
    mutation_rate: float = 0.15,
    seed: int = 0,
) -> tuple:
    """
    GA over dept-to-shape-slot permutations.
    Chromosome c: c[slot] = index into placed[] for which dept occupies that slot.
    Operators: PMX crossover, swap mutation, elitism.
    """
    rng = random.Random(seed)

    dept_cells = {d: list(zip(*np.where(grid == d)))
                  for d in range(1, n + 1) if np.any(grid == d)}
    placed = sorted(dept_cells)
    k = len(placed)
    if k < 2:
        return grid.copy(), score_flow_distance(grid, flow, n)

    groups = [dept_cells[d] for d in placed]

    def decode(chrom):
        g = np.zeros_like(grid)
        for slot, src in enumerate(chrom):
            did = placed[slot]
            for r, c in groups[src]:
                g[r, c] = did
        return g

    def cost(chrom):
        return score_flow_distance(decode(chrom), flow, n)

    def fitness(chrom):
        return -cost(chrom)

    def pmx(p1, p2):
        sz = len(p1)
        a, b = sorted(rng.sample(range(sz), 2))
        child = [-1] * sz
        child[a:b+1] = p1[a:b+1]
        for idx in range(a, b+1):
            val = p2[idx]
            if val not in child:
                pos = idx
                while a <= pos <= b:
                    pos = p2.index(p1[pos])
                child[pos] = val
        for idx in range(sz):
            if child[idx] == -1:
                child[idx] = p2[idx]
        return child

    def mutate(c):
        c = c[:]
        for i in range(len(c)):
            if rng.random() < mutation_rate:
                j = rng.randint(0, len(c) - 1)
                c[i], c[j] = c[j], c[i]
        return c

    def tournament(pop, fits):
        idxs = rng.sample(range(len(pop)), min(3, len(pop)))
        return pop[max(idxs, key=lambda x: fits[x])]

    pop = [list(range(k))]
    for _ in range(pop_size - 1):
        c = list(range(k)); rng.shuffle(c); pop.append(c)

    best_c = pop[0][:]
    best_f = fitness(best_c)

    for _ in range(int(generations)):
        fits = [fitness(c) for c in pop]
        for i, f in enumerate(fits):
            if f > best_f:
                best_f = f; best_c = pop[i][:]

        new_pop = [best_c[:]]
        while len(new_pop) < pop_size:
            new_pop.append(mutate(pmx(tournament(pop, fits), tournament(pop, fits))))
        pop = new_pop

    g = decode(best_c)
    return g, score_flow_distance(g, flow, n)


# ─────────────────────────────────────────────────────────────────
# 7. QAP — Quadratic Assignment Problem
# ─────────────────────────────────────────────────────────────────

def qap_optimize(
    grid: np.ndarray,
    flow: np.ndarray,
    n: int,
    max_restarts: int = 100,
    seed: int = 0,
) -> tuple:
    """
    QAP: minimise Σ_{i≠j} flow[i,j] × dist(centroid_i, centroid_j).
    k ≤ 7 → exhaustive enumeration; k > 7 → random-restart 2-opt.
    """
    rng = random.Random(seed)
    dept_cells = {d: list(zip(*np.where(grid == d)))
                  for d in range(1, n + 1) if np.any(grid == d)}
    placed = sorted(dept_cells)
    k = len(placed)
    if k < 2:
        return grid.copy(), score_flow_distance(grid, flow, n)

    groups = [dept_cells[d] for d in placed]
    locs = [np.array(g).mean(axis=0) for g in groups]

    # Pre-compute slot distance matrix
    dm = np.array([[_euclidean(locs[i], locs[j]) for j in range(k)] for i in range(k)])

    def perm_cost(perm):
        total = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                pi = placed[perm[i]] - 1
                pj = placed[perm[j]] - 1
                total += (flow[pi, pj] + flow[pj, pi]) * dm[i, j]
        return total

    best_p = list(range(k))
    best_c = perm_cost(best_p)

    if k <= 7:
        for perm in permutations(range(k)):
            c = perm_cost(list(perm))
            if c < best_c:
                best_c = c; best_p = list(perm)
    else:
        for _ in range(max_restarts):
            perm = list(range(k)); rng.shuffle(perm)
            imp = True
            while imp:
                imp = False
                for i in range(k):
                    for j in range(i + 1, k):
                        perm[i], perm[j] = perm[j], perm[i]
                        c = perm_cost(perm)
                        if c < best_c:
                            best_c = c; best_p = perm[:]; imp = True
                        else:
                            perm[i], perm[j] = perm[j], perm[i]

    out = np.zeros_like(grid)
    for slot, src in enumerate(best_p):
        did = placed[slot]
        for r, c in groups[src]:
            out[r, c] = did
    return out, score_flow_distance(out, flow, n)


# ─────────────────────────────────────────────────────────────────
# 8. ALDEP — Automated Layout DEsign Program
# ─────────────────────────────────────────────────────────────────

def aldep_construct(
    rel: np.ndarray,
    n: int,
    rows: int,
    cols: int,
    departments: list,
) -> np.ndarray:
    """
    ALDEP construction heuristic.
    Scans the grid column-by-column; places departments in order of
    descending TCR, breaking ties by relationship to already-placed depts.
    """
    dept_sizes = {d["id"]: d["size"] for d in departments}
    tcr = {i + 1: float(np.sum(rel[i]) - rel[i, i]) for i in range(n)}

    new_grid = np.zeros((rows, cols), dtype=int)
    # Column-by-column scan order
    free_cells = [(r, c) for c in range(cols) for r in range(rows)]
    ptr = [0]

    def place(dept_id, size):
        cnt = 0
        while ptr[0] < len(free_cells) and cnt < size:
            r, c = free_cells[ptr[0]]; ptr[0] += 1
            if new_grid[r, c] == 0:
                new_grid[r, c] = dept_id; cnt += 1

    unplaced = sorted(range(1, n + 1), key=lambda x: tcr[x], reverse=True)
    placed = []

    while unplaced:
        if not placed:
            did = unplaced.pop(0)
        else:
            did = max(unplaced,
                      key=lambda uid: max(rel[uid - 1, p - 1] for p in placed))
            unplaced.remove(did)
        place(did, dept_sizes.get(did, 4))
        placed.append(did)

    return new_grid


# ─────────────────────────────────────────────────────────────────
# 9. CORELAP — COmputerized RELationship LAyout Planning
# ─────────────────────────────────────────────────────────────────

def corelap_construct(
    rel: np.ndarray,
    n: int,
    rows: int,
    cols: int,
    departments: list,
) -> np.ndarray:
    """
    CORELAP construction heuristic.
    Places depts starting at grid centre, expanding outward via BFS.
    Each new dept is placed adjacent to its most related placed neighbour.
    """
    dept_sizes = {d["id"]: d["size"] for d in departments}
    tcr = {i + 1: float(np.sum(rel[i]) - rel[i, i]) for i in range(n)}
    new_grid = np.zeros((rows, cols), dtype=int)
    placed = []
    unplaced = sorted(range(1, n + 1), key=lambda x: tcr[x], reverse=True)

    def flood_fill(dept_id: int, size: int, start_cells: list) -> None:
        """BFS-fill `size` empty cells starting from `start_cells`."""
        from collections import deque
        visited = set()
        q = deque()
        for cell in start_cells:
            if cell not in visited:
                visited.add(cell)
                q.append(cell)
        placed_count = 0
        while q and placed_count < size:
            r, c = q.popleft()
            if new_grid[r, c] != 0:
                continue
            new_grid[r, c] = dept_id
            placed_count += 1
            for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                nr, nc = r+dr, c+dc
                if 0<=nr<rows and 0<=nc<cols and (nr,nc) not in visited:
                    visited.add((nr,nc)); q.append((nr,nc))

    def border_cells_of(dept_id: int) -> list:
        pos = np.argwhere(new_grid == dept_id)
        if len(pos) == 0:
            return []
        centroid = pos.mean(axis=0)
        border = []
        for r, c in pos:
            for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
                nr, nc = r+dr, c+dc
                if 0<=nr<rows and 0<=nc<cols and new_grid[nr,nc]==0:
                    border.append((nr,nc))
        # sort by distance to centroid
        border = sorted(set(border),
                        key=lambda rc: abs(rc[0]-centroid[0])+abs(rc[1]-centroid[1]))
        return border

    while unplaced:
        if not placed:
            did = unplaced.pop(0)
            # Start at centre
            cr, cc = rows//2, cols//2
            start = sorted(
                [(r,c) for r in range(rows) for c in range(cols)],
                key=lambda rc: abs(rc[0]-cr)+abs(rc[1]-cc)
            )
        else:
            did = max(unplaced,
                      key=lambda uid: sum(rel[uid-1, p-1] for p in placed))
            unplaced.remove(did)
            anchor = max(placed, key=lambda p: rel[did-1, p-1])
            start = border_cells_of(anchor)
            if not start:
                start = [(r,c) for r in range(rows) for c in range(cols)
                         if new_grid[r,c]==0]

        flood_fill(did, dept_sizes.get(did, 4), start)
        placed.append(did)

    return new_grid
