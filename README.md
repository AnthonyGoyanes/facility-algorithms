# Facility Layout Optimizer

A Streamlit web app for facility layout planning with manual grid painting,
flow/relationship matrix editing, and nine optimization algorithms.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## Workflow

### Step 1 — Set grid size
In the sidebar, choose the number of rows and columns (max 40 × 40).
Each cell represents a **10 ft × 10 ft** area.

### Step 2 — Add departments
Enter a name and target size (cells) for each department. Departments can
be removed at any time; the grid and matrices update automatically.

### Step 3 — Paint the layout
Select a department from the **Paint Tool** selector and click grid cells to
assign them. Switch to the **Eraser** to clear cells.

### Step 4 — Enter flow and relationship data
In the **Flow & Relationship Matrices** tab:
- **Flow matrix**: trips/hour, loads/day, or any flow volume between depts.
- **Relationship matrix**: closeness ratings (A=6, E=5, I=4, O=3, U=2, X=1).

### Step 5 — Run optimization
In the **Optimize** tab, select algorithms and click **Run**.

---

## Algorithms

| Algorithm | Type | Description |
|---|---|---|
| **CRAFT** | Improvement | Exhaustive pairwise dept swaps; accepts the best improving swap per pass; repeats until convergence. |
| **Simulated Annealing** | Improvement | Random swap moves accepted probabilistically; geometric cooling schedule. |
| **Tabu Search** | Improvement | Systematic swap neighbourhood with a short-term tabu list; aspiration criterion overrides tabu for global-best improving moves. |
| **Genetic Algorithm** | Improvement | Population of dept-assignment permutations; PMX crossover, swap mutation, elitism. |
| **QAP** | Improvement | Quadratic Assignment Problem: exact enumeration for ≤ 7 depts; random-restart 2-opt for larger problems. |
| **ALDEP** | Construction | Column-by-column placement ordered by Total Closeness Rating and relationship to already-placed depts. |
| **CORELAP** | Construction | Centre-outward BFS placement; each dept placed adjacent to its most related placed neighbour. |
| **Adjacency Score** | Scoring | Sums relationship weights for all orthogonally touching dept pairs (higher = better). |
| **Z-Score** | Scoring | Compares current layout cost to distribution of randomly shuffled assignments; z < 0 means better than average. |

### Notes on swap semantics
All improvement algorithms swap **dept identities**, not cell positions. Each
painted region (shape) stays fixed; algorithms find the best assignment of
dept labels to those shapes. This handles unequal-area departments cleanly.

### Construction heuristics
ALDEP and CORELAP build a **fresh layout** from scratch using each dept's
target size. The resulting grid ignores your painted layout. Use the
**Apply layout → Grid Editor** button to adopt a construction result.

---

## File Structure

```
facility_layout/
├── app.py           ← Streamlit UI + state management
├── algorithms.py    ← All optimization and scoring algorithms
├── requirements.txt ← Python dependencies
└── README.md        ← This file
```

---

## Troubleshooting

**Click painting doesn't work** → Make sure `streamlit-plotly-events` is
installed (`pip install streamlit-plotly-events`). The app falls back to
Streamlit's native `on_select` if the package is missing.

**GA or QAP is slow** → Reduce population/generations for GA, or keep dept
count ≤ 7 for exact QAP. For larger problems, QAP uses random-restart 2-opt
automatically.

**Algorithms show no improvement** → Check that flow and/or relationship
matrix values are non-zero. All improvement algorithms start from the current
painted layout and cannot improve if there are no flow/rel weights defined.
