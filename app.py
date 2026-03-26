"""
app.py — Facility Layout Optimizer (Streamlit)
================================================
Run with:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import pandas as pd

from algorithms import (
    score_flow_distance, score_adjacency, score_zscore,
    craft_optimize, sa_optimize, tabu_optimize, ga_optimize,
    qap_optimize, aldep_construct, corelap_construct,
)

# ─────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Facility Layout Optimizer",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# Color palette (up to 20 departments)
# ─────────────────────────────────────────────────────────────────

_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
    "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#AEC7E8",
    "#FFBB78", "#98DF8A", "#FF9896", "#C5B0D5", "#C49C94",
]

def _color(dept_id: int) -> str:
    if dept_id == 0:
        return "#EEEEEE"
    return _PALETTE[(dept_id - 1) % len(_PALETTE)]


# ─────────────────────────────────────────────────────────────────
# Session-state initialisation
# ─────────────────────────────────────────────────────────────────

_DEFAULTS = dict(
    grid_rows=10,
    grid_cols=10,
    departments=[],   # list of {"id", "name", "size"}
    grid=None,        # np.ndarray
    flow=None,        # NxN ndarray
    rel=None,         # NxN ndarray
    active_dept=0,    # 0 = eraser
    opt_results={},   # algorithm output cache
)

def _init():
    for k, v in _DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if st.session_state.grid is None:
        st.session_state.grid = np.zeros(
            (st.session_state.grid_rows, st.session_state.grid_cols), dtype=int
        )

_init()


# ─────────────────────────────────────────────────────────────────
# State helpers
# ─────────────────────────────────────────────────────────────────

def _resize_grid(new_rows: int, new_cols: int):
    old = st.session_state.grid
    g = np.zeros((new_rows, new_cols), dtype=int)
    r = min(old.shape[0], new_rows)
    c = min(old.shape[1], new_cols)
    g[:r, :c] = old[:r, :c]
    st.session_state.grid = g


def _add_dept(name: str, size: int):
    did = len(st.session_state.departments) + 1
    st.session_state.departments.append({"id": did, "name": name, "size": size})
    n = len(st.session_state.departments)
    # Expand flow/rel matrices
    if st.session_state.flow is None:
        st.session_state.flow = np.zeros((n, n), dtype=float)
        st.session_state.rel  = np.zeros((n, n), dtype=float)
    else:
        nf = np.zeros((n, n), dtype=float)
        nr = np.zeros((n, n), dtype=float)
        nf[:n-1, :n-1] = st.session_state.flow
        nr[:n-1, :n-1] = st.session_state.rel
        st.session_state.flow = nf
        st.session_state.rel  = nr


def _remove_dept(did: int):
    depts = st.session_state.departments
    idx = next((i for i, d in enumerate(depts) if d["id"] == did), None)
    if idx is None:
        return
    g = st.session_state.grid
    g[g == did] = 0
    for higher in range(did + 1, len(depts) + 1):
        g[g == higher] = higher - 1
    st.session_state.grid = g
    depts.pop(idx)
    for i, d in enumerate(depts):
        d["id"] = i + 1
    if st.session_state.flow is not None and len(depts) > 0:
        f = np.delete(np.delete(st.session_state.flow, idx, 0), idx, 1)
        r = np.delete(np.delete(st.session_state.rel,  idx, 0), idx, 1)
        st.session_state.flow = f
        st.session_state.rel  = r
    else:
        st.session_state.flow = None
        st.session_state.rel  = None
    if st.session_state.active_dept == did or st.session_state.active_dept > len(depts):
        st.session_state.active_dept = 0


def _dept_name(did: int) -> str:
    if did == 0:
        return "Empty"
    for d in st.session_state.departments:
        if d["id"] == did:
            return d["name"]
    return f"Dept {did}"


# ─────────────────────────────────────────────────────────────────
# Grid figure (Plotly heatmap)
# ─────────────────────────────────────────────────────────────────

def _make_figure(grid: np.ndarray, title: str = "Layout") -> go.Figure:
    rows, cols = grid.shape
    n = len(st.session_state.departments)

    # Build discrete colorscale: 0→grey, 1..n→palette
    max_val = max(n, 1)
    cs = [[0.0, "#EEEEEE"], [0.5 / (max_val + 1), "#EEEEEE"]]
    for i in range(1, n + 1):
        lo = (i - 0.5) / (max_val + 0.5)
        hi = (i + 0.5) / (max_val + 0.5)
        col = _color(i)
        cs.append([min(lo, 1.0), col])
        cs.append([min(hi, 1.0), col])
    if not cs or cs[-1][0] < 1.0:
        cs.append([1.0, cs[-1][1]])

    text = [[_dept_name(int(grid[r, c])) for c in range(cols)] for r in range(rows)]
    fontsize = max(6, min(11, int(220 / max(rows, cols))))

    fig = go.Figure(go.Heatmap(
        z=grid.astype(float),
        text=text,
        texttemplate="%{text}",
        textfont={"size": fontsize, "color": "white"},
        colorscale=cs,
        zmin=0, zmax=max_val,
        showscale=False,
        xgap=1, ygap=1,
        hovertemplate="Row %{y} · Col %{x}<br><b>%{text}</b><extra></extra>",
    ))

    cell_px = max(28, min(60, int(680 / max(rows, cols))))
    fig.update_layout(
        title=dict(text=title, font_size=14),
        xaxis=dict(tickmode="array", tickvals=list(range(cols)),
                   ticktext=[str(c) for c in range(cols)],
                   side="top", showgrid=False, zeroline=False),
        yaxis=dict(tickmode="array", tickvals=list(range(rows)),
                   ticktext=[str(r) for r in range(rows)],
                   autorange="reversed", showgrid=False, zeroline=False),
        margin=dict(l=40, r=10, t=70, b=10),
        height=rows * cell_px + 90,
        plot_bgcolor="#FFFFFF",
    )
    return fig


# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🏭 Facility Layout")
    st.caption("Optimizer")

    # ── Grid size ──
    with st.expander("📐 Grid Size", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            new_rows = st.number_input("Rows", 2, 40,
                                        value=st.session_state.grid_rows, step=1,
                                        key="inp_rows")
        with c2:
            new_cols = st.number_input("Cols", 2, 40,
                                        value=st.session_state.grid_cols, step=1,
                                        key="inp_cols")
        if (new_rows != st.session_state.grid_rows or
                new_cols != st.session_state.grid_cols):
            _resize_grid(new_rows, new_cols)
            st.session_state.grid_rows = new_rows
            st.session_state.grid_cols = new_cols
            st.rerun()
        st.caption(f"Each cell = 10 ft × 10 ft "
                   f"({new_rows*10} ft × {new_cols*10} ft total)")

    # ── Departments ──
    with st.expander("🏗 Departments", expanded=True):
        with st.form("add_dept", clear_on_submit=True):
            dname = st.text_input("Name", placeholder="e.g. Receiving")
            dsize = st.number_input("Target size (cells)", 1, 400, value=4)
            if st.form_submit_button("＋ Add Department") and dname.strip():
                _add_dept(dname.strip(), int(dsize))
                st.rerun()

        depts = st.session_state.departments
        if depts:
            for d in depts:
                ca, cb = st.columns([5, 1])
                with ca:
                    painted = int(np.sum(st.session_state.grid == d["id"]))
                    st.markdown(
                        f"<span style='background:{_color(d['id'])};"
                        f"color:white;padding:1px 6px;border-radius:3px;"
                        f"font-size:12px'>&nbsp;{d['id']}&nbsp;</span>"
                        f" **{d['name']}** &nbsp;"
                        f"<span style='font-size:11px;color:grey'>"
                        f"{painted}/{d['size']} cells</span>",
                        unsafe_allow_html=True,
                    )
                with cb:
                    if st.button("✕", key=f"rm_{d['id']}"):
                        _remove_dept(d["id"])
                        st.rerun()

    # ── Paint tool ──
    if st.session_state.departments:
        with st.expander("🖌 Paint Tool", expanded=True):
            options = {0: "🧹  Erase"} | {
                d["id"]: f"■  {d['name']}" for d in st.session_state.departments
            }
            sel = st.selectbox(
                "Active tool",
                options=list(options.keys()),
                format_func=lambda x: options[x],
                index=list(options.keys()).index(st.session_state.active_dept)
                      if st.session_state.active_dept in options else 0,
                key="paint_select",
            )
            st.session_state.active_dept = sel
            st.caption("Click cells on the grid to paint.")
            if st.button("🗑 Clear entire grid"):
                st.session_state.grid = np.zeros(
                    (st.session_state.grid_rows, st.session_state.grid_cols), dtype=int)
                st.session_state.opt_results = {}
                st.rerun()


# ─────────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────────

tab_grid, tab_matrices, tab_optimize = st.tabs([
    "🗺️  Grid Editor",
    "📋  Flow & Relationship Matrices",
    "⚙️  Optimize",
])


# ═══════════════════════════════════════════════════════════════════
# TAB 1 — Grid Editor
# ═══════════════════════════════════════════════════════════════════

with tab_grid:
    if not st.session_state.departments:
        st.info("👈  Add departments in the sidebar, then paint them on the grid.")
    else:
        grid = st.session_state.grid
        fig = _make_figure(grid, "Click a cell to paint the active department")

        # streamlit-plotly-events for click capture
        try:
            from streamlit_plotly_events import plotly_events
            USE_EVENTS = True
        except ImportError:
            USE_EVENTS = False

        if USE_EVENTS:
            clicked = plotly_events(fig, click_event=True, select_event=False,
                                     override_height=fig.layout.height)
            if clicked:
                pt = clicked[0]
                r, c = int(pt.get("y", -1)), int(pt.get("x", -1))
                if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
                    st.session_state.grid[r, c] = st.session_state.active_dept
                    st.rerun()
        else:
            # Fallback: native on_select (Streamlit ≥ 1.33)
            try:
                event = st.plotly_chart(
                    fig,
                    use_container_width=True,
                    on_select="rerun",
                    selection_mode="points",
                    key="grid_chart",
                )
                if event and event.selection and event.selection.get("points"):
                    for pt in event.selection["points"]:
                        r = int(pt.get("y", -1))
                        c = int(pt.get("x", -1))
                        if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
                            st.session_state.grid[r, c] = st.session_state.active_dept
                    st.rerun()
            except Exception:
                st.plotly_chart(fig, use_container_width=True)
                st.warning(
                    "Install `streamlit-plotly-events` for click painting:\n"
                    "```\npip install streamlit-plotly-events\n```"
                )

        # Coverage summary
        st.divider()
        st.subheader("Coverage Summary")
        cols_per_row = min(len(st.session_state.departments), 5)
        metric_cols = st.columns(cols_per_row)
        for i, d in enumerate(st.session_state.departments):
            painted = int(np.sum(st.session_state.grid == d["id"]))
            with metric_cols[i % cols_per_row]:
                delta = painted - d["size"]
                st.metric(
                    d["name"],
                    f"{painted} cells",
                    f"{delta:+d} vs target",
                    delta_color="off",
                )

        # Legend
        st.divider()
        leg_html = "".join(
            f"<span style='background:{_color(d['id'])};color:white;"
            f"padding:3px 10px;border-radius:4px;margin:3px;display:inline-block;"
            f"font-size:12px'>{d['id']}: {d['name']}</span>"
            for d in st.session_state.departments
        )
        st.markdown(leg_html, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 2 — Flow & Relationship Matrices
# ═══════════════════════════════════════════════════════════════════

with tab_matrices:
    n = len(st.session_state.departments)

    if n == 0:
        st.info("Add departments first.")
    else:
        if st.session_state.flow is None:
            st.session_state.flow = np.zeros((n, n), dtype=float)
            st.session_state.rel  = np.zeros((n, n), dtype=float)

        names = [d["name"] for d in st.session_state.departments]

        st.subheader("Flow Matrix")
        st.caption(
            "Enter flow volumes between departments (e.g. loads/day, "
            "trips/hour). Values are symmetric — fill the upper triangle."
        )
        flow_df = pd.DataFrame(st.session_state.flow, index=names, columns=names)
        edited_flow = st.data_editor(
            flow_df, use_container_width=True, key="flow_editor",
            num_rows="fixed",
        )
        st.session_state.flow = np.array(edited_flow.values, dtype=float)

        st.divider()
        st.subheader("Relationship (Closeness) Matrix")
        st.caption(
            "Closeness ratings: A = 6 (Absolutely necessary), E = 5, "
            "I = 4, O = 3, U = 2, X = 1 (Undesirable). "
            "Enter numeric values or use the scale above."
        )
        rel_df = pd.DataFrame(st.session_state.rel, index=names, columns=names)
        edited_rel = st.data_editor(
            rel_df, use_container_width=True, key="rel_editor",
            num_rows="fixed",
        )
        st.session_state.rel = np.array(edited_rel.values, dtype=float)

        st.divider()
        # Quick scoring of current layout
        if not np.all(st.session_state.grid == 0):
            st.subheader("Current Layout — Quick Scores")
            g  = st.session_state.grid
            fl = st.session_state.flow
            rl = st.session_state.rel
            mc1, mc2 = st.columns(2)
            with mc1:
                fd = score_flow_distance(g, fl, n)
                st.metric("Flow-Distance Cost", f"{fd:.2f}",
                          help="Σ flow×distance; lower = better")
            with mc2:
                adj = score_adjacency(g, rl, n)
                st.metric("Adjacency Score", f"{adj:.2f}",
                          help="Σ rel-weight for touching pairs; higher = better")


# ═══════════════════════════════════════════════════════════════════
# TAB 3 — Optimize
# ═══════════════════════════════════════════════════════════════════

with tab_optimize:
    n = len(st.session_state.departments)

    if n < 2:
        st.info("Add at least 2 departments and paint the grid to run optimization.")
        st.stop()

    if np.all(st.session_state.grid == 0):
        st.warning("Paint departments on the grid before optimizing.")
        st.stop()

    if st.session_state.flow is None:
        st.session_state.flow = np.zeros((n, n), dtype=float)
        st.session_state.rel  = np.zeros((n, n), dtype=float)

    g  = st.session_state.grid
    fl = st.session_state.flow
    rl = st.session_state.rel
    depts = st.session_state.departments
    rows_g = st.session_state.grid_rows
    cols_g = st.session_state.grid_cols

    # ── Algorithm selection ──
    st.subheader("Select Algorithms")
    oc1, oc2, oc3 = st.columns(3)
    with oc1:
        st.markdown("**Improvement heuristics**")
        run_craft = st.checkbox("CRAFT", value=True)
        run_sa    = st.checkbox("Simulated Annealing", value=False)
        run_tabu  = st.checkbox("Tabu Search", value=False)
        run_ga    = st.checkbox("Genetic Algorithm", value=False)
        run_qap   = st.checkbox("QAP", value=False)
    with oc2:
        st.markdown("**Construction heuristics**")
        run_aldep    = st.checkbox("ALDEP", value=False)
        run_corelap  = st.checkbox("CORELAP", value=False)
    with oc3:
        st.markdown("**Scoring / analysis**")
        run_adj    = st.checkbox("Adjacency Score", value=True)
        run_zscore = st.checkbox("Z-Score Analysis", value=False)

    # ── Algorithm parameters ──
    with st.expander("⚙️  Algorithm Parameters"):
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            sa_T0   = st.number_input("SA: Initial Temp", value=1000.0, step=100.0)
            sa_cool = st.number_input("SA: Cooling Rate", value=0.995, step=0.001, format="%.3f")
            sa_iter = st.number_input("SA: Iterations", value=5000, step=500, min_value=100)
        with pc2:
            ga_pop  = st.number_input("GA: Population", value=60, step=10, min_value=10)
            ga_gen  = st.number_input("GA: Generations", value=150, step=10, min_value=10)
            ga_mut  = st.number_input("GA: Mutation Rate", value=0.15, step=0.01,
                                       format="%.2f", min_value=0.01, max_value=1.0)
        with pc3:
            tb_iter = st.number_input("Tabu: Iterations", value=300, step=50, min_value=10)
            tb_ten  = st.number_input("Tabu: Tenure", value=20, step=5, min_value=1)
            zs_n    = st.number_input("Z-Score: # random samples", value=200,
                                       step=50, min_value=50)

    # ── Run ──
    if st.button("▶  Run Selected Algorithms", type="primary", use_container_width=True):
        results: dict = {}
        baseline = score_flow_distance(g, fl, n)

        progress_bar = st.progress(0.0, text="Starting…")
        status_box   = st.empty()

        todo = []
        if run_craft:   todo.append("CRAFT")
        if run_sa:      todo.append("SA")
        if run_tabu:    todo.append("Tabu")
        if run_ga:      todo.append("GA")
        if run_qap:     todo.append("QAP")
        if run_aldep:   todo.append("ALDEP")
        if run_corelap: todo.append("CORELAP")
        if run_adj:     todo.append("Adjacency")
        if run_zscore:  todo.append("ZScore")

        for step, algo in enumerate(todo):
            progress_bar.progress((step) / max(len(todo), 1), text=f"Running {algo}…")
            try:
                if algo == "CRAFT":
                    og, oc = craft_optimize(g, fl, n)
                    results["CRAFT"] = {"grid": og, "cost": oc, "kind": "improvement"}

                elif algo == "SA":
                    og, oc = sa_optimize(g, fl, n, float(sa_T0), float(sa_cool), int(sa_iter))
                    results["SA"] = {"grid": og, "cost": oc, "kind": "improvement"}

                elif algo == "Tabu":
                    og, oc = tabu_optimize(g, fl, n, int(tb_iter), int(tb_ten))
                    results["Tabu"] = {"grid": og, "cost": oc, "kind": "improvement"}

                elif algo == "GA":
                    og, oc = ga_optimize(g, fl, n, int(ga_pop), int(ga_gen), float(ga_mut))
                    results["GA"] = {"grid": og, "cost": oc, "kind": "improvement"}

                elif algo == "QAP":
                    og, oc = qap_optimize(g, fl, n)
                    results["QAP"] = {"grid": og, "cost": oc, "kind": "improvement"}

                elif algo == "ALDEP":
                    og = aldep_construct(rl, n, rows_g, cols_g, depts)
                    oc = score_flow_distance(og, fl, n)
                    results["ALDEP"] = {"grid": og, "cost": oc, "kind": "construction"}

                elif algo == "CORELAP":
                    og = corelap_construct(rl, n, rows_g, cols_g, depts)
                    oc = score_flow_distance(og, fl, n)
                    results["CORELAP"] = {"grid": og, "cost": oc, "kind": "construction"}

                elif algo == "Adjacency":
                    adj  = score_adjacency(g, rl, n)
                    fd   = score_flow_distance(g, fl, n)
                    results["Adjacency"] = {"adj": adj, "flow_cost": fd, "kind": "score"}

                elif algo == "ZScore":
                    z, mean_r, std_r = score_zscore(g, fl, n, int(zs_n))
                    results["ZScore"] = {"z": z, "mean": mean_r, "std": std_r, "kind": "score"}

            except Exception as exc:
                results[algo] = {"kind": "error", "msg": str(exc)}

        progress_bar.progress(1.0, text="Done!")
        status_box.empty()
        st.session_state.opt_results = results

    # ── Display results ──
    if st.session_state.opt_results:
        results  = st.session_state.opt_results
        baseline = score_flow_distance(g, fl, n)

        st.divider()
        st.subheader("Results")

        bmc1, bmc2 = st.columns(2)
        with bmc1:
            st.metric("Current Layout — Flow-Distance Cost", f"{baseline:.2f}")
        with bmc2:
            adj_cur = score_adjacency(g, rl, n)
            st.metric("Current Layout — Adjacency Score", f"{adj_cur:.2f}")

        # Summary table
        rows_data = []
        for name, res in results.items():
            if res["kind"] == "error":
                rows_data.append({"Algorithm": name, "Type": "Error",
                                   "Cost": "—", "Δ vs current": res["msg"],
                                   "Adjacency Score": "—"})
            elif res["kind"] in ("improvement", "construction"):
                pct = (baseline - res["cost"]) / max(abs(baseline), 1e-9) * 100
                adj_r = score_adjacency(res["grid"], rl, n)
                rows_data.append({
                    "Algorithm": name,
                    "Type": res["kind"].title(),
                    "Cost": f"{res['cost']:.2f}",
                    "Δ vs current": f"{pct:+.1f}%",
                    "Adjacency Score": f"{adj_r:.2f}",
                })
            elif res["kind"] == "score":
                if "adj" in res:
                    rows_data.append({
                        "Algorithm": name, "Type": "Scoring",
                        "Cost": f"{res['flow_cost']:.2f}",
                        "Δ vs current": "—",
                        "Adjacency Score": f"{res['adj']:.2f}",
                    })
                elif "z" in res:
                    interp = ("better" if res["z"] < 0 else "worse") + " than average random"
                    rows_data.append({
                        "Algorithm": name, "Type": "Z-Score",
                        "Cost": f"{res['mean']:.2f} ± {res['std']:.2f} (random mean ± σ)",
                        "Δ vs current": f"z = {res['z']:+.3f}  ({interp})",
                        "Adjacency Score": "—",
                    })

        if rows_data:
            st.dataframe(pd.DataFrame(rows_data), use_container_width=True, hide_index=True)

        # Optimised grid panels
        for name, res in results.items():
            if res["kind"] not in ("improvement", "construction"):
                continue
            if res.get("grid") is None:
                continue

            st.divider()
            col_fig, col_btn = st.columns([5, 1])
            with col_fig:
                pct = (baseline - res["cost"]) / max(abs(baseline), 1e-9) * 100
                opt_fig = _make_figure(
                    res["grid"],
                    f"{name}  |  Cost: {res['cost']:.2f}  ({pct:+.1f}% vs current)"
                )
                st.plotly_chart(opt_fig, use_container_width=True,
                                key=f"res_fig_{name}")
            with col_btn:
                st.write("")
                st.write("")
                st.write("")
                if st.button(f"Apply {name}\nlayout →\nGrid Editor",
                             key=f"apply_{name}"):
                    st.session_state.grid = res["grid"].copy()
                    st.session_state.opt_results = {}
                    st.rerun()
