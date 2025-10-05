
import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt   
from sklearn.preprocessing import StandardScaler
from sklearn_extra.cluster import KMedoids
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist       # For nearest point lookup
import numpy as np
import pandas as pd
from typing import List, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from typing import List, Tuple

from collections import OrderedDict, Counter
from sklearn_extra.cluster import KMedoids
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler 
from sklearn.cluster import DBSCAN

def convex3d_advantage_scores(
    df: pd.DataFrame,
    cost_col: str = "cost_param",
    delay_col: str = "delay_param",
    perf_col: str = "perf_score",
    ) -> pd.DataFrame:
    """
    Real 3-D convex hull advantage:
    cost ↓, delay ↓, perf ↑   (perf takes negative sign in LP → min)
    """
    C  = df[cost_col].values.astype(float)
    D  = df[delay_col].values.astype(float)
    P  = df[perf_col].values.astype(float)

    n  = len(df)
    adv = np.zeros(n)

    for i in range(n):
        mask = np.arange(n) != i
        c_rest, d_rest, p_rest = C[mask], D[mask], P[mask]

        m = len(c_rest)
        # LP variables λ_k (k=0..m-1)
        c_vec = np.zeros(m)                      # objective: minimize 0   (we only care about constraint opt)
        A_ub  = np.vstack([c_rest, d_rest])      # cost/delay constraints
        b_ub  = np.array([C[i], D[i]])
        A_eq  = np.ones((1, m))                  # Σ λ_k = 1
        b_eq  = np.array([1.0])
        bounds = [(0, None)] * m

        # objective: minimize Σ λ_k * (-p_k) == maximize perf
        res = linprog(-p_rest, A_ub, b_ub, A_eq, b_eq, bounds, method="highs")
        if res.status != 0:
            baseline_perf = 0.0   # fallback; shouldn't happen
        else:
            baseline_perf = -res.fun   # flip sign back to perf

        adv[i] = P[i] - baseline_perf#max(0.0, P[i] - baseline_perf)

    df_out = df.copy()
    df_out["adv_score"] = adv
    df_out["Model(T)"]  = df_out["pair"].apply(lambda p: f"{p[0]}{'-T' if p[1] else ''}")

    result = (
        df_out[["Model(T)", "adv_score", cost_col, delay_col, perf_col]]
        .sort_values("adv_score", ascending=False)
        .reset_index(drop=True)
    )

    print("\n=== 3-D Convex-Hull Advantage Scores ===")
    print(result.to_string(index=False, formatters={
        cost_col:  "{:7.2f}".format,
        delay_col: "{:7.2f}".format,
        perf_col:  "{:7.3f}".format,
        "adv_score": "{:7.4f}".format,
    }))
    print("========================================\n")
    return result



# ---------------- NEW · Print scaled cost / delay / perf -------------- #
def _show_scaled_metrics(df: pd.DataFrame, feats: np.ndarray,
                         w_cost: float, w_delay: float):
    """Print weighted cost, delay and perf_score for each model."""
    scaled_cost   = feats[:, 0] * w_cost
    scaled_delay  = feats[:, 1] * w_delay

    print("\n=== Scaled Cost / Delay / PerfScore ===")
    print(f"{'Model(T)':<28} {'Cost':>8} {'Delay':>8} {'Perf':>8}")
    print("-"*56)
    for i, (model, thinking) in enumerate(df["pair"]):
        tag   = f"{model}{'-T' if thinking else ''}"
        cost  = scaled_cost[i]
        delay = scaled_delay[i]
        perf  = df.iloc[i]["perf_score"]
        print(f"{tag:<28} {cost:>8.4f} {delay:>8.4f} {perf:>8.3f}")
    print("===========================================================\n")
# --------------------------------------------------------------------- #

def _plot_feats(df: pd.DataFrame, feats: np.ndarray, w_cost: float, w_delay: float):
    """
    Scatter plot: x = standardized cost×w_cost, y = standardized delay×w_delay.
    Each point is labeled with model name; thinking models have "-T" suffix.
    """
    plt.figure(figsize=(7, 6))
    plt.scatter(feats[:, 0], feats[:, 1], s=70, color="steelblue", alpha=0.8)

    for (x, y), (model, is_think) in zip(feats, df["pair"]):
        label = f"{model}{'-T' if is_think else ''}"
        plt.text(x, y, label, fontsize=8, ha="right", va="bottom")

    plt.xlabel(f"Std-Cost  (×{w_cost})")
    plt.ylabel(f"Std-Delay (×{w_delay})")
    plt.title("LLMs in weighted (cost, delay) space")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()
    plt.savefig('1.png')

def get_tasks(use_local_info=False):
    # Basic task mapping
    metrics_map = {
        "AgentCoding": [
            "AgentCoding_BFCL v3",
            "AgentCoding_LiveCodeBench v5",
            "AgentCoding_CodeForces"
        ],
        "MathTextReasoning": [
            "MathTextReasoning_MATH-500",
            "MathTextReasoning_AIME24",
            "MathTextReasoning_AIME25",
            "MathTextReasoning_ZebraLogic",
            "MathTextReasoning_AutoLogi"
        ],
        "GeneralTasks": [
            "GeneralTasks_MMLU-Redux",
            "GeneralTasks_GPQA-Diamond",
            "GeneralTasks_C-Eval",
            "GeneralTasks_LiveBench"
        ],
    }

    # If local info is needed, dynamically add extra tasks
    # if use_local_info:
    #     metrics_map["AgentCoding"].append("AgentCoding_Local_test")

    return metrics_map

def select_pareto_models(llm_info: list[dict], task_type: str = "AgentCoding", use_local_info=False) -> list[tuple[str, bool]]:
    """
    Returns (model, enable_thinking) list, sorted by cost_param ascending, missing values filled with "worst".
    """
    df = pd.json_normalize(llm_info, sep="_")

    # Task corresponding performance columns
    metrics_map=get_tasks(use_local_info)
        
    if task_type not in metrics_map:
        raise ValueError(f"task_type must be one of {list(metrics_map.keys())}")

    perf_cols = metrics_map[task_type]
    cost_cols = ["cost_param", "delay_param"]

    # Missing value replacement: performance→worst, cost→worst
    for col in perf_cols:
        worst_perf = df[col].min(skipna=True) - 1
        df[col] = df[col].fillna(worst_perf)

    for col in cost_cols:
        worst_cost = df[col].max(skipna=True) + 1
        df[col] = df[col].fillna(worst_cost)

    # Dominance determination
    def dominates(a, b):
        better_or_equal_all = True
        strictly_better = False

        # Performance (max)
        for col in perf_cols:
            if a[col] < b[col]:
                better_or_equal_all = False
                break
            if a[col] > b[col]:
                strictly_better = True

        if not better_or_equal_all:
            return False

        # Cost/delay (min)
        for col in cost_cols:
            if a[col] > b[col]:
                return False
            if a[col] < b[col]:
                strictly_better = True

        return strictly_better

    # Pareto filtering
    keep = [True] * len(df)
    for i, a in df.iterrows():
        if not keep[i]:
            continue
        for j, b in df.iterrows():
            if i == j or not keep[j]:
                continue
            if dominates(b, a):
                keep[i] = False
                break

    pareto_df = df[keep].sort_values("cost_param")

    # Output (model, enable_thinking)
    return list(zip(pareto_df["model"], pareto_df["enable_thinking"]))




# ------------------------- Utility Functions ------------------------- #
def _compute_perf_score(df: pd.DataFrame,
                        task_cols: list[str],
                        weights: list[float] | None ) -> pd.Series:
    # 0-1 normalization
    s = (df[task_cols] - 0) / \
        (df[task_cols].max() - 0)
    print('weight',weights)

    if weights is None or len(weights) != len(task_cols):
        weights = [1 / len(task_cols)] * len(task_cols)
    w = np.asarray(weights) / sum(weights)

    return (s * w).sum(axis=1)          # ∈ [0,1]



def _trim_overfull_pools(
    pools_tmp: dict[int, list[tuple[str, bool]]],
    ordered_cids: list[int],
    centers: np.ndarray,
    vec_lookup: dict[tuple[str, bool], np.ndarray],
    pool_size: int,) -> dict[int, list[tuple[str, bool]]]:
    """
    Trim pools so each pool_len <= pool_size.
    Strategy: traverse pools by cost ascending (ordered_cids):
        1. Count frequency of all elements.
        2. If pool len>pool_size:
             a) Build list [(pair, dist_to_center)].
             b) First remove elements with max distance to center from "cross-pool duplicates" (freq[p]>1) until not exceeded or no duplicates.
             c) If still over quota, remove elements with max distance to center from remaining members until pool_size.
           Update freq.
    Returns trimmed pools_tmp (original cid keys unchanged).
    """
    # Global frequency
    freq = Counter()
    for lst in pools_tmp.values():
        freq.update(lst)

    new_pools_tmp = {}
    for cid in ordered_cids:  # Cost from low to high; low cost prioritized
        lst = pools_tmp[cid]
        if not lst:
            new_pools_tmp[cid] = []
            continue

        # Calculate distance to center
        center_vec = centers[cid]
        dist_list = [(p, float(np.linalg.norm(vec_lookup[p] - center_vec))) for p in lst]

        keep = list(lst)  # Initially keep all
        if len(keep) > pool_size:
            drop_n = len(keep) - pool_size

            # First remove duplicates (freq>1) with max distance
            dup_candidates = [(p, d) for p, d in dist_list if freq[p] > 1]
            dup_candidates.sort(key=lambda x: x[1], reverse=True)
            for p, _d in dup_candidates:
                if drop_n == 0:
                    break
                if p in keep:
                    keep.remove(p)
                    freq[p] -= 1
                    drop_n -= 1

            # Still over quota -> remove remaining with max distance
            if drop_n > 0:
                # Rebuild dist_list for remaining
                dist_remaining = [(p, float(np.linalg.norm(vec_lookup[p] - center_vec)))
                                  for p in keep]
                dist_remaining.sort(key=lambda x: x[1], reverse=True)
                for p, _d in dist_remaining:
                    if drop_n == 0:
                        break
                    keep.remove(p)
                    freq[p] -= 1
                    drop_n -= 1

        new_pools_tmp[cid] = keep

    return new_pools_tmp


def build_llm_pools(
    pt_models: list[tuple[str, bool]],
    llm_info: list[dict],
    task_type: str = "AgentCoding",
    perf_weights: list[float] | None = (1, 1, 1, 3),
    n_pools: int = 4,
    pool_size: int = 3,
    use_local_info: bool = False,
    cluster_method: str = "kmedoids",   # "kmedoids" or "kmeans"
    w_cost: float = 1.0,
    w_delay: float = 1,
    w_perf: float = 0.2,
    fill_pools: bool = True,
    trim_overfull: bool = True,) -> OrderedDict[int, list[tuple[str, bool]]]:
    """
    Returns OrderedDict{pool_id: [(model, enable_thinking), …]}

    Feature space (3D):
        [ log(cost_param)*w_cost , log(delay_param)*w_delay , z(perf_score)*w_perf ]
    - cost/delay take log scaling
    - perf_score no log, z-score then weighted
    - cluster_method optional "kmedoids" / "kmeans"
    - Pools renumbered 0..k-1 by medoid original cost ascending
    - When pool elements insufficient, fill with global LLM closest to pool center
    - If trim_overfull=True: when pool over quota, prioritize removing duplicate elements (remove from more expensive pools; furthest from center first)
    - Final pool sorting by perf_score low→high
    """
    # if task_type=="MathTextReasoning":
    #     w_cost=0.2

    # Filter Pareto models
    df = pd.json_normalize(llm_info, sep="_")
    df["pair"] = list(zip(df["model"], df["enable_thinking"]))
    df = df[df["pair"].isin(pt_models)].copy()
    if df.empty:
        return OrderedDict()
    df.reset_index(drop=True, inplace=True)  # Ensure row numbers align with array indices

    # Calculate perf_score
    metrics_map = get_tasks(use_local_info)
    task_cols = metrics_map[task_type]
    for col in task_cols:
        df[col].fillna(df[col].min(skipna=True) - 1, inplace=True)
    df["perf_score"] = _compute_perf_score(df, task_cols, perf_weights)

    # Construct clustering features (log-cost, log-delay, perf_z)
    eps = 1e-12
    cost  = df["cost_param"].astype(float).to_numpy()
    delay = df["delay_param"].astype(float).to_numpy()

    cost_log  = np.log(np.clip(cost,  eps, None)) * w_cost
    delay_log = np.log(np.clip(delay, eps, None)) * w_delay

    perf      = df["perf_score"].to_numpy()
    perf_std  = perf.std(ddof=0) or 1.0
    perf_z    = ((perf - perf.mean()) / perf_std) * w_perf

    X = np.column_stack([cost_log, delay_log, perf_z])

    # Clustering
    k = min(n_pools, len(df))
    if cluster_method.lower() == "kmeans":
        clust = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init="auto",
            random_state=42,
        ).fit(X)
        labels = clust.labels_
        centers = clust.cluster_centers_
        dist_mat = cdist(X, centers)
        nearest_idx = dist_mat.argmin(axis=0)  # Nearest sample to each center → medoid representative
        medoid_row = {cid: int(idx) for cid, idx in enumerate(nearest_idx)}
    else:  # Default K-Medoids
        clust = KMedoids(
            n_clusters=k,
            metric="euclidean",
            init="k-medoids++",
            random_state=42,
        ).fit(X)
        labels = clust.labels_
        medoid_indices = clust.medoid_indices_
        medoid_row = {cid: int(idx) for cid, idx in enumerate(medoid_indices)}
        centers = X[medoid_indices]  # medoids
        dist_mat = cdist(X, centers)

    df["cluster_raw"] = labels  # Save original labels (for debugging)

    # Medoid cost (original cost), determines pool ordering
    medoid_cost = {cid: cost[medoid_row[cid]] for cid in range(k)}
    ordered_cids = sorted(medoid_cost, key=medoid_cost.get)  # Sort by cost ascending

    # Initial pools (by original cluster_raw)
    pools_tmp: dict[int, list[tuple[str, bool]]] = {}
    for cid in range(k):
        members = df[df["cluster_raw"] == cid].copy()
        # Initial list: cluster perf_score high→low (keep strong first, can remove weak later)
        members.sort_values("perf_score", ascending=False, inplace=True)
        pools_tmp[cid] = members["pair"].tolist()

    # Fill insufficient pool_size
    vec_lookup = {p: X[i] for i, p in enumerate(df["pair"])}
    if fill_pools:
        
        for cid in range(k):
            cur = pools_tmp[cid]
            if len(cur) >= pool_size:
                continue
            med_vec = centers[cid]
            # Global remaining (not in current pool)
            remaining = [p for p in df["pair"] if p not in cur]
            remaining.sort(key=lambda p: np.linalg.norm(vec_lookup[p] - med_vec))
            need = pool_size - len(cur)
            cur.extend(remaining[:need])
            pools_tmp[cid] = cur

    # Trim overfull and deduplicate (optional)
    if trim_overfull:
        pools_tmp = _trim_overfull_pools(
            pools_tmp=pools_tmp,
            ordered_cids=ordered_cids,   # Cost ascending; prioritize earlier pools
            centers=centers,
            vec_lookup=vec_lookup,
            pool_size=pool_size,
        )

    # New pool_id mapping (0..k-1 by cost ascending)
    old2new = {old: new for new, old in enumerate(ordered_cids)}
    df["cluster"] = df["cluster_raw"].map(old2new)  # Initial mapping

    # After mapping, update cluster by actual trimmed pools_tmp (first occurrence takes precedence)
    if trim_overfull:
        pair2cluster = {}
        for old_cid in ordered_cids:
            new_cid = old2new[old_cid]
            for p in pools_tmp.get(old_cid, []):
                # If duplicate, keep earliest (low cost pool) assignment
                if p not in pair2cluster:
                    pair2cluster[p] = new_cid
        # Write back
        df["cluster"] = df["pair"].map(pair2cluster).fillna(df["cluster"]).astype(int)

    # Pool perf_score low→high; rebuild OrderedDict by new id
    perf_dict = df.set_index("pair")["perf_score"].to_dict()
    pools = OrderedDict()
    for old_cid in ordered_cids:  # Traverse by cost ascending
        new_cid = old2new[old_cid]
        lst = pools_tmp.get(old_cid, [])
        lst_sorted = sorted(lst, key=lambda p: perf_dict[p])  # low→high
        pools[new_cid] = lst_sorted

    # Post-processing
    if "post_process_pools" in globals():
        pools = post_process_pools(pools, df)

    # Debug printing
    print("\n=== LLM Pools (cluster_method=%s, trim_overfull=%s) ==="
          % (cluster_method, trim_overfull))
    for new_cid, lst in pools.items():
        mc = np.mean([df.loc[df["pair"] == p, "cost_param"].iloc[0] for p in lst])
        print(f"POOL {new_cid} (avg_cost={mc:.6f}): {lst}")
    print("========================================\n")

    return pools
        

def post_process_pools(
    llm_pools: dict[int, list[tuple[str, bool]]],
    llm_df   : pd.DataFrame
    ) -> OrderedDict[int, list[tuple[str, bool]]]:
    """
    (1) Each pool internally sorted by perf_score from low to high
    (2) All pools sorted by average cost_param from low to high

    Returns OrderedDict, key order is cost from low→high.
    """
    if not llm_pools:
        return OrderedDict()

    # Convert DF to fast lookup dict
    perf_dict  = llm_df.set_index("pair")["perf_score"].to_dict()
    cost_dict  = llm_df.set_index("pair")["cost_param"].to_dict()

    # Handle pool internal sorting
    pools_sorted_inner = {}
    for pid, members in llm_pools.items():
        pools_sorted_inner[pid] = sorted(
            members,
            key=lambda p: perf_dict.get(p, float("inf"))   # Not found treated as +∞
        )

    # Calculate pool average cost and sort
    pool_cost = {
        pid: sum(cost_dict.get(p, 0.0) for p in members) / len(members)
        for pid, members in pools_sorted_inner.items()
    }

    ordered = OrderedDict(
        sorted(
            pools_sorted_inner.items(),
            key=lambda item: pool_cost[item[0]]   # 按平均 cost 升序
        )
    )
    return ordered
