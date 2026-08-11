"""Run the complete synthetic item-analysis demonstration."""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scripts.config import DATA, FIGURES, LABEL, OUTPUTS, SEED, ensure_directories

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "svg.fonttype": "none",
})

DISCLOSURE = "Artificial responses, not real student findings"

def add_figure_heading(fig: plt.Figure, title: str) -> None:
    """Add a consistent, generously spaced publication heading."""
    fig.text(.5, .975, LABEL, ha="center", va="top", fontsize=18,
             fontweight="bold", color="#9b1c31")
    fig.text(.5, .935, title, ha="center", va="top", fontsize=20,
             fontweight="bold", color="#172033")
    fig.text(.5, .895, DISCLOSURE, ha="center", va="top", fontsize=13,
             color="#4b5563")

def load_data() -> pd.DataFrame:
    path = DATA / "synthetic_responses.csv"
    if not path.exists():
        raise FileNotFoundError("Run scripts/generate_synthetic.py first")
    return pd.read_csv(path).set_index("synthetic_student_id")

def descriptives(x: pd.DataFrame) -> pd.DataFrame:
    total_other = x.sum(axis=1).to_numpy()[:, None] - x.to_numpy()
    correlations = [np.corrcoef(x.iloc[:, j], total_other[:, j])[0, 1] for j in range(x.shape[1])]
    return pd.DataFrame({"item": x.columns, "n": x.count(), "proportion_correct": x.mean(),
                         "sd": x.std(ddof=1), "item_rest_correlation": correlations}).reset_index(drop=True)

def rasch_fit(x: pd.DataFrame, iterations: int = 80) -> tuple[pd.DataFrame, np.ndarray]:
    """Demonstration joint maximum-likelihood Rasch fit with finite-score correction."""
    a = x.to_numpy(dtype=float); n, m = a.shape
    row = np.clip(a.sum(1), .5, m-.5); col = np.clip(a.sum(0), .5, n-.5)
    theta = np.log(row / (m-row)); beta = -np.log(col / (n-col))
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-(theta[:, None] - beta[None, :])))
        theta += (a-p).sum(1) / np.maximum((p*(1-p)).sum(1), 1e-8)
        beta -= (a-p).sum(0) / np.maximum((p*(1-p)).sum(0), 1e-8)
        beta -= beta.mean()
        theta = np.clip(theta, -6, 6); beta = np.clip(beta, -6, 6)
    p = 1 / (1 + np.exp(-(theta[:, None] - beta[None, :])))
    residual = a-p; variance = np.maximum(p*(1-p), 1e-8)
    z2 = residual**2 / variance
    outfit = z2.mean(0)
    infit = (residual**2).sum(0) / variance.sum(0)
    table = pd.DataFrame({"item": x.columns, "rasch_difficulty": beta,
                          "rasch_discrimination_fixed": 1.0, "infit_mnsq": infit, "outfit_mnsq": outfit})
    return table, residual

def cluster_residuals(residual: np.ndarray, items: list[str], k: int = 4) -> pd.DataFrame:
    corr = np.nan_to_num(np.corrcoef(residual, rowvar=False), nan=0.0)
    distance = np.clip(1-corr, 0, 2); np.fill_diagonal(distance, 0)
    labels = fcluster(linkage(squareform(distance, checks=False), method="average"), k, criterion="maxclust")
    return pd.DataFrame({"item": items, "residual_cluster": labels})

def parallel_analysis(x: pd.DataFrame, iterations: int = 200) -> tuple[pd.DataFrame, int]:
    """Horn parallel analysis on the phi/Pearson correlation matrix."""
    rng = np.random.default_rng(SEED)
    observed = np.linalg.eigvalsh(np.corrcoef(x, rowvar=False))[::-1]
    random_eigenvalues = np.empty((iterations, x.shape[1]))
    probabilities = x.mean(axis=0).to_numpy()
    for i in range(iterations):
        simulated = rng.binomial(1, probabilities, size=x.shape)
        random_eigenvalues[i] = np.linalg.eigvalsh(np.corrcoef(simulated, rowvar=False))[::-1]
    threshold = np.quantile(random_eigenvalues, .95, axis=0)
    retained = max(1, int(np.sum(observed > threshold)))
    table = pd.DataFrame({"component": np.arange(1, x.shape[1]+1), "observed_eigenvalue": observed,
                          "random_95th_percentile": threshold, "retain": observed > threshold})
    return table, retained

def efa(x: pd.DataFrame, factors: int) -> pd.DataFrame:
    z = StandardScaler().fit_transform(x)
    model = FactorAnalysis(n_components=min(factors, x.shape[1]-1), rotation="varimax", random_state=SEED)
    model.fit(z)
    return pd.DataFrame(model.components_.T, index=x.columns,
                        columns=[f"Factor_{i+1}" for i in range(model.n_components)])

def save_loadings(loadings: pd.DataFrame, stem: str) -> None:
    out = loadings.reset_index(names="item")
    out.insert(0, "label", LABEL)
    out.to_csv(OUTPUTS / f"{stem}_loadings.csv", index=False)
    rows, columns = loadings.shape
    fig_height = max(8, 4.1 + rows * .48)
    fig_width = max(10, 5.5 + columns * 1.3)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), facecolor="white")
    display_loadings = loadings.copy()
    display_loadings.columns = [name.replace("_", " ") for name in loadings.columns]
    sns.heatmap(display_loadings, ax=ax, cmap="vlag", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"fontsize": 11},
                linewidths=1, linecolor="white",
                cbar_kws={"label": "Factor loading", "shrink": .82, "pad": .04})
    ax.set_xlabel("Retained factor", labelpad=14, fontweight="semibold")
    ax.set_ylabel("Synthetic item", labelpad=14, fontweight="semibold")
    ax.tick_params(axis="x", rotation=0, pad=8)
    ax.tick_params(axis="y", rotation=0, pad=8)
    title = "Full synthetic EFA loading heatmap" if stem == "full_efa" else (
        f"Residual cluster {stem.split('_')[1]} EFA loading heatmap")
    add_figure_heading(fig, title)
    fig.subplots_adjust(left=.18, right=.88, bottom=.10, top=.84)
    fig.savefig(FIGURES / f"{stem}_heatmap.svg", format="svg", facecolor="white")
    plt.close(fig)

def strongest(loadings: pd.DataFrame, scope: str) -> pd.DataFrame:
    rows = []
    for factor in loadings.columns:
        for rank, item in enumerate(loadings[factor].abs().nlargest(3).index, 1):
            rows.append({"label": LABEL, "scope": scope, "factor": factor, "rank": rank,
                         "item": item, "loading": loadings.loc[item, factor],
                         "absolute_loading": abs(loadings.loc[item, factor])})
    return pd.DataFrame(rows)

def main() -> None:
    ensure_directories(); x = load_data()
    desc = descriptives(x); desc.insert(0, "label", LABEL); desc.to_csv(OUTPUTS / "item_descriptives.csv", index=False)
    fit, residual = rasch_fit(x); clusters = cluster_residuals(residual, list(x.columns))
    fit = fit.merge(clusters, on="item"); fit.insert(0, "label", LABEL); fit.to_csv(OUTPUTS / "rasch_item_fit.csv", index=False)
    pa, nfactors = parallel_analysis(x); pa.insert(0, "label", LABEL); pa.to_csv(OUTPUTS / "parallel_analysis.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, 8), facecolor="white")
    ax.plot(pa.component, pa.observed_eigenvalue, marker="o", lw=2.5,
            color="#2463a8", label="Observed eigenvalues")
    ax.plot(pa.component, pa.random_95th_percentile, marker="o", lw=2.5,
            linestyle=":", color="#d06b28", label="Random 95th percentile")
    ax.axhline(1, color="#6b7280", lw=1.2, label="Eigenvalue of one")
    ax.set_xticks(pa.component)
    ax.set_xlim(.5, len(pa) + .5)
    ax.set_xlabel("Component", labelpad=12, fontweight="semibold")
    ax.set_ylabel("Eigenvalue", labelpad=12, fontweight="semibold")
    ax.grid(axis="y", color="#d1d5db", linewidth=.8, alpha=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#d1d5db")
    add_figure_heading(fig, "Parallel analysis using phi correlations")
    fig.subplots_adjust(left=.11, right=.96, bottom=.13, top=.84)
    fig.savefig(FIGURES / "parallel_analysis.svg", format="svg", facecolor="white")
    plt.close(fig)
    full = efa(x, nfactors); save_loadings(full, "full_efa")
    strongest_frames = [strongest(full, "full_dataset")]
    for cluster, group in clusters.groupby("residual_cluster"):
        items = group.item.tolist()
        if len(items) < 3:
            warnings.warn(f"Cluster {cluster} has fewer than three items; EFA skipped")
            continue
        cluster_pa, cluster_n = parallel_analysis(x[items], iterations=100)
        cluster_loadings = efa(x[items], min(cluster_n, max(1, len(items)//3)))
        save_loadings(cluster_loadings, f"cluster_{cluster}_efa")
        strongest_frames.append(strongest(cluster_loadings, f"residual_cluster_{cluster}"))
    pd.concat(strongest_frames, ignore_index=True).to_csv(OUTPUTS / "strongest_loadings.csv", index=False)
    discrimination = desc[["label", "item", "item_rest_correlation"]].merge(
        fit[["item", "rasch_discrimination_fixed"]], on="item")
    discrimination["interpretation"] = "Item-rest correlation is a descriptive proxy; Rasch slope is fixed at 1; EFA loadings are not IRT discrimination."
    discrimination.to_csv(OUTPUTS / "item_discrimination_summary.csv", index=False)
    summary = {"label": LABEL, "seed": SEED, "students": len(x), "items": x.shape[1],
               "parallel_analysis_retained_factors": nfactors,
               "warning": "Demonstration values are not real-study findings."}
    (OUTPUTS / "run_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
