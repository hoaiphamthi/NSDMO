import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import time
from collections import defaultdict
from Algorithm import SDMO, BBDMO, NSDMO1, NSDMO2, NSDMO3, NSDMO4, computePoints


# ============================================================
# SYNTHETIC DATA GENERATION: "maf_polygenic"
# ------------------------------------------------------------
#   Genotypes simulated from MAF, VanRaden standardization:
#     VanRaden P.M. (2008), J. Dairy Sci. 91(11):4414-4423,
#     doi:10.3168/jds.2007-0980
#   Polygenic phenotype controlled by heritability h^2:
#     de los Campos G. et al. (2013), Genetics 193(2):327-345,
#     doi:10.1534/genetics.112.143313
# ============================================================

# Scaling policy per mode (X is already VanRaden-standardized)
SCALING_POLICY = {
    "maf_polygenic": dict(scale_X=False, scale_y=False),
}


def generate_maf_polygenic(n_samples, n_features, maf_range=(0.05, 0.5),
                            heritability=0.5, n_qtl=None, rng=None):
    """
    Genotype/phenotype simulation for genomic prediction:
      1) Genotypes {0,1,2} ~ Binomial(2, MAF_j), MAF_j ~ Uniform(maf_range).
      2) VanRaden (2008) standardization:
             Z_ij = (X_ij - 2*p_j) / sqrt(2*p_j*(1-p_j))
         (no further StandardScaler needed).
      3) Polygenic phenotype with h^2-calibrated noise (de los Campos et al. 2013):
             g = Z @ beta,  Var(noise) = Var(g) * (1-h^2)/h^2

    n_qtl: number of non-zero marker effects (None = all markers, polygenic/Ridge).
    """
    rng = rng or np.random.default_rng()
    maf = rng.uniform(maf_range[0], maf_range[1], size=n_features)

    # Genotypes {0,1,2} as sum of two Bernoulli draws
    allele1 = rng.random((n_samples, n_features)) < maf
    allele2 = rng.random((n_samples, n_features)) < maf
    X_raw = allele1.astype(float) + allele2.astype(float)

    p_hat = np.mean(X_raw, axis=0) / 2.0
    denom = np.sqrt(2 * p_hat * (1 - p_hat))
    denom[denom == 0] = 1.0
    Z = (X_raw - 2 * p_hat) / denom  # VanRaden (2008) standardization

    if n_qtl is None or n_qtl >= n_features:
        beta = rng.standard_normal(n_features) / np.sqrt(n_features)  # polygenic/Ridge assumption
    else:
        beta = np.zeros(n_features)
        idx = rng.choice(n_features, size=n_qtl, replace=False)
        beta[idx] = rng.standard_normal(n_qtl) / np.sqrt(n_qtl)

    g = Z @ beta
    var_g = np.var(g)
    var_e = var_g * (1.0 - heritability) / heritability if heritability > 0 else 0.0
    noise = rng.standard_normal(n_samples) * np.sqrt(max(var_e, 1e-12))
    y = g + noise

    return Z, y, beta


# ============================================================
# Random data: N rows, p = k * N features
# ============================================================
def real_data(N, k, seed=42, mode="maf_polygenic",
              heritability=0.5, n_qtl=None, maf_range=(0.05, 0.5)):
    """
    Generate synthetic data with N samples and p = k*N features (maf_polygenic).

    Parameters:
        heritability : target h^2 (0-1)
        n_qtl        : number of non-zero marker effects (None = all)
        maf_range    : sampling range for minor allele frequency

    Returns: X (intercept column at index 0), y, y_mean, N_out, p_out, dataset_name
    """
    p = k * N
    rng = np.random.default_rng(seed)

    if mode == "maf_polygenic":
        X_data, y, _ = generate_maf_polygenic(
            N, p, maf_range=maf_range, heritability=heritability, n_qtl=n_qtl, rng=rng
        )
    else:
        raise ValueError(
            f"Invalid mode='{mode}'. Choose one of: "
            f"{list(SCALING_POLICY.keys())}"
        )

    N_out, p_out = X_data.shape
    X = np.ones((N_out, p_out + 1))
    X[:, 1:] = X_data
    y_mean = np.mean(y)
    dataset_name = f"synthetic_{mode}_N{N}_k{k}_p{p}"

    return X, y, y_mean, N_out, p_out, dataset_name


# Compute objective function P1
def P1(beta, X_train_run, y_train):
    N = X_train_run.shape[0]
    y_pred = X_train_run @ beta
    f1 = np.sum((y_train - y_pred) ** 2) / (2 * N)
    f2 = np.sum(beta ** 2)
    return np.array([f1, f2])


# Compute gradient of P1
def P1_gradient(beta, X_train_run, y_train):
    N = X_train_run.shape[0]
    y_pred = X_train_run @ beta
    grad_f1 = (-1 / N) * X_train_run.T @ (y_train - y_pred)
    grad_f2 = 2 * beta
    return np.array([grad_f1, grad_f2])


# ====================== OUTCOME SPACE PLOT ======================
def _plot_outcome_and_connection(dataset_name, methods, f_opts, x_opts,
                                  results, x_samples, X_train_run, y_train):
    tag = "_".join(dataset_name.split("_")[-3:])  # "N{N}_k{k}_p{p}"

    # ---- Outcome space ----
    fig, axes = plt.subplots(1, len(methods), figsize=(20, 6))
    fig.suptitle(f"Outcome Space for {tag}", fontsize=16, color='red')
    for i, method in enumerate(methods):
        f_values = np.array(f_opts[method])
        F_Pareto = np.array(results[method]["F_nondominated"])
        nonPareto_points = np.array([not any(np.all(f == nd) for nd in F_Pareto) for f in f_values])
        F_nonPareto = f_values[nonPareto_points]
        n_fp = len(F_Pareto)
        n_fnp = len(F_nonPareto)
        h1 = plt.Line2D([0], [0], marker='*', color='r', linestyle='None', markersize=6)
        h2 = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='b', markeredgecolor='b', markersize=6, alpha=0.5)
        ax = axes[i] if len(methods) > 1 else axes
        ax.scatter(F_nonPareto[:, 0], F_nonPareto[:, 1], facecolors='b', edgecolors='b', s=60, alpha=0.5)
        ax.scatter(F_Pareto[:, 0], F_Pareto[:, 1], color='r', marker='*', s=60)
        ax.set_xlabel("$f_1$", fontsize=12)
        ax.set_ylabel("$f_2$", fontsize=12)
        ax.set_title(method, fontsize=12)
        ax.legend([h1, h2], [f"Pareto ({n_fp})", f"Non-Pareto ({n_fnp})"], loc='best', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.7)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    pdf_filename = f"{dataset_name}.pdf"
    fig.savefig(pdf_filename, bbox_inches='tight', pad_inches=0.3, dpi=300)
    print(f"Plot saved to {pdf_filename}")
    plt.close(fig)


# ============================================================
# Run optimization for one dataset (N, k)
# ============================================================
def run_problem(nmax=200, N=50, k=100, methods=None, computePoints=None,
                 mode="maf_polygenic", mode_kwargs=None,
                 scale_X=None, scale_y=None):
    """
    mode / mode_kwargs: see real_data().
    scale_X / scale_y : None = follow SCALING_POLICY[mode]; True/False to override.
    """
    mode_kwargs = mode_kwargs or {}
    policy = SCALING_POLICY.get(mode, dict(scale_X=True, scale_y=True))
    do_scale_X = policy["scale_X"] if scale_X is None else scale_X
    do_scale_y = policy["scale_y"] if scale_y is None else scale_y

    X, y, _, N_out, p, dataset_name = real_data(N, k, mode=mode, **mode_kwargs)

    X_data = StandardScaler().fit_transform(X[:, 1:]) if do_scale_X else X[:, 1:]
    y = StandardScaler().fit_transform(y.reshape(-1, 1)).ravel() if do_scale_y else y

    X_train, X_test, y_train, y_test = train_test_split(X_data, y, test_size=0.2, random_state=42)
    print(f"\nDataset: {dataset_name}, N: {N_out}, p: {p}")

    X_train_run = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
    if not methods:
        methods = {"SDMO": SDMO, "BBDMO": BBDMO, "NSDMO1": NSDMO1, "NSDMO2": NSDMO2, "NSDMO3": NSDMO3, "NSDMO4": NSDMO4}
    m, n, x_min, x_max = 2, p + 1, 0, 1

    x_opts = {method: np.zeros((nmax, n)) for method in methods}
    f_opts = {method: np.zeros((nmax, m)) for method in methods}
    times = {name: np.zeros(nmax) for name in methods}
    iters = {name: np.zeros(nmax) for name in methods}
    stepsizes = {name: np.zeros(nmax) for name in methods}

    np.random.seed(0)
    x_samples = np.random.uniform(x_min, x_max, size=(nmax, n))

    for method_name, method_func in methods.items():
        print(f"Running {method_name}")
        for i, x_0 in enumerate(x_samples):
            start_time = time.time()
            x_opt, iter_count, stepsize = method_func(
                lambda x: P1(x, X_train_run, y_train),
                m,
                lambda x: P1_gradient(x, X_train_run, y_train),
                x_0
            )
            times[method_name][i] = (time.time() - start_time) * 1000
            x_opts[method_name][i] = x_opt
            iters[method_name][i] = iter_count
            stepsizes[method_name][i] = stepsize
            f_opts[method_name][i] = P1(x_opt, X_train_run, y_train).squeeze()

    metrics, results = computePoints.compute_metrics(f_opts, x_opts, methods)

    _plot_outcome_and_connection(dataset_name, methods, f_opts, x_opts,
                                  results, x_samples, X_train_run, y_train)

    for method in methods:
        metrics[method]["CPU Time"] = np.nanmean(times[method])
        metrics[method]["Iter"] = np.nanmean(iters[method])
        metrics[method]["CPU Time/Iter"] = np.nanmean(times[method]) / np.nanmean(iters[method]) if np.nanmean(iters[method]) > 0 else float("inf")
        metrics[method]["Stepsize"] = np.nanmean(stepsizes[method])
        metrics[method]["Nondominated points"] = metrics[method]["N"]

    table = [[
        m,
        round(metrics[m]["CPU Time"], 8),
        round(metrics[m]["Iter"], 8),
        round(metrics[m]["CPU Time/Iter"], 8),
        round(metrics[m]["Stepsize"], 8),
        metrics[m]["Nondominated points"],
        round(metrics[m]["Purity"], 8),
        round(metrics[m]["Hypervolume"], 8),
        round(metrics[m]["IGD"], 8)
    ] for m in methods]

    headers = ["Method", "CPU Time", "Iter", "CPU Time/Iter", "Stepsize", "Nondominated points", "Purity", "Hypervolume", "IGD+"]
    print(f"\nResults for dataset: {dataset_name}")
    print(tabulate(table, headers=headers, tablefmt="grid"))

    columns = ["Method", "CPU Time", "Iter", "CPU Time/Iter", "Stepsize", "Nondominated points", "Purity", "Hypervolume", "IGD+"]
    df = pd.DataFrame(table, columns=columns)
    df["Dataset"] = dataset_name
    df["Mode"] = mode
    df["N"] = N_out
    df["k"] = k
    df["p"] = p

    return df


# Plot performance profile for a given metric
def performance_profiles_plot(results, methods, metric_name, tau_max_main=300, zoom_xlim=None, num_points=100, save_png=True):
    problems = list(results.keys())
    invert_metrics = {"Purity metric", "Hypervolume", "the number of obtained nondominated points", "the average stepsize"}

    r = defaultdict(list)
    for problem in problems:
        values = results[problem]
        all_vals = [values[m][metric_name] for m in methods if metric_name in values[m]]

        if metric_name in invert_metrics:
            best_val = max(all_vals)
        else:
            best_val = min(v for v in all_vals if v > 0) if any(v > 0 for v in all_vals) else float("inf")

        for method in methods:
            val = values[method][metric_name]
            if metric_name in invert_metrics:
                ratio = best_val / val if val > 0 else float("inf")
            else:
                ratio = val / best_val if best_val > 0 else float("inf")
            r[method].append(ratio)

    tau_values_main = np.logspace(0, np.log10(tau_max_main), num_points)
    perf_main, rho_at_1 = {}, {}
    for method in methods:
        rp = np.array(r[method])
        perf_main[method] = [np.mean(rp <= tau) for tau in tau_values_main]
        rho_at_1[method] = np.mean(rp <= 1)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)

    other_colors = ["black", "blue", "green", "purple"]
    markers = ["*", "o", "s", "D", "^", "v"]
    marker_size = 100
    mark_spacing = 20

    for i, method in enumerate(methods):
        if method == "NSDMO1":
            color, linestyle = "red", "-"
        elif method == "BBDMO":
            color, linestyle = "gold", "-"
        else:
            idx = [m for m in methods if m not in ["NSDMO1", "BBDMO"]].index(method)
            color, linestyle = other_colors[idx], "--"

        marker = markers[i % len(markers)]
        start_idx = i * (len(tau_values_main) // len(methods))

        ax.plot(
            tau_values_main, perf_main[method],
            label=method, color=color, linestyle=linestyle, linewidth=2.8,
            marker=marker, markersize=6, markevery=(start_idx, mark_spacing), zorder=1
        )

        ax.scatter(
            [1], [rho_at_1[method]],
            facecolor="none", edgecolor=color,
            marker=marker, s=marker_size, linewidth=1.5,
            zorder=7, clip_on=False
        )

    ax.set_xscale("log")
    ax.set_xlim(1, tau_max_main)
    ax.set_ylim(0, 1.01)
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel(r'$\tau$', fontsize=12)
    ax.set_ylabel(r'$\rho_a(\tau)$', fontsize=12)
    ax.set_title(f'Performance profiles for {metric_name} - Set 3', fontsize=11)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5) if ax.get_xlim()[1] < 10 else LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}" if x < 10 or ax.get_xlim()[1] < 10 or not np.isclose(x, 10**round(np.log10(x))) else rf'$10^{{{int(np.log10(x))}}}$'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)
    if metric_name.lower() == "the average of stepsize":
        ax.legend(fontsize=10, loc='upper right', bbox_to_anchor=(1, 0.85))
    else:
        ax.legend(fontsize=10, loc='lower right', bbox_to_anchor=(1, 0))

    if save_png:
        safe_metric_name = metric_name.replace("/", "_")
        plt.savefig(f"PerformanceProfiles_{safe_metric_name}_set3.png", dpi=300, bbox_inches="tight")

    plt.show()


# ============================================================
# Main: run full N x k grid, save results, plot performance profiles
# ============================================================
def run_all_data(nmax, N_list=(20, 50, 100, 150), k_list=(100, 150, 200),
                  mode="maf_polygenic", mode_kwargs=None,
                  output_file="Results_synthetic_genomic.xlsx"):
    """
    mode: "maf_polygenic"
    mode_kwargs: extra arguments for real_data(), e.g. {"heritability": 0.5, "n_qtl": 200}
    """
    mode_kwargs = mode_kwargs or {}
    methods = {"SDMO": SDMO, "BBDMO": BBDMO, "NSDMO1": NSDMO1, "NSDMO2": NSDMO2, "NSDMO3": NSDMO3, "NSDMO4": NSDMO4}
    all_dfs = []

    print("\n======================= START =======================")

    for N in N_list:
        for k in k_list:
            p = k * N
            print(f"\n=== Processing synthetic dataset N={N}, k={k}, p={p} ===")
            df = run_problem(
                nmax=nmax,
                N=N,
                k=k,
                methods=methods,
                computePoints=computePoints,
                mode=mode,
                mode_kwargs=mode_kwargs,
            )
            all_dfs.append(df)

            # Save partial results after each dataset (crash safety)
            partial_df = pd.concat(all_dfs, ignore_index=True)
            partial_df.to_excel(output_file, index=False)

    print("\n======================= DONE =======================")

    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_excel(output_file, index=False)
    print(f"All results saved to {output_file}")

    metrics_all = defaultdict(dict)

    for (problem, group) in final_df.groupby("Dataset"):
        for _, row in group.iterrows():
            method = row["Method"]
            original_metrics = {
                "Purity metric": row["Purity"],
                "Hypervolume": row["Hypervolume"],
                "the number of obtained nondominated points": row["Nondominated points"],
                "the average CPU time": row["CPU Time"],
                "av number of iters": row["Iter"],
                "av time for each iter": row["CPU Time/Iter"],
                "IGD+": row["IGD+"],
                "the average stepsize": row["Stepsize"]
            }

            metrics_all[problem][method] = original_metrics

    metric_configs = {
        "Purity metric": {"tau_max": 7},
        "Hypervolume": {"tau_max": 1.6},
        "the number of obtained nondominated points": {"tau_max": 80},
        "the average CPU time": {"tau_max": 90},
        "av number of iters": {"tau_max": 70},
        "av time for each iter": {"tau_max": 4},
        "IGD+": {"tau_max": 1e4},
        "the average stepsize": {"tau_max": 100}
    }

    for metric_name, config in metric_configs.items():
        performance_profiles_plot(
            results=metrics_all,
            methods=list(next(iter(metrics_all.values())).keys()),
            metric_name=metric_name,
            tau_max_main=config.get("tau_max", 300),
            num_points=100
        )


if __name__ == "__main__":
    # N: number of rows; k: multiplier, p = k*N (number of features)
    run_all_data(
        nmax=200,
        N_list=(20, 50, 100, 150),
        k_list=(100, 150, 200),
        mode="maf_polygenic",
        mode_kwargs=dict(heritability=0.5, n_qtl=None),
        output_file="Results_synthetic_genomic.xlsx"
    )