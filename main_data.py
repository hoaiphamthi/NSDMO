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

# Load real data from .npy files
def real_data(data_index=0):
    dataset_names = ["car", "car_v3", "insur", "house", "campaign", "price", "quality", "ames_house", "salary", "sales"]
    dataset_name = dataset_names[data_index]
    X_data = np.load(f"dataset/X_data/X_{dataset_name}.npy")
    y = np.load(f"dataset/y_data/y_{dataset_name}.npy")
    N, p = X_data.shape
    X = np.ones((N, p + 1))
    X[:, 1:] = X_data
    y_mean = np.mean(y)
    return X, y, y_mean, N, p, dataset_name

# Compute objective function P1
def P1(beta, X_train_run, y_train):
    N = X_train_run.shape[0]
    y_pred = X_train_run @ beta
    f1 = np.sum((y_train - y_pred) ** 2) / N
    f2 = np.sum(beta ** 2)
    return np.array([f1, f2])

# Compute gradient of P1
def P1_gradient(beta, X_train_run, y_train):
    N = X_train_run.shape[0]
    y_pred = X_train_run @ beta
    grad_f1 = (-2 / N) * X_train_run.T @ (y_train - y_pred)
    grad_f2 = 2 * beta
    return np.array([grad_f1, grad_f2])

# Run optimization for a single dataset
def run_problem(nmax=200, data_index=0, excel_writer=None, methods=None, computePoints=None):
    X, y, _, N, p, dataset_name = real_data(data_index)
    X_data = StandardScaler().fit_transform(X[:, 1:])
    y = StandardScaler().fit_transform(y.reshape(-1, 1)).ravel()
    X_train, X_test, y_train, y_test = train_test_split(X_data, y, test_size=0.2, random_state=42)
    print(f"\nDataset: {dataset_name}, N: {N}, p: {p}")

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

    headers = ["Method", "CPU Time", "Iter", "CPU Time/Iter", "Stepsize", "Nondominated points", "Purity", "Hypervolume",  "IGD+"]
    print(f"\nResults for dataset: {dataset_name}")
    print(tabulate(table, headers=headers, tablefmt="grid"))

    columns = ["Method", "CPU Time", "Iter", "CPU Time/Iter", "Stepsize", "Nondominated points", "Purity",  "Hypervolume", "IGD+"]
    df = pd.DataFrame(table, columns=columns)
    df["Dataset"] = dataset_name

    fig, axes = plt.subplots(1, len(methods), figsize=(20, 6))
    fig.suptitle(f"Outcome Space for {dataset_name}_dataset", fontsize=16, color='red')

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
    plt.show()
    
    # f_start --> f_opt
    n_methods = len(methods)
    ncols = 3
    nrows = int(np.ceil(n_methods / ncols))

    fig_conn, axes_conn = plt.subplots(nrows, ncols, figsize=(18, 10))
    axes_conn = axes_conn.flatten()  
    fig_conn.suptitle(f"{dataset_name}", fontsize=14, color="red")

    for idx, method in enumerate(methods):
        ax = axes_conn[idx]
        f_values = np.array(f_opts[method])
        F_Pareto = np.array(results[method]["F_nondominated"])

        if f_values.shape[1] == 2:
            for j, x_0 in enumerate(x_samples):
                f_start = P1(x_0, X_train_run, y_train).squeeze()
                f_opt = f_opts[method][j]

                if any(np.allclose(f_opt, f_p, atol=1e-8) for f_p in F_Pareto):
                    ax.plot([f_start[0], f_opt[0]], [f_start[1], f_opt[1]], "k-", linewidth=0.5)
                    ax.scatter(f_start[0], f_start[1], c="blue", s=15, marker="o")
                    ax.scatter(f_opt[0], f_opt[1], c="red", s=15, marker="x")

            ax.set_xlabel("$f_1$")
            ax.set_ylabel("$f_2$")
            ax.set_title(method, fontsize=11)

    for k in range(n_methods, len(axes_conn)):
        fig_conn.delaxes(axes_conn[k])

    fig_conn.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    fig_conn.savefig(f"{dataset_name}_plot.pdf", bbox_inches='tight', pad_inches=0.3)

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
            best_val = max(all_vals)  # maximize metrics
        else:
            best_val = min(v for v in all_vals if v > 0) if any(v > 0 for v in all_vals) else float("inf")

        for method in methods:
            val = values[method][metric_name]
            if metric_name in invert_metrics:
                ratio = best_val / val if val > 0 else float("inf")
            else:
                ratio = val / best_val if best_val > 0 else float("inf")
            r[method].append(ratio)

    # --- Compute performance profile curves ---
    tau_values_main = np.logspace(0, np.log10(tau_max_main), num_points)
    perf_main, rho_at_1 = {}, {}
    for method in methods:
        rp = np.array(r[method])
        perf_main[method] = [np.mean(rp <= tau) for tau in tau_values_main]
        rho_at_1[method] = np.mean(rp <= 1)


    # --- Plot ---
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)

    # --- Define styles ---
    other_colors = ["black", "blue", "green", "purple"]
    markers = ["*", "o", "s", "D", "^", "v"]
    marker_size = 100
    mark_spacing = 20

    # --- Main plot ---
    for i, method in enumerate(methods):
        # Define color and linestyle
        if method == "NSDMO1":
            color, linestyle = "red", "-"
        elif method == "BBDMO":
            color, linestyle = "gold", "-"
        else:
            idx = [m for m in methods if m not in ["NSDMO1", "BBDMO"]].index(method)
            color, linestyle = other_colors[idx], "--"
        
        marker = markers[i % len(markers)]
        
        # Offset marker to avoid overlap
        start_idx = i * (len(tau_values_main) // len(methods)) 

        # Plot line with markers
        ax.plot(
            tau_values_main, perf_main[method],
            label=method, color=color, linestyle=linestyle, linewidth=2.8,
            marker=marker, markersize=6, markevery=(start_idx, mark_spacing), zorder=1
        )
        
        # Highlight point at tau=1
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
    ax.set_title(f'Performance profiles for {metric_name} - Set 2', fontsize=11)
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
        plt.savefig(f"PerformanceProfiles_{safe_metric_name}_set2.png", dpi=300, bbox_inches="tight")

    plt.show()


# Main function to run all datasets and generate performance profiles
def run_all_data(nmax):
    nmax = nmax
    dataset_names = ["car", "car_v3", "insur", "house", "campaign", "price", "quality", "ames_house", "salary", "sales"]
    methods = {"SDMO": SDMO, "BBDMO": BBDMO, "NSDMO1": NSDMO1, "NSDMO2": NSDMO2, "NSDMO3": NSDMO3, "NSDMO4": NSDMO4}
    all_dfs = []

    print("\n======================= START =======================")
    
    for data_index in range(len(dataset_names)):
        print(f"\n=== Processing dataset {data_index + 1}/{len(dataset_names)} ===")
        df = run_problem(
            nmax=nmax,
            data_index=data_index,
            methods=methods,
            computePoints=computePoints
        )
        all_dfs.append(df)

        
    print("\n======================= DONE =======================")

    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_excel("All_Results_set2.xlsx", index=False)
    print("All results saved to All_Results_set2.xlsx")

    metrics_all = defaultdict(dict)

    for (problem, group) in final_df.groupby("Dataset"):
        for _, row in group.iterrows():
            method = row["Method"]
            original_metrics = {
                "Purity metric": row["Purity"],
                "Hypervolume": row["Hypervolume"],
                "the number of obtained nondominated points": row["Nondominated points"],
                "the average CPU time": row["CPU Time"],
                "the average number of iterations": row["Iter"],
                "the average CPU time for each iteration": row["CPU Time/Iter"],
                "IGD+": row["IGD+"],
                "the average stepsize": row["Stepsize"]
            }

            metrics_all[problem][method] = original_metrics

    metric_configs = {
        "Purity metric": {"tau_max": 1.2},
        "Hypervolume": {"tau_max": 1.2},
        "the number of obtained nondominated points": {"tau_max": 1.2},
        "the average CPU time": {"tau_max": 3},
        "the average number of iterations": {"tau_max": 3},
        "the average CPU time for each iteration": {"tau_max": 3},
        "IGD+": {"tau_max": 30},
        "the average stepsize": {"tau_max": 3}
    }

    # === Draw performance profile for all metrics ===
    for metric_name, config in metric_configs.items():
        performance_profiles_plot(
            results=metrics_all,                
            methods=list(next(iter(metrics_all.values())).keys()),  
            metric_name=metric_name,
            tau_max_main=config.get("tau_max", 300),  # main plot limit
            num_points=100
        )

if __name__ == "__main__":
      run_all_data(200)

