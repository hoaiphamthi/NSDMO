import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter,LogLocator, NullLocator
from collections import defaultdict

def performance_profile_plot(results, methods, metric_name, tau_max_main=300, zoom_xlim=None, num_points=100, save_png=True):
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

    # --- Optional zoom ---
    perf_zoom, tau_values_zoom = {}, None
    if zoom_xlim:
        tau_start = max(tau_max_main + 1, zoom_xlim[0])
        tau_values_zoom = np.logspace(np.log10(tau_start), np.log10(zoom_xlim[1]), num_points)
        for method in methods:
            rp = np.array(r[method])
            perf_zoom[method] = [np.mean(rp <= tau) for tau in tau_values_zoom]

    # --- Plot ---
    if zoom_xlim:
        fig, (ax, ax_zoom) = plt.subplots(
            1, 2, figsize=(10, 7), sharey=True,
            gridspec_kw={"width_ratios": [3, 1], "wspace": 0.06}
        )
    else:
        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        ax_zoom = None

    # Define styles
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
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5) if ax.get_xlim()[1] < 10 else LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}" if x < 10 or ax.get_xlim()[1] < 10 or not np.isclose(x, 10**round(np.log10(x))) else rf'$10^{{{int(np.log10(x))}}}$'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title(f'Performance profiles for {metric_name} - Set 1', fontsize=11)
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.legend(fontsize=10, loc='lower right', bbox_to_anchor=(1, 0))

    # --- Zoom plot ---
    if ax_zoom is not None and tau_values_zoom is not None:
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
            
            ax_zoom.plot(
                tau_values_zoom, perf_zoom[method],
                color=color, linestyle=linestyle, linewidth=2.5,
                marker=marker, markersize=5, markevery=(start_idx, mark_spacing)
            )

        ax_zoom.set_xscale("log")
        ax_zoom.set_xlim(tau_values_zoom[0], zoom_xlim[1])
        ax_zoom.set_ylim(0, 1.01)
        ax_zoom.set_yticks(np.arange(0, 1.01, 0.1))
        ax_zoom.set_xlabel(r'$\tau$')
        ax_zoom.xaxis.set_major_locator(LogLocator(base=10) if ax_zoom.get_xlim()[1] >= 100 else MaxNLocator(nbins=5))
        ax_zoom.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}" if (x < 100 or ax_zoom.get_xlim()[1] < 10) else rf"$10^{{{int(np.log10(x))}}}$"))
        ax_zoom.xaxis.set_minor_locator(NullLocator())       
        ax_zoom.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)

    if save_png:
        safe_metric_name = metric_name.replace("/", "_")
        plt.savefig(f"PerformanceProfiles_{safe_metric_name}_set1.png", dpi=300, bbox_inches="tight")

    plt.show()

def run_all_problems_with_profile():

    final_df = pd.read_excel("All_Results_set1.xlsx")

    metrics_all = defaultdict(dict)

    # === Collect results ===
    for (problem, group) in final_df.groupby("Problem"):
        for _, row in group.iterrows():
            method = row["Method"]
            original_metrics = {
                "Purity metric": row["Purity"],
                "Hypervolume": row["Hypervolume"],
                "the number of obtained nondominated points": row["Nondominated points"],
                "the average CPU time(ms)": row["CPU Time(ms)"],
                "the average number of iterations": row["Iter"],
                "the average CPU time for each iteration": row["CPU Time/Iter"],
                "IGD+": row["IGD+"],
                "the average stepsize": row["Stepsize"]
            }

            metrics_all[problem][method] = original_metrics

    # === Main tau_max for each metric ===
    metric_configs = {
        "Purity metric": {"tau_max": 2},
        "Hypervolume": {"tau_max": 4},
        "the number of obtained nondominated points": {"tau_max": 3},
        "the average CPU time(ms)": {"tau_max": 200},
        "the average number of iterations": {"tau_max": 250},
        "the average CPU time for each iteration": {"tau_max": 8},
        "IGD+": {"tau_max": 6},
        "the average stepsize": {"tau_max":120}
    }

    # === Zoom configurations===
    zoom_configs = {
        "IGD+": {"zoom_xlim": (100, 1000)},
        "Hypervolume": {"zoom_xlim": (50, 1e7)},
        "Purity metric": {"zoom_xlim": (4, 5)}
    }

    # === Draw performance profile for all metrics ===
    for metric_name, config in metric_configs.items():
        zoom_conf = zoom_configs.get(metric_name, None)

        performance_profile_plot(
            results=metrics_all,                
            methods=list(next(iter(metrics_all.values())).keys()),  
            metric_name=metric_name,
            tau_max_main=config.get("tau_max", 300),  # main plot limit
            zoom_xlim=zoom_conf["zoom_xlim"] if zoom_conf else None,
            num_points=100
        )

if __name__ == "__main__":
      run_all_problems_with_profile()