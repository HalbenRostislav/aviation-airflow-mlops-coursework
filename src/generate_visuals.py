from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ARTIFACTS_DIR, FIGURES_DIR


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def plot_data_quality(dq: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    cols = list(dq["null_counts_before"].keys())
    before_vals = [dq["null_counts_before"][c] for c in cols]
    after_vals = [dq["null_counts_after"][c] for c in cols]
    x = np.arange(len(cols))
    w = 0.38

    b1 = axes[0].bar(x - w / 2, before_vals, width=w, color="#dc2626", alpha=0.85, label="До очищення (Bronze)")
    b2 = axes[0].bar(x + w / 2, after_vals, width=w, color="#16a34a", alpha=0.85, label="Після очищення (Silver)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cols, rotation=25, ha="right")
    axes[0].set_ylabel("Кількість пропусків (рядків)")
    axes[0].set_title("Усунення пропусків у таблиці рейсів")
    axes[0].legend(frameon=True)
    for bar in b1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + max(before_vals) * 0.015, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5, color="#991b1b", fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + max(before_vals) * 0.015, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, color="#15803d", fontweight="bold")
    axes[0].set_ylim(0, max(before_vals) * 1.14)

    stages = [
        "Сирі записи\n(Bronze)",
        "Скасовані /\nнеповні (-)",
        "Аномалії та\nдублікати (-)",
        "Валідовані\n(Silver)",
    ]
    vals = [
        dq["raw_flights_rows"],
        dq["dropped_cancelled_rows"],
        dq["dropped_outlier_rows"] + dq["dropped_duplicate_rows"],
        dq["clean_flights_rows"],
    ]
    colors = ["#2563eb", "#f97316", "#eab308", "#16a34a"]
    bars = axes[1].bar(stages, vals, color=colors, alpha=0.88)
    axes[1].set_ylabel("Кількість записів")
    axes[1].set_title(f"Баланс очищення даних (збережено {dq['retention_rate_pct']}%)")
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + dq["raw_flights_rows"] * 0.015, f"{int(h):,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Результати перевірки та очищення якості даних (Pandera DQ)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_1_data_quality.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_delays_by_hour_airline(db_stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    hdf = pd.DataFrame(db_stats["hourly_stats"]).sort_values("sched_dep_hour")
    ax1 = axes[0]
    ax1_twin = ax1.twinx()
    ax1_twin.bar(hdf["sched_dep_hour"], hdf["flights"], color="#93c5fd", alpha=0.45, label="Кількість рейсів")
    ax1.plot(hdf["sched_dep_hour"], hdf["delay_rate"] * 100.0, color="#b91c1c", marker="o", linewidth=2.2, label="Частка затримок >15 хв (%)")
    ax1.set_xlabel("Планова година вильоту")
    ax1.set_ylabel("Частка затримок >15 хв (%)", color="#b91c1c")
    ax1_twin.set_ylabel("Кількість рейсів", color="#1d4ed8")
    ax1.set_title("Залежність затримок від години доби")
    ax1.set_xticks(hdf["sched_dep_hour"])
    ax1.grid(True, alpha=0.25)
    ax1_twin.grid(False)

    adf = pd.DataFrame(db_stats["airline_stats"]).sort_values("delay_rate_15m", ascending=True)
    y = np.arange(len(adf))
    bars = axes[1].barh(y, adf["delay_rate_15m"] * 100.0, color="#2563eb", alpha=0.85)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([f"{r['carrier_code']} ({r['total_flights']:,})" for _, r in adf.iterrows()], fontsize=8.5)
    axes[1].set_xlabel("Частка затримок >15 хв (%)")
    axes[1].set_title("Рівень затримок за авіакомпаніями (січень–травень 2023)")
    for bar in bars:
        w = bar.get_width()
        axes[1].text(w + 0.4, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_2_delays_by_hour_airline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(ml: dict) -> None:
    """Plot validation ROC/PR curves for all 4 candidate families + single hold-out test curve for Champion."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), dpi=300)
    palette = {
        "LogisticRegression": "#64748b",
        "RandomForest": "#0284c7",
        "XGBoost": "#ea580c",
        "LightGBM": "#16a34a",
    }

    strict_mode = "champion_final_test" in ml
    for m in ml["models"]:
        name = m["model_name"]
        metrics = m["val_metrics"] if strict_mode else m["test_metrics"]
        split_lbl = "Val (квітень)" if strict_mode else "Test"
        col = palette.get(name, "#111827")
        axes[0].plot(
            metrics["roc_curve"]["fpr"],
            metrics["roc_curve"]["tpr"],
            label=f"{name} {split_lbl} (AUC = {metrics['roc_auc']:.4f})",
            color=col,
            linewidth=1.8,
            alpha=0.85,
        )
        axes[1].plot(
            metrics["pr_curve"]["recall"],
            metrics["pr_curve"]["precision"],
            label=f"{name} {split_lbl} (AP = {metrics['pr_auc']:.4f})",
            color=col,
            linewidth=1.8,
            alpha=0.85,
        )

    if strict_mode:
        champ_test = ml["champion_final_test"]
        tm = champ_test["test_metrics"]
        cname = champ_test["model_name"]
        axes[0].plot(
            tm["roc_curve"]["fpr"],
            tm["roc_curve"]["tpr"],
            label=f"Чемпіон {cname} Test (травень, AUC = {tm['roc_auc']:.4f})",
            color="#111827",
            linestyle="--",
            linewidth=2.4,
        )
        axes[1].plot(
            tm["pr_curve"]["recall"],
            tm["pr_curve"]["precision"],
            label=f"Чемпіон {cname} Test (травень, AP = {tm['pr_auc']:.4f})",
            color="#111827",
            linestyle="--",
            linewidth=2.4,
        )

    axes[0].plot([0, 1], [0, 1], linestyle=":", color="#9ca3af", linewidth=1.2, label="Випадковий класифікатор")
    axes[0].set_xlabel("Хибнопозитивна частка (FPR)")
    axes[0].set_ylabel("Істиннопозитивна частка (TPR)")
    axes[0].set_title("ROC-криві (валідація + фінальний тест чемпіона)")
    axes[0].legend(loc="lower right", fontsize=8.0, frameon=True)

    val_rate = ml["positive_rate"]["val"]
    test_rate = ml["positive_rate"]["test"]
    axes[1].axhline(val_rate, linestyle=":", color="#9ca3af", linewidth=1.1, label=f"Базовий рівень Val ({val_rate:.3f})")
    axes[1].axhline(test_rate, linestyle="-.", color="#6b7280", linewidth=1.1, label=f"Базовий рівень Test ({test_rate:.3f})")
    axes[1].set_xlabel("Повнота (Recall)")
    axes[1].set_ylabel("Точність (Precision)")
    axes[1].set_title("Precision-Recall криві (average precision)")
    axes[1].legend(loc="upper right", fontsize=8.0, frameon=True)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_3_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(ml: dict) -> None:
    champ_name = ml["champion_model"]
    if "champion_final_test" in ml:
        tm = ml["champion_final_test"]["test_metrics"]
    else:
        champ = next(m for m in ml["models"] if m["model_name"] == champ_name)
        tm = champ["test_metrics"]
    cm = np.array(tm["confusion_matrix"])
    thr = tm["threshold"]

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=True,
        xticklabels=["Без затримки (0)", "Затримка >15 хв (1)"],
        yticklabels=["Без затримки (0)", "Затримка >15 хв (1)"],
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Прогнозований клас")
    ax.set_ylabel("Фактичний клас")
    ax.set_title(f"Матриця помилок моделі {champ_name}\n(фінальний тест: травень 2023, поріг = {thr})")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_4_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(ml: dict) -> None:
    top = pd.DataFrame(ml["top_features"]).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 6.0), dpi=300)
    bars = ax.barh(top["feature_clean"], top["importance_pct"], color="#0f766e", alpha=0.88)
    ax.set_xlabel("Відносна важливість ознаки (%)")
    ax.set_title(f"Топ-15 найважливіших ознак моделі {ml['champion_model']} (горизонт T - 2 год)")
    ax.set_xlim(0, top["importance_pct"].max() * 1.18)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_5_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_route_clusters(clust: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=300)

    kdf = pd.DataFrame(clust["k_evaluation"])
    ax_e = axes[0]
    ax_s = ax_e.twinx()
    ax_e.plot(kdf["k"], kdf["inertia"], marker="o", color="#1d4ed8", linewidth=2.0, label="Інерція (WCSS)")
    ax_s.plot(kdf["k"], kdf["silhouette"], marker="s", color="#dc2626", linewidth=2.0, linestyle="--", label="Silhouette Score")
    ax_e.axvline(clust["optimal_k"], color="#16a34a", linestyle=":", linewidth=2.0, label=f"Обране k = {clust['optimal_k']} (компроміс)")
    ax_e.set_xlabel("Кількість кластерів (k)")
    ax_e.set_ylabel("Інерція (WCSS)", color="#1d4ed8")
    ax_s.set_ylabel("Коефіцієнт силуету", color="#dc2626")
    ax_e.set_title("Вибір числа кластерів (K-Means)")
    ax_s.grid(False)
    lines1, labels1 = ax_e.get_legend_handles_labels()
    lines2, labels2 = ax_s.get_legend_handles_labels()
    ax_e.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.2)

    rdf = pd.DataFrame(clust["route_points"])
    palette = ["#16a34a", "#2563eb", "#f59e0b", "#dc2626", "#7c3aed"]
    for cid in sorted(rdf["cluster_id"].unique()):
        sub = rdf[rdf["cluster_id"] == cid]
        lbl = sub["cluster_label"].iloc[0]
        axes[1].scatter(
            sub["pca_1"],
            sub["pca_2"],
            s=np.clip(sub["total_flights"] / 8.0, 20, 220),
            alpha=0.78,
            color=palette[cid % len(palette)],
            edgecolors="white",
            linewidth=0.6,
            label=f"К{cid}: {lbl} (n={len(sub)})",
        )
    evr = clust["pca_explained_variance_ratio"]
    axes[1].set_xlabel(f"PCA Компонента 1 ({evr[0]*100:.1f}% дисперсії)")
    axes[1].set_ylabel(f"PCA Компонента 2 ({evr[1]*100:.1f}% дисперсії)")
    axes[1].set_title(f"Кластеризація {clust['routes_clustered']} маршрутів (k = {clust['optimal_k']})")
    y_min, y_max = axes[1].get_ylim()
    axes[1].set_ylim(y_min, y_max * 1.18)
    axes[1].legend(loc="upper right", fontsize=8, frameon=True)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_6_route_clusters.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_orchestrator_benchmark(bench: dict) -> None:
    """Plot unified benchmark metrics with strictly consistent MiB units and warm mean ± std."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 5.0), dpi=300)
    names = ["Apache Airflow\n2.10.5", "Prefect 3", "Luigi 3"]
    keys = ["airflow", "prefect", "luigi"]
    colors = ["#2563eb", "#16a34a", "#ea580c"]

    unified = "wall_time_warm_sec" in bench["airflow"]
    if unified:
        times = [bench[k]["wall_time_warm_sec"]["mean"] for k in keys]
        time_errs = [bench[k]["wall_time_warm_sec"]["std"] for k in keys]
        rams = [bench[k]["container_peak_ram_mib"]["mean"] for k in keys]
        ram_errs = [bench[k]["container_peak_ram_mib"]["std"] for k in keys]
        locs = [bench[k]["orchestration_wrapper_loc"] for k in keys]
        time_title = "Прогрітий end-to-end час\n(5 таблиць Silver + Pandera)"
    else:
        times = [bench[k]["duration_sec"] for k in keys]
        time_errs = [bench[k].get("std_duration_sec", 0.0) for k in keys]
        rams = [bench[k]["peak_ram_mb"] for k in keys]
        ram_errs = [0.0, 0.0, 0.0]
        locs = [bench[k]["orchestration_loc"] for k in keys]
        time_title = "Час виконання (bronze -> silver)"

    panels = [
        (axes[0], times, time_errs, time_title, "Секунди (с)", "{:.2f} с"),
        (axes[1], rams, ram_errs, "Пікове споживання RAM\n(контейнерний контур)", "Мебібайти (MiB)", "{:.1f} MiB"),
        (axes[2], locs, [0, 0, 0], "Обсяг обгортки оркестратора\n(крок bronze -> silver)", "Рядки коду (LOC)", "{:d}"),
    ]

    for ax, vals, errs, title, ylabel, fmt in panels:
        yerr = errs if any(e > 0 for e in errs) else None
        bars = ax.bar(names, vals, yerr=yerr, capsize=4, color=colors, alpha=0.88, width=0.55)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        max_v = max((v + e for v, e in zip(vals, errs)), default=1.0)
        for bar, v, e in zip(bars, vals, errs):
            lbl = fmt.format(int(v)) if fmt == "{:d}" else fmt.format(v)
            ax.text(bar.get_x() + bar.get_width() / 2, v + e + max_v * 0.03, lbl, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, max_v * 1.22)

    fig.suptitle("Уніфікований бенчмарк оркестраторів (PostgreSQL 16, ідентичні 5 таблиць Silver + Pandera)", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_3_7_orchestrator_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()

    dq = json.loads((ARTIFACTS_DIR / "data_quality_report.json").read_text(encoding="utf-8"))
    db_stats = json.loads((ARTIFACTS_DIR / "db_stats.json").read_text(encoding="utf-8"))
    ml = json.loads((ARTIFACTS_DIR / "ml_metrics.json").read_text(encoding="utf-8"))
    clust = json.loads((ARTIFACTS_DIR / "clustering_metrics.json").read_text(encoding="utf-8"))
    bench = json.loads((ARTIFACTS_DIR / "benchmark_results.json").read_text(encoding="utf-8"))

    plot_data_quality(dq)
    plot_delays_by_hour_airline(db_stats)
    plot_roc_pr_curves(ml)
    plot_confusion_matrix(ml)
    plot_feature_importance(ml)
    plot_route_clusters(clust)
    plot_orchestrator_benchmark(bench)
    print("Generated all 7 Ukrainian 300 DPI figures in", FIGURES_DIR)


if __name__ == "__main__":
    main()
