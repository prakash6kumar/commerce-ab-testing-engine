from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from stats_engine import (
    cuped_ttest,
    delta_method_ratio_test,
    get_connection,
    load_clean_user_metrics,
    query_df,
    welch_ttest,
)

OUTPUT_DIR = Path("data/processed")
FIGURES_DIR = Path("reports/figures")
TIERS = ["small", "medium", "enterprise"]


def load_weekly_user_sessions(conn) -> pd.DataFrame:
    """
    Aggregates post-exposure checkout sessions to (user_id, exp_week)
    so the Delta Method can be applied cleanly per week.
    """
    sql = """
    SELECT
        exp_week,
        variant,
        user_id,
        COUNT(*)::FLOAT AS checkout_sessions,
        SUM(converted)::FLOAT AS converted_sessions
    FROM exp_session_metrics
    WHERE NOT is_mobile_safari
    GROUP BY exp_week, variant, user_id;
    """
    return query_df(conn, sql)


def run_tier_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier in TIERS:
        sub = df[df["merchant_tier"] == tier].copy()
        ctrl = sub[sub["variant"] == "control"]
        treat = sub[sub["variant"] == "treatment"]

        conv = cuped_ttest(sub, "exp_converted", "pre_converted")
        gmv = cuped_ttest(sub, "exp_gmv_usd", "pre_gmv_usd")
        latency = welch_ttest(
            treat["avg_checkout_latency_ms"].values,
            ctrl["avg_checkout_latency_ms"].values,
        )
        refund = delta_method_ratio_test(sub, "exp_refunded_orders", "exp_orders")

        for metric_name, res in [
            ("User Conversion (CUPED)", conv),
            ("GMV per User (CUPED)", gmv),
            ("Avg Checkout Latency (ms)", latency),
            ("Order Refund Rate (Delta)", refund),
        ]:
            rows.append(
                {
                    "merchant_tier": tier,
                    "metric": metric_name,
                    "n_users": len(sub),
                    **res,
                }
            )

    seg_df = pd.DataFrame(rows)
    rejected, p_adj, _, _ = multipletests(
        seg_df["p_value"].values, alpha=0.05, method="fdr_bh"
    )
    seg_df["p_value_bh"] = p_adj
    seg_df["significant_bh"] = rejected
    return seg_df


def run_weekly_novelty(weekly_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for week in sorted(weekly_df["exp_week"].unique()):
        sub = weekly_df[weekly_df["exp_week"] == week]
        res = delta_method_ratio_test(sub, "converted_sessions", "checkout_sessions")
        rows.append({"exp_week": int(week), **res})
    return pd.DataFrame(rows)


def plot_merchant_tier_tradeoff(seg_df: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    tier_labels = ["Small", "Medium", "Enterprise"]
    x_pos = np.arange(len(TIERS))

    # Panel 1: User Conversion Relative Lift (%)
    conv_df = seg_df[seg_df["metric"] == "User Conversion (CUPED)"].set_index("merchant_tier").loc[TIERS]
    conv_lift_pct = conv_df["rel_lift"].values * 100
    conv_err_pct = (conv_df["ci_high"].values - conv_df["abs_diff"].values) / conv_df["control_mean"].values * 100
    colors_conv = ["#2E7D32" if sig else "#9E9E9E" for sig in conv_df["significant_bh"]]

    axes[0].bar(x_pos, conv_lift_pct, yerr=conv_err_pct, capsize=5, color=colors_conv, alpha=0.88, width=0.55)
    axes[0].axhline(0, color="black", linewidth=0.9, linestyle="--")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(tier_labels, fontsize=11)
    axes[0].set_ylabel("Relative Lift (%) with 95% CI", fontsize=10)
    axes[0].set_title("Primary: User Conversion Lift (CUPED)", fontsize=12, fontweight="bold")

    for i, (val, err) in enumerate(zip(conv_lift_pct, conv_err_pct)):
        axes[0].text(i, val + err + 0.6, f"{val:+.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Panel 2: Checkout Latency Increase (ms)
    lat_df = seg_df[seg_df["metric"] == "Avg Checkout Latency (ms)"].set_index("merchant_tier").loc[TIERS]
    lat_diff = lat_df["abs_diff"].values
    lat_err = lat_df["ci_high"].values - lat_df["abs_diff"].values
    colors_lat = ["#1976D2", "#1976D2", "#C62828"]

    axes[1].bar(x_pos, lat_diff, yerr=lat_err, capsize=5, color=colors_lat, alpha=0.88, width=0.55)
    axes[1].axhline(100, color="#C62828", linewidth=1.1, linestyle=":", label="100ms Guardrail Threshold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(tier_labels, fontsize=11)
    axes[1].set_ylabel("Latency Change (ms) with 95% CI", fontsize=10)
    axes[1].set_title("Guardrail: Checkout Latency Impact", fontsize=12, fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=9)

    for i, (val, err) in enumerate(zip(lat_diff, lat_err)):
        axes[1].text(i, val + err + 10, f"+{val:.0f} ms", ha="center", va="bottom", fontsize=10, fontweight="bold")

    fig.suptitle(
        "Checkout Shipping Estimator: Conversion Gain vs. Latency Trade-Off by Merchant Tier",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_weekly_novelty(weekly_res: pd.DataFrame, out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)

    weeks = weekly_res["exp_week"].values
    lift_pp = weekly_res["abs_diff"].values * 100
    err_pp = (weekly_res["ci_high"].values - weekly_res["abs_diff"].values) * 100

    ax.errorbar(
        weeks,
        lift_pp,
        yerr=err_pp,
        fmt="-o",
        color="#1565C0",
        ecolor="#64B5F6",
        elinewidth=2,
        capsize=5,
        linewidth=2.2,
        markersize=7,
        label="Session Conversion Lift (Delta Method 95% CI)",
    )
    ax.axhline(0, color="black", linewidth=0.9, linestyle="--")
    ax.set_xticks(weeks)
    ax.set_xticklabels([f"Week {w}" for w in weeks], fontsize=11)
    ax.set_ylabel("Absolute Lift (Percentage Points)", fontsize=10)
    ax.set_title("Weekly Novelty Decay: Session Conversion Lift (Weeks 1 to 4)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)

    for w, val, err in zip(weeks, lift_pp, err_pp):
        ax.text(w, val + err + 0.15, f"{val:+.2f} pp", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    conn = get_connection()
    try:
        user_df = load_clean_user_metrics(conn)
        weekly_df = load_weekly_user_sessions(conn)
    finally:
        conn.close()

    # 1. Merchant-Tier Segmentation
    print("=== 1. MERCHANT-TIER SEGMENTATION (BH-ADJUSTED ACROSS 12 TESTS, FDR = 0.05) ===")
    seg_df = run_tier_segmentation(user_df)
    display_seg = seg_df[
        [
            "merchant_tier",
            "metric",
            "control_mean",
            "treatment_mean",
            "abs_diff",
            "rel_lift",
            "p_value_bh",
            "significant_bh",
        ]
    ].copy()
    display_seg["control_mean"] = display_seg["control_mean"].map(lambda v: f"{v:.4f}")
    display_seg["treatment_mean"] = display_seg["treatment_mean"].map(lambda v: f"{v:.4f}")
    display_seg["abs_diff"] = display_seg["abs_diff"].map(lambda v: f"{v:+.4f}")
    display_seg["rel_lift"] = display_seg["rel_lift"].map(lambda v: f"{v:+.2%}")
    display_seg["p_value_bh"] = display_seg["p_value_bh"].map(lambda v: f"{v:.4e}")
    print(display_seg.to_string(index=False))

    # 2. Weekly Novelty Decay
    print("\n=== 2. WEEKLY NOVELTY DECAY (SESSION CONVERSION, DELTA METHOD) ===")
    weekly_res = run_weekly_novelty(weekly_df)
    display_wk = weekly_res[
        ["exp_week", "control_mean", "treatment_mean", "abs_diff", "rel_lift", "p_value"]
    ].copy()
    display_wk["control_mean"] = display_wk["control_mean"].map(lambda v: f"{v:.4%}")
    display_wk["treatment_mean"] = display_wk["treatment_mean"].map(lambda v: f"{v:.4%}")
    display_wk["abs_diff"] = display_wk["abs_diff"].map(lambda v: f"{v:+.4%}")
    display_wk["rel_lift"] = display_wk["rel_lift"].map(lambda v: f"{v:+.2%}")
    display_wk["p_value"] = display_wk["p_value"].map(lambda v: f"{v:.4e}")
    print(display_wk.to_string(index=False))

    # 3. Export CSVs & Charts
    seg_df.to_csv(OUTPUT_DIR / "day4_segment_results.csv", index=False)
    weekly_res.to_csv(OUTPUT_DIR / "day4_weekly_novelty.csv", index=False)

    plot_merchant_tier_tradeoff(seg_df, FIGURES_DIR / "merchant_tier_tradeoff.png")
    plot_weekly_novelty(weekly_res, FIGURES_DIR / "weekly_novelty_decay.png")

    print(f"\nSaved CSVs to {OUTPUT_DIR}/ and charts to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()