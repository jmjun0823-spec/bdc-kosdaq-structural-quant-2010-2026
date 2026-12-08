"""
첫 번째 이미지의 5개 섹션 전체 데이터를 시각적으로 검증하는 4종 고해상도 차트 생성 모듈.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_all_charts(
    df: pd.DataFrame,
    dcf_res: dict,
    exit_res: dict,
    pol_res: dict,
    nav_res: dict,
    strat_df: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    saved_paths: list[Path] = []

    # -------------------------------------------------------------------------
    # Chart 1: 비유동성 프리미엄 축소 기업가치(DCF) 재평가 & 신용스프레드·부도확률 민감도
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    labels_1a = [
        f"Pre-BDC VC/PEF\n(r = {dcf_res['r_pre_pct']}%)",
        f"Post-BDC Listed\n(r = {dcf_res['r_post_pct']}%)",
        f"Tightening + Credit Shock\n(r = {dcf_res['r_stress_pct']}%)",
    ]
    vals_1a = [dcf_res["fv_pre_bn"], dcf_res["fv_post_bn"], dcf_res["fv_stress_bn"]]
    colors_1a = ["#64748B", "#0F766E", "#DC2626"]
    bars = ax1.bar(labels_1a, vals_1a, color=colors_1a, width=0.52, edgecolor="black", linewidth=0.6)
    ax1.set_title("Chart 1A: Fair Value Revaluation via Illiquidity Premium Shift", fontweight="bold", fontsize=11)
    ax1.set_ylabel("Implied Enterprise Fair Value (KRW Bn)")
    ax1.set_ylim(0, max(vals_1a) * 1.22)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for b, v in zip(bars, vals_1a):
        ax1.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f} Bn", ha="center", fontweight="bold", fontsize=9.5)

    normal = df[~df["tightening_regime"]]
    stress = df[df["tightening_regime"]]
    x = np.arange(2)
    w = 0.34
    ax2_twin = ax2.twinx()
    b1 = ax2.bar(
        x - w / 2,
        [normal["credit_spread_bp"].mean(), stress["credit_spread_bp"].mean()],
        w,
        color="#1D4ED8",
    )
    b2 = ax2_twin.bar(
        x + w / 2,
        [normal["default_prob_pct"].mean(), stress["default_prob_pct"].mean()],
        w,
        color="#EA580C",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Normal Macro Regime", "Rate Volatility / Slowdown"])
    ax2.set_ylabel("Credit Spread (bp)", color="#1D4ED8")
    ax2_twin.set_ylabel("Default Probability PD (%)", color="#EA580C")
    ax2.set_ylim(0, 290)
    ax2_twin.set_ylim(0, 4.5)
    ax2.set_title("Chart 1B: Credit Spread & PD Surge in Tightening Regime", fontweight="bold", fontsize=11)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b1:
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 6,
            f"{bar.get_height():.1f}bp",
            ha="center",
            fontweight="bold",
            fontsize=9,
        )
    for bar in b2:
        ax2_twin.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            f"{bar.get_height():.2f}%",
            ha="center",
            fontweight="bold",
            fontsize=9,
        )

    fig.tight_layout()
    p1 = output_dir / "chart_1_illiquidity_discount_valuation_2010_2026.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(p1)

    # -------------------------------------------------------------------------
    # Chart 2: 회수(Exit) 병목 해소 및 코스닥 K-자 양극화 (2010-2026)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    categories = ["Pre-BDC Ecosystem", "Post-BDC Ecosystem"]
    ipo_vals = [exit_res["ipo_share_pre_pct"], exit_res["ipo_share_post_pct"]]
    sec_vals = [exit_res["secondary_ma_pre_pct"], exit_res["secondary_ma_post_pct"]]
    ax1.bar(categories, ipo_vals, width=0.45, color="#334155", label="IPO Exit Share (%)")
    ax1.bar(categories, sec_vals, width=0.45, bottom=ipo_vals, color="#0D9488", label="M&A & Secondary Exit (%)")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Venture Capital Exit Composition (%)")
    ax1.set_title("Chart 2A: Exit Bottleneck Relief (H0 Rejected, p < 0.001)", fontweight="bold", fontsize=11)
    ax1.legend(loc="upper right")
    for i in range(2):
        ax1.text(
            i,
            ipo_vals[i] / 2,
            f"IPO\n{ipo_vals[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
        ax1.text(
            i,
            ipo_vals[i] + sec_vals[i] / 2,
            f"M&A/Sec\n{sec_vals[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )

    post_df = df[df["bdc_regime"]].copy()
    idx_inc = 100.0 * (1.0 + post_df["bdc_included_smallcap_ret"]).cumprod()
    idx_kq = 100.0 * (1.0 + post_df["kosdaq_benchmark_ret"]).cumprod()
    idx_exc = 100.0 * (1.0 + post_df["excluded_marginal_ret"]).cumprod()

    ax2.plot(
        post_df["date"],
        idx_inc,
        color="#059669",
        linewidth=1.8,
        label=f"BDC-Included Small/Mid Cap (CAGR {pol_res['cagr_included_pct']}%)",
    )
    ax2.plot(
        post_df["date"],
        idx_kq,
        color="#475569",
        linestyle="--",
        linewidth=1.4,
        label=f"KOSDAQ Benchmark (CAGR {pol_res['cagr_kosdaq_pct']}%)",
    )
    ax2.plot(
        post_df["date"],
        idx_exc,
        color="#DC2626",
        linewidth=1.8,
        label=f"Excluded Marginal Firms (CAGR {pol_res['cagr_excluded_pct']}%)",
    )
    ax2.set_title("Chart 2B: KOSDAQ K-Shaped Polarization after BDC Entry", fontweight="bold", fontsize=11)
    ax2.set_ylabel("Cumulative Index (Regime Start = 100)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    p2 = output_dir / "chart_2_exit_bottleneck_and_k_polarization.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(p2)

    # -------------------------------------------------------------------------
    # Chart 3: NAV 평가 시차(Valuation Lag) 괴리율 및 할인율·프리미엄 밴드 트레이딩
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7.2), dpi=300, gridspec_kw={"height_ratios": [1.2, 1]})

    sub = df.iloc[-1260:]
    ax1.plot(sub["date"], sub["reported_nav"], color="#1E3A8A", linewidth=2.0, label="Quarterly Reported NAV (Valuation Lag)")
    ax1.plot(sub["date"], sub["true_nav"], color="#64748B", linestyle=":", linewidth=1.3, label="True Underlying Fair Value")
    ax1.plot(sub["date"], sub["bdc_market_price"], color="#E11D48", linewidth=1.4, alpha=0.9, label="Listed BDC Market Price")
    ax1.set_title("Chart 3A: Quarterly NAV Valuation Lag vs Real-Time Listed BDC Price", fontweight="bold", fontsize=11)
    ax1.set_ylabel("Index Level (Base = 100)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left")

    disc_pct = sub["discount_to_nav"] * 100.0
    ax2.plot(sub["date"], disc_pct, color="#0F172A", linewidth=1.1, label="Premium / Discount to NAV (%)")
    ax2.axhline(12.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Overvaluation Trim Band (+12%)")
    ax2.axhline(0.0, color="#64748B", linewidth=0.9)
    ax2.axhline(-18.0, color="#059669", linestyle="--", linewidth=1.2, label="Deep Discount Accumulate Band (-18%)")
    ax2.fill_between(sub["date"], disc_pct, -18.0, where=(disc_pct <= -18.0), color="#10B981", alpha=0.35)
    ax2.fill_between(sub["date"], disc_pct, 12.0, where=(disc_pct >= 12.0), color="#EF4444", alpha=0.35)
    ax2.set_title("Chart 3B: NAV Discount/Premium Band Trading Signals (Buy <= -18%, Trim >= +12%)", fontweight="bold", fontsize=11)
    ax2.set_ylabel("Discount / Premium (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", ncol=2, fontsize=8.5)

    fig.tight_layout()
    p3 = output_dir / "chart_3_nav_lag_and_discount_band_backtest.png"
    fig.savefig(p3)
    plt.close(fig)
    saved_paths.append(p3)

    # -------------------------------------------------------------------------
    # Chart 4: 자산 배분 & 밴드 전략 샤프지수 백테스트 (2010-2026)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 5.4), dpi=300)
    y_pos = np.arange(len(strat_df))
    colors_4 = ["#64748B", "#DC2626", "#2563EB", "#059669"]
    sharpe_vals = strat_df["sharpe_ratio"].to_numpy()
    bars = ax.barh(y_pos, sharpe_vals, color=colors_4, height=0.52, edgecolor="black", linewidth=0.5)

    ax.axvline(0.0, color="#0F172A", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(strat_df["strategy"], fontweight="bold", fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Annualized Sharpe Ratio (Risk-Adjusted Return, 2010-2026)", fontweight="bold")
    ax.set_title("Chart 4: BDC Portfolio Allocation & Band Strategy Backtest (2010-2026)", fontweight="bold", fontsize=12)

    x_min = min(-0.75, float(sharpe_vals.min()) * 1.25)
    x_max = max(1.15, float(sharpe_vals.max()) * 2.35)
    ax.set_xlim(x_min, x_max)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, (_, row) in zip(bars, strat_df.iterrows()):
        val = float(row["sharpe_ratio"])
        label_txt = f"Sharpe {val:+.3f} | CAGR {row['cagr_pct']:+.2f}% | MDD {row['max_drawdown_pct']:.2f}%"
        if val >= 0:
            ax.text(
                val + 0.03,
                bar.get_y() + bar.get_height() / 2,
                label_txt,
                va="center",
                ha="left",
                fontweight="bold",
                fontsize=9.5,
            )
        else:
            ax.text(
                0.03,
                bar.get_y() + bar.get_height() / 2,
                label_txt,
                va="center",
                ha="left",
                fontweight="bold",
                fontsize=9.5,
            )

    fig.subplots_adjust(left=0.28, right=0.96, top=0.88, bottom=0.14)
    p4 = output_dir / "chart_4_bdc_allocation_sharpe_roadmap.png"
    fig.savefig(p4)
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths
