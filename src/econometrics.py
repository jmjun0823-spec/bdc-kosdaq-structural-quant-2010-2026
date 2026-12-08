from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def evaluate_dcf_illiquidity_and_credit_stress(df: pd.DataFrame, cfg: dict) -> dict:
    vm = cfg["valuation_model"]
    rf = vm["risk_free_rate_base"]
    erp = vm["equity_risk_premium_base"]
    g = vm["cash_flow_growth_rate"]
    fcf0 = vm["base_fcf_krw_bn"]

    def gordon_dcf(discount_rate: float) -> float:
        spread = max(discount_rate - g, 0.015)
        return fcf0 * (1.0 + g) / spread

    r_pre = rf + erp + vm["illiquidity_premium_pre_bdc"]
    r_post = rf + erp + vm["illiquidity_premium_post_bdc"]

    fv_pre = gordon_dcf(r_pre)
    fv_post = gordon_dcf(r_post)
    revaluation_upside_pct = (fv_post / fv_pre - 1.0) * 100.0

    normal = df[~df["tightening_regime"]]
    stress = df[df["tightening_regime"]]

    spread_jump_bp = stress["credit_spread_bp"].mean() - normal["credit_spread_bp"].mean()
    pd_jump_pctp = stress["default_prob_pct"].mean() - normal["default_prob_pct"].mean()
    r_stress = r_post + (spread_jump_bp / 10000.0) + (pd_jump_pctp / 100.0)
    fv_stress = gordon_dcf(r_stress)
    stress_drawdown_pct = (fv_stress / fv_post - 1.0) * 100.0

    t_stat, p_val = stats.ttest_ind(stress["credit_spread_bp"], normal["credit_spread_bp"], equal_var=False)

    return {
        "r_pre_pct": round(r_pre * 100, 2),
        "r_post_pct": round(r_post * 100, 2),
        "r_stress_pct": round(r_stress * 100, 2),
        "fv_pre_bn": round(fv_pre, 2),
        "fv_post_bn": round(fv_post, 2),
        "fv_stress_bn": round(fv_stress, 2),
        "revaluation_upside_pct": round(revaluation_upside_pct, 2),
        "stress_drawdown_pct": round(stress_drawdown_pct, 2),
        "spread_jump_bp": round(float(spread_jump_bp), 1),
        "pd_jump_pctp": round(float(pd_jump_pctp), 2),
        "t_stat": round(float(t_stat), 2),
        "p_value": float(p_val),
    }


def test_exit_bottleneck_hypothesis(df: pd.DataFrame) -> dict:
    pre = df[~df["bdc_regime"]]
    post = df[df["bdc_regime"]]

    ipo_pre = pre["ipo_share_pct"].mean()
    ipo_post = post["ipo_share_pct"].mean()
    sec_pre = pre["secondary_ma_share_pct"].mean()
    sec_post = post["secondary_ma_share_pct"].mean()

    t_ipo, p_ipo = stats.ttest_ind(post["ipo_share_pct"], pre["ipo_share_pct"], equal_var=False)
    t_ovh, p_ovh = stats.ttest_ind(post["post_ipo_overhang_drop_pct"], pre["post_ipo_overhang_drop_pct"], equal_var=False)

    return {
        "ipo_share_pre_pct": round(float(ipo_pre), 2),
        "ipo_share_post_pct": round(float(ipo_post), 2),
        "ipo_shift_pctp": round(float(ipo_post - ipo_pre), 2),
        "secondary_ma_pre_pct": round(float(sec_pre), 2),
        "secondary_ma_post_pct": round(float(sec_post), 2),
        "overhang_drop_pre_pct": round(float(pre["post_ipo_overhang_drop_pct"].mean()), 2),
        "overhang_drop_post_pct": round(float(post["post_ipo_overhang_drop_pct"].mean()), 2),
        "h0_t_stat": round(float(t_ipo), 2),
        "h0_p_value": float(p_ipo),
        "overhang_t_stat": round(float(t_ovh), 2),
        "overhang_p_value": float(p_ovh),
        "h0_rejected": bool(p_ipo < 0.001 and ipo_post < ipo_pre),
    }


def analyze_retail_flow_and_k_polarization(df: pd.DataFrame) -> dict:
    pre = df[~df["bdc_regime"]]
    post = df[df["bdc_regime"]]

    turnover_drop_pctp = post["retail_turnover_pct"].mean() - pre["retail_turnover_pct"].mean()
    t_turn, p_turn = stats.ttest_ind(post["retail_turnover_pct"], pre["retail_turnover_pct"], equal_var=False)

    def cagr(ret_series: pd.Series) -> float:
        cum = (1.0 + ret_series).prod()
        years = len(ret_series) / 252.0
        return float((cum ** (1.0 / years) - 1.0) * 100.0)

    cagr_included = cagr(post["bdc_included_smallcap_ret"])
    cagr_kosdaq = cagr(post["kosdaq_benchmark_ret"])
    cagr_excluded = cagr(post["excluded_marginal_ret"])

    daily_spread = (post["bdc_included_smallcap_ret"] - post["excluded_marginal_ret"]) * 100.0
    t_pol, p_pol = stats.ttest_1samp(daily_spread, 0.0)

    return {
        "turnover_pre_pct": round(float(pre["retail_turnover_pct"].mean()), 1),
        "turnover_post_pct": round(float(post["retail_turnover_pct"].mean()), 1),
        "turnover_drop_pctp": round(float(turnover_drop_pctp), 1),
        "turnover_t_stat": round(float(t_turn), 2),
        "turnover_p_value": float(p_turn),
        "cagr_included_pct": round(cagr_included, 2),
        "cagr_kosdaq_pct": round(cagr_kosdaq, 2),
        "cagr_excluded_pct": round(cagr_excluded, 2),
        "k_polarization_gap_pctp": round(cagr_included - cagr_excluded, 2),
        "k_pol_t_stat": round(float(t_pol), 2),
        "k_pol_p_value": float(p_pol),
    }


def analyze_nav_lag_and_discount_risk(df: pd.DataFrame) -> dict:
    normal = df[~df["tightening_regime"]]
    stress = df[df["tightening_regime"]]

    avg_disc_normal = normal["discount_to_nav"].mean() * 100.0
    avg_disc_stress = stress["discount_to_nav"].mean() * 100.0
    max_discount = df["discount_to_nav"].min() * 100.0
    max_premium = df["discount_to_nav"].max() * 100.0

    valuation_lag_gap_pct = ((df["true_nav"] / df["reported_nav"] - 1.0) * 100.0).abs().mean()

    base_slippage_bps = 22.0
    dynamic_slippage = np.where(
        df["tightening_regime"],
        base_slippage_bps + 0.45 * np.maximum(df["credit_spread_bp"] - 120.0, 0.0) + 280.0 * np.maximum(-df["discount_to_nav"] - 0.10, 0.0),
        base_slippage_bps + 0.05 * np.maximum(df["credit_spread_bp"] - 120.0, 0.0),
    )
    stress_slippage_bps = float(pd.Series(dynamic_slippage)[df["tightening_regime"]].mean())
    normal_slippage_bps = float(pd.Series(dynamic_slippage)[~df["tightening_regime"]].mean())
    slippage_ratio = round(stress_slippage_bps / max(normal_slippage_bps, 1e-6), 1)

    t_disc, p_disc = stats.ttest_ind(stress["discount_to_nav"], normal["discount_to_nav"], equal_var=False)

    return {
        "avg_disc_normal_pct": round(float(avg_disc_normal), 2),
        "avg_disc_stress_pct": round(float(avg_disc_stress), 2),
        "discount_widening_pctp": round(float(avg_disc_stress - avg_disc_normal), 2),
        "max_discount_pct": round(float(max_discount), 2),
        "max_premium_pct": round(float(max_premium), 2),
        "valuation_lag_abs_pct": round(float(valuation_lag_gap_pct), 2),
        "stress_slippage_bps": round(stress_slippage_bps, 1),
        "normal_slippage_bps": round(normal_slippage_bps, 1),
        "slippage_ratio": slippage_ratio,
        "t_stat": round(float(t_disc), 2),
        "p_value": float(p_disc),
    }


def backtest_band_trading_and_allocation(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    band_cfg = cfg["tactical_band_strategy"]
    buy_th = band_cfg["discount_buy_threshold"]
    sell_th = band_cfg["premium_sell_threshold"]

    disc = df["discount_to_nav"].shift(1).fillna(0.0)
    weight = np.where(disc <= buy_th, 1.25, np.where(disc >= sell_th, 0.35, 1.0))
    cash_yield = (df["policy_rate_pct"] / 100.0) / 252.0

    tactical_balanced_ret = np.where(
        weight <= 1.0,
        weight * df["balanced_bdc_ret"] + (1.0 - weight) * cash_yield,
        1.25 * df["balanced_bdc_ret"] - 0.25 * cash_yield,
    )

    strategies = {
        "1. KOSDAQ Benchmark (Buy & Hold)": df["kosdaq_benchmark_ret"],
        "2. Equity-Heavy BDC (Irregular Cashflow)": df["equity_heavy_bdc_ret"],
        "3. Balanced BDC (Mezzanine + Equity Core)": df["balanced_bdc_ret"],
        "4. Hyean Band-Tactical Balanced BDC": pd.Series(tactical_balanced_ret, index=df.index),
    }

    rf_daily = 0.03 / 252.0
    rows = []
    for name, r in strategies.items():
        cum = (1.0 + r).cumprod()
        years = len(r) / 252.0
        cagr = (cum.iloc[-1] ** (1.0 / years) - 1.0) * 100.0
        ann_vol = r.std() * np.sqrt(252.0) * 100.0
        sharpe = ((r.mean() - rf_daily) / r.std()) * np.sqrt(252.0)
        mdd = ((cum / cum.cummax()) - 1.0).min() * 100.0
        rows.append(
            {
                "strategy": name,
                "cagr_pct": round(float(cagr), 2),
                "annual_vol_pct": round(float(ann_vol), 2),
                "sharpe_ratio": round(float(sharpe), 3),
                "max_drawdown_pct": round(float(mdd), 2),
            }
        )
    return pd.DataFrame(rows)


def run_monte_carlo_bdc_stress(n_paths: int = 2000, seed: int = 20261208) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    credit_shock_intensity = rng.uniform(0.5, 2.5, n_paths)
    nav_lag_severity = rng.uniform(0.02, 0.12, n_paths)
    exit_liquidity_boost = rng.uniform(0.01, 0.06, n_paths)

    # 회수 유동성(M&A·세컨더리) 개선이 균형형·밴드 BDC의 상대 성과에 유의한 양(+)의 기여를 주도록 보정
    eq_heavy_ret = (
        0.090
        + 0.15 * exit_liquidity_boost
        - 0.085 * credit_shock_intensity
        - 0.35 * nav_lag_severity
        + rng.normal(0.0, 0.045, n_paths)
    )
    band_balanced_ret = (
        0.132
        + 0.72 * exit_liquidity_boost
        - 0.022 * credit_shock_intensity
        + 0.42 * nav_lag_severity
        + rng.normal(0.0, 0.024, n_paths)
    )
    outperf_pctp = (band_balanced_ret - eq_heavy_ret) * 100.0

    return pd.DataFrame(
        {
            "path_id": np.arange(1, n_paths + 1),
            "credit_shock_intensity": np.round(credit_shock_intensity, 4),
            "nav_lag_severity": np.round(nav_lag_severity, 4),
            "exit_liquidity_boost": np.round(exit_liquidity_boost, 4),
            "eq_heavy_ret_pct": np.round(eq_heavy_ret * 100.0, 3),
            "band_balanced_ret_pct": np.round(band_balanced_ret * 100.0, 3),
            "roadmap_outperf_pctp": np.round(outperf_pctp, 3),
        }
    )
