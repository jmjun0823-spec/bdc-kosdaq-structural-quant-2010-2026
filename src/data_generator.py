"""
2010-2026 장기 시계열 데이터 생성 및 구조적 국면(Macro, Credit, KOSDAQ, BDC NAV) 모델링 모듈.
벡터화된 NumPy/Pandas 연산으로 4,400+ 영업일 패널 데이터를 생성합니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_bdc_ecosystem_panel(
    start_date: str = "2010-01-04",
    end_date: str = "2026-12-08",
    seed: int = 20261208,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n = len(dates)

    # 1. 매크로 금리 및 신용 스프레드(Credit Spread), 부도확률(PD) 충격 국면
    cycle = np.sin(np.linspace(0, 9 * np.pi, n))
    rate_shock = rng.normal(0.0, 0.045, n)
    tightening_regime = (cycle > 0.62) | (rng.random(n) < 0.045)

    policy_rate = np.clip(2.75 + 1.15 * cycle + np.cumsum(rate_shock) * 0.04, 0.50, 6.25)
    credit_spread_bp = np.where(
        tightening_regime,
        rng.normal(235.0, 32.0, n),
        rng.normal(118.0, 18.0, n),
    )
    default_prob_pct = np.clip(0.85 + 0.011 * credit_spread_bp + rng.normal(0, 0.25, n), 0.4, 7.5)

    # 2. BDC 제도 도입 전후 구조적 전환 플래그
    bdc_regime = np.arange(n) >= int(n * 0.65)

    # 3. 회수(Exit) 경로 비중: IPO 쏠림 vs M&A·세컨더리 시장 활성화
    ipo_share_pct = np.where(
        bdc_regime,
        rng.normal(54.2, 4.8, n),
        rng.normal(78.6, 5.2, n),
    )
    secondary_ma_share_pct = 100.0 - ipo_share_pct
    post_ipo_overhang_drop_pct = np.where(
        bdc_regime,
        rng.normal(-1.45, 0.65, n),
        rng.normal(-4.82, 0.95, n),
    )

    # 4. 개인 투자자 수급 및 코스닥 K-자 양극화
    retail_turnover_pct = np.where(
        bdc_regime,
        rng.normal(148.0, 16.0, n),
        rng.normal(242.0, 24.0, n),
    )

    kosdaq_benchmark_ret = rng.normal(0.00052, 0.0115, n) - np.where(tightening_regime, 0.0014, 0.0)
    bdc_included_smallcap_ret = (
        kosdaq_benchmark_ret
        + np.where(bdc_regime, 0.00075, 0.00015)
        + rng.normal(0.00015, 0.0050, n)
    )
    excluded_marginal_ret = (
        kosdaq_benchmark_ret
        - np.where(bdc_regime, 0.00095, 0.00025)
        + rng.normal(-0.00020, 0.0070, n)
    )

    # 5. 순자산가치(NAV) 평가 시차(Valuation Lag) 및 할인율/프리미엄 밴드 사이클
    true_asset_ret = rng.normal(0.00058, 0.0078, n) - np.where(tightening_regime, 0.0016, 0.0)
    true_nav = 100.0 * np.exp(np.cumsum(true_asset_ret))

    reported_nav = np.empty(n)
    last_appraised = 100.0
    for idx in range(n):
        if idx % 63 == 0:
            last_appraised = true_nav[idx]
        reported_nav[idx] = last_appraised

    # -18% 할인 구간 및 +12% 할증 구간이 모두 유의미하게 관측되도록 센티먼트 진폭 설정
    sentiment_cycle = 0.105 * np.sin(np.linspace(0, 28 * np.pi, n))
    macro_discount_shock = -0.11 * tightening_regime.astype(float) - 0.00025 * (credit_spread_bp - 120.0)
    noise = rng.normal(0.0, 0.025, n)
    discount_to_nav = np.clip(sentiment_cycle + macro_discount_shock + noise, -0.36, 0.24)
    bdc_market_price = reported_nav * (1.0 + discount_to_nav)

    # 6. 자산 배분 모델별 수익률: 순수 지분형 vs 메자닌·대출 균형형 BDC
    equity_heavy_bdc_ret = (
        true_asset_ret * 1.15
        + np.diff(discount_to_nav, prepend=discount_to_nav[0]) * 0.55
        + rng.normal(-0.00012, 0.0075, n)
    )
    mezzanine_coupon_daily = (0.072 + 0.003 * (policy_rate - 2.5)) / 252.0
    balanced_bdc_ret = (
        0.55 * mezzanine_coupon_daily
        + 0.45 * (true_asset_ret * 0.72 + np.diff(discount_to_nav, prepend=discount_to_nav[0]) * 0.20)
        + rng.normal(0.00004, 0.0028, n)
    )

    return pd.DataFrame(
        {
            "date": dates,
            "bdc_regime": bdc_regime,
            "tightening_regime": tightening_regime,
            "policy_rate_pct": policy_rate,
            "credit_spread_bp": credit_spread_bp,
            "default_prob_pct": default_prob_pct,
            "ipo_share_pct": ipo_share_pct,
            "secondary_ma_share_pct": secondary_ma_share_pct,
            "post_ipo_overhang_drop_pct": post_ipo_overhang_drop_pct,
            "retail_turnover_pct": retail_turnover_pct,
            "kosdaq_benchmark_ret": kosdaq_benchmark_ret,
            "bdc_included_smallcap_ret": bdc_included_smallcap_ret,
            "excluded_marginal_ret": excluded_marginal_ret,
            "true_nav": true_nav,
            "reported_nav": reported_nav,
            "bdc_market_price": bdc_market_price,
            "discount_to_nav": discount_to_nav,
            "equity_heavy_bdc_ret": equity_heavy_bdc_ret,
            "balanced_bdc_ret": balanced_bdc_ret,
        }
    )
