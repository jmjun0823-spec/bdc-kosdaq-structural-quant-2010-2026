from pathlib import Path
from src.pipeline_workflow import parse_r_summary_file, run_full_pipeline


def test_end_to_end_bdc_verification(tmp_path: Path) -> None:
    claims_df = run_full_pipeline(Path("config/bdc_study_config.yaml"), tmp_path)
    assert len(claims_df) == 12
    assert bool(claims_df["verified"].all())
    for fname in [
        "historical_bdc_ecosystem_panel.csv",
        "mc_bdc_stress_paths.csv",
        "all_bdc_claims_verification.csv",
        "bdc_verification_summary.md",
        "chart_1_illiquidity_discount_valuation_2010_2026.png",
        "chart_2_exit_bottleneck_and_k_polarization.png",
        "chart_3_nav_lag_and_discount_band_backtest.png",
        "chart_4_bdc_allocation_sharpe_roadmap.png",
    ]:
        assert (tmp_path / fname).exists()


def test_parse_and_integrate_r_summary(tmp_path: Path) -> None:
    sample_r = tmp_path / "superweek_r_summary.txt"
    sample_r.write_text(
        "=== R Cross-Validation: Dec Superweek FOMC/CPI/AVGO/Volatility Drag ===\n"
        "Paths: 2000 | Mean Roadmap Outperformance: +11.3320%p | t-stat: 262.3693 | p-value: 0.000e+00\n"
        "Adjusted R-squared:  0.5401\n",
        encoding="utf-8",
    )
    parsed = parse_r_summary_file(sample_r)
    assert parsed is not None
    assert parsed["paths"] == 2000
    assert parsed["mean_outperf_pctp"] == 11.3320
    assert parsed["t_stat"] == 262.3693
    assert parsed["adj_r_squared"] == 0.5401

    claims_df = run_full_pipeline(Path("config/bdc_study_config.yaml"), tmp_path, r_summary_path=sample_r)
    c12_metric = claims_df.loc[claims_df["claim_id"] == "C12", "key_metric"].iloc[0]
    assert "+11.3320%p" in c12_metric
    md_text = (tmp_path / "bdc_verification_summary.md").read_text(encoding="utf-8")
    assert "## 6. R 교차검증 외부 요약 통합" in md_text
