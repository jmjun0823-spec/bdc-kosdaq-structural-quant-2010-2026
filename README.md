# hyean-bdc-kosdaq-quant-2026

2010~2026년 장기 시계열 및 2,000경로 몬테카를로 시뮬레이션을 통해 **기업성장집합투자기구(BDC) 도입**, **비유동성 프리미엄 축소**, **회수(IPO vs M&A·세컨더리) 구조 전환**, **코스닥 K-자 양극화**, **분기 NAV 평가 시차 및 할인율·프리미엄 밴드 전략**을 Python과 R로 교차 검증하는 저장소입니다.

## 실행 방법

```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
pytest -v
Rscript r_analytics/bdc_cross_validation.R outputs/mc_bdc_stress_paths.csv outputs/superweek_r_summary.txt
