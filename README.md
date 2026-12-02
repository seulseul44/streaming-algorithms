# 스트리밍 알고리즘 4종 구현 및 정확도·메모리 트레이드오프 분석

UCI Online Retail 구매 이벤트 541,909건을 한 줄씩 읽는 스트림으로 처리하면서
Bloom Filter, Count-Min Sketch, HyperLogLog, Reservoir Sampling을 직접 구현하고
정확한 계산(Ground Truth)과 정확도·메모리·처리 시간을 비교했습니다.

## 파일 구성

```
├── algorithms.py        # 4개 알고리즘 구현 (표준 라이브러리만 사용)
├── experiments.py       # 스트림 처리, Ground Truth 비교, 파라미터 실험, 그래프
├── prepare_data.py      # 원본 xlsx → data/online_retail.csv.gz 변환
├── data/online_retail.csv.gz
├── results/             # 실험 결과 (csv, json)
├── figures/             # 그래프
└── requirements.txt
```

## 실행 방법

```bash
pip install -r requirements.txt
python experiments.py        # 약 10분 소요
```

- 데이터: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (541,909 rows)
- `stream()` 함수가 gzip CSV를 한 줄씩 읽어 전체 데이터를 메모리에 올리지 않습니다.
- 해시 seed와 난수 seed를 고정해 정확도 결과는 항상 같게 재현됩니다. (처리 시간은 환경에 따라 다름)

## 알고리즘과 스트림 대상

| 알고리즘 | 스트림 원소 | 기본 파라미터 | 파라미터 실험 |
|---|---|---|---|
| Bloom Filter | InvoiceNo\|StockCode | m = 10n, k = 7 | m/n = 2~20, k = 1~12 |
| Count-Min Sketch | StockCode | width 2000, depth 5 | width 100~10000, depth 1~8 |
| HyperLogLog | CustomerID, StockCode, InvoiceNo, 쌍 | p = 12 | p = 4~16 (seed 10개) |
| Reservoir Sampling | 행 전체 | k = 1000 | k = 10~10000 (30회) |

## 주요 결과 (기본 파라미터)

| 알고리즘 | 정확도 | 메모리 (정답 대비) |
|---|---|---|
| Bloom Filter | FPR 0.82% (이론 0.82%), FNR 0% | 649 KB (68배 절감) |
| Count-Min Sketch | 상위 100개 상품 상대오차 2.6% | 40 KB (7.6배 절감) |
| HyperLogLog | 고유 수 상대오차 약 1% | 4.7 KB (9,318배 절감) |
| Reservoir Sampling | 국가 분포 TVD 0.021 | 488 KB (538배 절감) |
