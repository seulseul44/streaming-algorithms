# 스트리밍 알고리즘 실험: Online Retail 541,909건을 한 줄씩 읽으며 처리
# 실행: python experiments.py   (data/online_retail.csv.gz 필요)
# 결과: results/*.csv, figures/*.png
import csv
import gzip
import json
import math
import os
import platform
import random
import statistics as st
import time
import tracemalloc
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from algorithms import (BloomFilter, CountMinSketch, HyperLogLog,
                        ReservoirSampler, hash64)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "online_retail.csv.gz")
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)
plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

# 컬럼: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
INV, STOCK, CUST, COUNTRY = 0, 1, 6, 7


def stream():
    """gzip CSV 를 한 줄씩 읽어 돌려준다 (전체를 메모리에 올리지 않음)."""
    with gzip.open(DATA, "rt", newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            yield row


def pair_key(row):
    return row[INV] + "|" + row[STOCK]


def timed_pass(fn):
    t = time.perf_counter()
    n = fn()
    return time.perf_counter() - t, n


def mem_pass(build):
    """build() 가 만든 자료구조가 차지하는 메모리(tracemalloc 기준 retained / peak)."""
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    obj = build()
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return obj, cur - base, peak - base


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), dpi=130, bbox_inches="tight")
    plt.close()


def log(*a):
    print(*a, flush=True)


ENV = {"python": platform.python_version(), "os": platform.platform(),
       "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
log("실험 환경:", ENV)

# =====================================================================
# STEP 01. 스트림 기본 통계 + 읽기 시간(기준선)
# =====================================================================
t_read, N = timed_pass(lambda: sum(1 for _ in stream()))
log(f"[STEP01] 레코드 {N:,}건, 스트림 읽기만 {t_read:.2f}s ({N / t_read:,.0f} rows/s)")

# =====================================================================
# STEP 03. Ground Truth (정확한 값) – 한 번에 계산
# =====================================================================
log("[STEP03] Ground Truth 계산")


def build_gt():
    pairs, freq, custs, stocks, invs, country = set(), Counter(), set(), set(), set(), Counter()
    for row in stream():
        pairs.add(pair_key(row))
        freq[row[STOCK]] += 1
        if row[CUST]:
            custs.add(row[CUST])
        stocks.add(row[STOCK])
        invs.add(row[INV])
        country[row[COUNTRY]] += 1
    return dict(pairs=pairs, freq=freq, custs=custs, stocks=stocks, invs=invs, country=country)


GT = build_gt()
GT_DISTINCT = {"CustomerID": len(GT["custs"]), "StockCode": len(GT["stocks"]),
               "InvoiceNo": len(GT["invs"]), "Invoice|Stock 쌍": len(GT["pairs"])}
log("고유 개수:", GT_DISTINCT)
N_PAIRS = len(GT["pairs"])
TRUE_DUP = N - N_PAIRS
country_true = {k: v / N for k, v in GT["country"].items()}

# BF 음성(negative) 질의 20만 개: 실제 주문번호 × 실제 상품코드 조합 중 스트림에 없던 것
rng = random.Random(7)
inv_list, stock_list = sorted(GT["invs"]), sorted(GT["stocks"])
NEG = []
while len(NEG) < 200_000:
    q = rng.choice(inv_list) + "|" + rng.choice(stock_list)
    if q not in GT["pairs"]:
        NEG.append(q)

# ---------------------------------------------------------------------
# Ground Truth 각각의 시간·메모리 (알고리즘과 같은 조건으로 측정)
# ---------------------------------------------------------------------


def gt_bf():
    s = set()
    for row in stream():
        s.add(pair_key(row))
    return s


def gt_cms():
    c = Counter()
    for row in stream():
        c[row[STOCK]] += 1
    return c


def gt_hll():
    s = set()
    for row in stream():
        s.add(pair_key(row))
    return s


def gt_rs():
    rows = []
    for row in stream():
        rows.append(row)          # 정확한 균등 표본을 뽑으려면 전체를 저장해야 함
    return rows


# =====================================================================
# STEP 02 + 성능 분석: 기본 파라미터로 4개 알고리즘 실행
# =====================================================================
BF_BITS_PER_ELEM, BF_K = 10, 7
CMS_W, CMS_D = 2000, 5
HLL_P = 12
RS_K = 1000
PARAMS = {"Bloom Filter": f"m = {BF_BITS_PER_ELEM}·n = {BF_BITS_PER_ELEM * N_PAIRS:,} bits, k = {BF_K}",
          "Count-Min Sketch": f"width = {CMS_W}, depth = {CMS_D}",
          "HyperLogLog": f"p = {HLL_P} (버킷 m = {1 << HLL_P:,})",
          "Reservoir Sampling": f"k = {RS_K}"}


def run_bf(m=None, k=BF_K, seed=0):
    bf = BloomFilter(m or BF_BITS_PER_ELEM * N_PAIRS, k, seed)
    flagged = 0
    for row in stream():
        if bf.add_and_check(pair_key(row)):
            flagged += 1
    bf.flagged = flagged
    return bf


def run_cms(w=CMS_W, d=CMS_D, seed=0):
    c = CountMinSketch(w, d, seed)
    for row in stream():
        c.add(row[STOCK])
    return c


def run_hll(p=HLL_P, seed=0):
    h = HyperLogLog(p, seed)
    for row in stream():
        h.add(pair_key(row))
    return h


def run_rs(k=RS_K, seed=0):
    r = ReservoirSampler(k, seed)
    for row in stream():
        r.add(row)
    return r


summary = []
for name, alg, gt in [("Bloom Filter", run_bf, gt_bf), ("Count-Min Sketch", run_cms, gt_cms),
                      ("HyperLogLog", run_hll, gt_hll), ("Reservoir Sampling", run_rs, gt_rs)]:
    t_alg, obj = timed_pass(alg)
    t_gt, gobj = timed_pass(gt)
    _, mem_alg, peak_alg = mem_pass(alg)
    _, mem_gt, peak_gt = mem_pass(gt)
    struct = obj.size_bytes() if hasattr(obj, "size_bytes") else None
    summary.append({"알고리즘": name, "파라미터": PARAMS[name],
                    "자료구조 크기(byte)": struct,
                    "알고리즘 메모리(KB)": mem_alg / 1024, "정답(GT) 메모리(KB)": mem_gt / 1024,
                    "메모리 비율(GT/알고리즘)": mem_gt / mem_alg,
                    "알고리즘 시간(s)": t_alg, "GT 시간(s)": t_gt,
                    "알고리즘 처리량(rows/s)": N / t_alg, "GT 처리량(rows/s)": N / t_gt,
                    "순수 처리시간(s, 읽기 제외)": t_alg - t_read})
    log(f"  {name}: {t_alg:.2f}s vs GT {t_gt:.2f}s | 메모리 {mem_alg / 1024:,.1f}KB vs GT {mem_gt / 1024:,.1f}KB")
    if name == "Bloom Filter":
        BF_MAIN = obj
    elif name == "Count-Min Sketch":
        CMS_MAIN = obj
    del gobj
summary = pd.DataFrame(summary)
summary.round(3).to_csv(os.path.join(RES, "summary_main.csv"), index=False)

# ---------------------------------------------------------------------
# 정확도: Bloom Filter
# ---------------------------------------------------------------------


def bf_metrics(bf):
    fp = sum(q in bf for q in NEG)
    return {"FPR(음성 질의 20만)": fp / len(NEG),
            "이론 FPR": BloomFilter.theoretical_fpr(bf.m, bf.k, N_PAIRS),
            "중복 판정 수": bf.flagged, "실제 중복 수": TRUE_DUP,
            "잘못된 중복 판정(FP)": bf.flagged - TRUE_DUP}


bf_acc = bf_metrics(BF_MAIN)
# 거짓 음성 0 검증: 스트림에 있던 모든 쌍을 질의
bf_acc["FNR(실제 원소 531,225개 질의)"] = sum(q not in BF_MAIN for q in GT["pairs"]) / N_PAIRS
log("[BF 정확도]", bf_acc)

# ---------------------------------------------------------------------
# 정확도: Count-Min Sketch
# ---------------------------------------------------------------------


def cms_metrics(c):
    items = list(GT["freq"].items())
    err = [c.estimate(k) - v for k, v in items]
    rel = [e / v for e, (k, v) in zip(err, items)]
    top = GT["freq"].most_common(100)
    rel_top = [(c.estimate(k) - v) / v for k, v in top]
    bound = c.epsilon * c.N
    est_rank = sorted(GT["freq"], key=lambda k: -c.estimate(k))[:20]
    true_top20 = {k for k, _ in GT["freq"].most_common(20)}
    low = [(k, v) for k, v in items if v <= 10]
    return {"평균 절대오차": st.mean(err), "최대 절대오차": max(err),
            "평균 상대오차(전체 4,070종)": st.mean(rel), "중앙 상대오차": st.median(rel),
            "상위 100개 평균 상대오차": st.mean(rel_top),
            "빈도 ≤10 상품 평균 상대오차": st.mean((c.estimate(k) - v) / v for k, v in low),
            "정확히 맞힌 비율": sum(e == 0 for e in err) / len(err),
            "εN 이내 비율": sum(e <= bound for e in err) / len(err),
            "εN": bound, "1-δ": 1 - c.delta,
            "상위 20개 적중률": len(true_top20 & set(est_rank)) / 20,
            "과소추정 수(0이어야 함)": sum(e < 0 for e in err)}


cms_acc = cms_metrics(CMS_MAIN)
log("[CMS 정확도]", cms_acc)

# ---------------------------------------------------------------------
# 정확도: HyperLogLog (4개 대상 × 해시 seed 10개)
# ---------------------------------------------------------------------
SEEDS = list(range(10))
targets = {"CustomerID": lambda r: r[CUST] or None, "StockCode": lambda r: r[STOCK],
           "InvoiceNo": lambda r: r[INV], "Invoice|Stock 쌍": pair_key}
hlls = {(t, s): HyperLogLog(HLL_P, s) for t in targets for s in SEEDS}
for row in stream():
    for t, f in targets.items():
        v = f(row)
        if v is None:
            continue
        for s in SEEDS:
            hlls[(t, s)].add(v)
hll_rows = []
for t in targets:
    ests = [hlls[(t, s)].count() for s in SEEDS]
    truth = GT_DISTINCT[t]
    rels = [(e - truth) / truth for e in ests]
    hll_rows.append({"대상": t, "실제 고유 수": truth, "추정 평균": st.mean(ests),
                     "평균 상대오차": st.mean(rels), "평균 |상대오차|": st.mean(abs(x) for x in rels),
                     "최대 |상대오차|": max(abs(x) for x in rels),
                     "이론 표준오차": HyperLogLog.standard_error(HLL_P),
                     "HLL 메모리(byte)": 1 << HLL_P})
hll_acc = pd.DataFrame(hll_rows)
hll_acc.round(5).to_csv(os.path.join(RES, "hll_accuracy.csv"), index=False)
log(hll_acc.round(4).to_string())

# ---------------------------------------------------------------------
# 정확도: Reservoir Sampling (50회 반복) vs 앞에서 k개 자르기
# ---------------------------------------------------------------------


def tvd(sample_countries):
    c = Counter(sample_countries)
    n = len(sample_countries)
    keys = set(c) | set(country_true)
    return 0.5 * sum(abs(c.get(k, 0) / n - country_true.get(k, 0)) for k in keys)


TRIALS = 50
res_samplers = [ReservoirSampler(RS_K, 100 + s) for s in range(TRIALS)]
head = []
for i, row in enumerate(stream()):
    item = (i, row[COUNTRY], row[4][:7])  # (스트림 위치, 국가, 연-월)
    for rs in res_samplers:
        rs.add(item)
    if len(head) < RS_K:
        head.append(item)
rs_tvd = [tvd([x[1] for x in rs.sample]) for rs in res_samplers]
uk_share = [sum(x[1] == "United Kingdom" for x in rs.sample) / RS_K for rs in res_samplers]
positions = [x[0] for rs in res_samplers for x in rs.sample]
seg = Counter(min(p * 10 // N, 9) for p in positions)
exp_cnt = len(positions) / 10
chi2 = sum((seg[i] - exp_cnt) ** 2 / exp_cnt for i in range(10))
month_true = Counter()
for row in stream():
    month_true[row[4][:7]] += 1
rs_acc = {"Reservoir 평균 TVD(국가 분포)": st.mean(rs_tvd), "TVD 표준편차": st.stdev(rs_tvd),
          "앞 k개 자르기 TVD": tvd([x[1] for x in head]),
          "영국 비율(실제)": country_true["United Kingdom"],
          "영국 비율(표본 평균)": st.mean(uk_share), "영국 비율 표준편차": st.stdev(uk_share),
          "위치 균등성 χ²(자유도 9)": chi2, "χ² 임계값(α=0.05)": 16.92,
          "앞 k개 자르기에 포함된 월": sorted({x[2] for x in head})}
log("[Reservoir 정확도]", rs_acc)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].bar(range(10), [seg[i] for i in range(10)], color="#4C72B0")
axes[0].axhline(exp_cnt, color="red", ls="--", label=f"균등 기대값 {exp_cnt:,.0f}")
axes[0].set_xticks(range(10)); axes[0].set_xticklabels([f"{i * 10}~{i * 10 + 10}%" for i in range(10)], rotation=45, fontsize=8)
axes[0].set_title(f"Reservoir 표본의 스트림 위치 분포 (k={RS_K}, {TRIALS}회, χ²={chi2:.1f})")
axes[0].set_xlabel("스트림 내 위치 구간"); axes[0].legend()
months = sorted(month_true)
true_m = [month_true[m] / N for m in months]
rs_m = Counter(x[2] for x in res_samplers[0].sample)
head_m = Counter(x[2] for x in head)
xs = range(len(months))
axes[1].plot(xs, true_m, "k-o", label="전체 데이터(정답)", ms=4)
axes[1].plot(xs, [rs_m[m] / RS_K for m in months], "-s", color="#4C72B0", label="Reservoir 표본", ms=4)
axes[1].plot(xs, [head_m[m] / RS_K for m in months], "-^", color="#C44E52", label="앞 1,000개 자르기", ms=4)
axes[1].set_xticks(list(xs)); axes[1].set_xticklabels([m[2:] for m in months], rotation=45, fontsize=8)
axes[1].set_ylim(0, 1.05); axes[1].set_title("월별 비율: 정답 vs Reservoir vs 앞부분 자르기")
axes[1].legend(fontsize=8)
save("05_reservoir_uniformity.png")

with open(os.path.join(RES, "accuracy_main.json"), "w", encoding="utf-8") as f:
    json.dump({"env": ENV, "N": N, "read_time": t_read, "distinct": GT_DISTINCT, "true_dup": TRUE_DUP,
               "bf": bf_acc, "cms": cms_acc, "reservoir": rs_acc}, f, ensure_ascii=False, indent=2, default=str)

# =====================================================================
# 7. 파라미터 비교 실험 (가산점)
# =====================================================================
log("[PARAM] Bloom Filter")
bf_rows = []
for b in [2, 4, 6, 8, 10, 12, 16, 20]:
    m = b * N_PAIRS
    k = BloomFilter.optimal_k(m, N_PAIRS)
    t, bf = timed_pass(lambda: run_bf(m, k))
    bf_rows.append({"실험": "m 변화(최적 k)", "bits/원소": b, "m(bits)": m, "k": k, "메모리(KB)": bf.size_bytes() / 1024,
                    "시간(s)": t, **bf_metrics(bf)})
for k in [1, 2, 3, 4, 5, 6, 8, 10, 12]:
    m = 8 * N_PAIRS
    t, bf = timed_pass(lambda: run_bf(m, k))
    bf_rows.append({"실험": "k 변화(m=8n)", "bits/원소": 8, "m(bits)": m, "k": k, "메모리(KB)": bf.size_bytes() / 1024,
                    "시간(s)": t, **bf_metrics(bf)})
bf_df = pd.DataFrame(bf_rows)
bf_df.round(6).to_csv(os.path.join(RES, "param_bloom.csv"), index=False)
log(bf_df[["실험", "bits/원소", "k", "메모리(KB)", "시간(s)", "FPR(음성 질의 20만)", "이론 FPR"]].round(5).to_string())

log("[PARAM] Count-Min Sketch")
cms_rows = []
for w in [100, 200, 500, 1000, 2000, 5000, 10000]:
    t, c = timed_pass(lambda: run_cms(w, 5))
    cms_rows.append({"실험": "width 변화(d=5)", "width": w, "depth": 5, "메모리(KB)": c.size_bytes() / 1024,
                     "시간(s)": t, **cms_metrics(c)})
for d in [1, 2, 3, 4, 5, 6, 8]:
    t, c = timed_pass(lambda: run_cms(1000, d))
    cms_rows.append({"실험": "depth 변화(w=1000)", "width": 1000, "depth": d, "메모리(KB)": c.size_bytes() / 1024,
                     "시간(s)": t, **cms_metrics(c)})
cms_df = pd.DataFrame(cms_rows)
cms_df.round(5).to_csv(os.path.join(RES, "param_cms.csv"), index=False)
log(cms_df[["실험", "width", "depth", "메모리(KB)", "시간(s)", "평균 절대오차", "평균 상대오차(전체 4,070종)",
            "상위 100개 평균 상대오차", "εN 이내 비율"]].round(4).to_string())

log("[PARAM] HyperLogLog")
P_LIST = list(range(4, 17))
hl = {(t, p, s): HyperLogLog(p, s) for t in ["CustomerID", "Invoice|Stock 쌍"] for p in P_LIST for s in SEEDS}
t0 = time.perf_counter()
for row in stream():
    for t, v in (("CustomerID", row[CUST]), ("Invoice|Stock 쌍", pair_key(row))):
        if not v:
            continue
        for s in SEEDS:
            x = hash64(v, s)          # 해시는 seed 마다 한 번만 계산하고 모든 p 에 재사용
            for p in P_LIST:
                hl[(t, p, s)].add_hash(x)
hll_param_time = time.perf_counter() - t0
hll_p_rows = []
for t in ["CustomerID", "Invoice|Stock 쌍"]:
    truth = GT_DISTINCT[t]
    for p in P_LIST:
        rels = [(hl[(t, p, s)].count() - truth) / truth for s in SEEDS]
        hll_p_rows.append({"대상": t, "p": p, "버킷 수": 1 << p, "메모리(byte)": 1 << p,
                           "평균 |상대오차|": st.mean(abs(x) for x in rels), "상대오차 표준편차": st.pstdev(rels),
                           "평균 상대오차(편향)": st.mean(rels),
                           "RMSE(상대오차)": math.sqrt(st.mean(x * x for x in rels)),
                           "이론 표준오차": HyperLogLog.standard_error(p)})
hll_p_df = pd.DataFrame(hll_p_rows)
hll_p_df.round(5).to_csv(os.path.join(RES, "param_hll.csv"), index=False)
log(hll_p_df.round(4).to_string())

log("[PARAM] Reservoir Sampling")
rs_rows = []
for k in [10, 50, 100, 500, 1000, 5000, 10000]:
    samplers = [ReservoirSampler(k, 1000 + s) for s in range(30)]
    t0 = time.perf_counter()
    for row in stream():
        c = row[COUNTRY]
        for r in samplers:
            r.add(c)
    el = time.perf_counter() - t0
    tv = [tvd(r.sample) for r in samplers]
    uk = [sum(x == "United Kingdom" for x in r.sample) / k for r in samplers]
    rs_rows.append({"k": k, "평균 TVD": st.mean(tv), "TVD 표준편차": st.stdev(tv),
                    "영국 비율 평균": st.mean(uk), "영국 비율 표준편차": st.stdev(uk),
                    "이론 표준편차 √(p(1-p)/k)": math.sqrt(country_true["United Kingdom"] * (1 - country_true["United Kingdom"]) / k),
                    "표본 국가 수": st.mean(len(set(r.sample)) for r in samplers),
                    "시간(s, 30개 동시)": el})
rs_df = pd.DataFrame(rs_rows)
rs_df.round(5).to_csv(os.path.join(RES, "param_reservoir.csv"), index=False)
log(rs_df.round(4).to_string())

# =====================================================================
# 그래프
# =====================================================================
# 01 메모리·시간 요약
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
x = range(len(summary)); wbar = 0.38
axes[0].bar([i - wbar / 2 for i in x], summary["알고리즘 메모리(KB)"], wbar, label="스트리밍 알고리즘", color="#4C72B0")
axes[0].bar([i + wbar / 2 for i in x], summary["정답(GT) 메모리(KB)"], wbar, label="정확 계산(Ground Truth)", color="#C44E52")
axes[0].set_yscale("log"); axes[0].set_ylabel("메모리 (KB, 로그 스케일)")
for i, (a, g) in enumerate(zip(summary["알고리즘 메모리(KB)"], summary["정답(GT) 메모리(KB)"])):
    axes[0].text(i - wbar / 2, a, f"{a:,.0f}", ha="center", va="bottom", fontsize=8)
    axes[0].text(i + wbar / 2, g, f"{g:,.0f}", ha="center", va="bottom", fontsize=8)
axes[0].set_xticks(list(x)); axes[0].set_xticklabels(summary["알고리즘"]); axes[0].legend(fontsize=8)
axes[0].set_title("메모리 사용량 (tracemalloc 측정)")
axes[1].bar([i - wbar / 2 for i in x], summary["알고리즘 처리량(rows/s)"] / 1000, wbar, label="스트리밍 알고리즘", color="#4C72B0")
axes[1].bar([i + wbar / 2 for i in x], summary["GT 처리량(rows/s)"] / 1000, wbar, label="정확 계산(Ground Truth)", color="#C44E52")
axes[1].axhline(N / t_read / 1000, color="gray", ls="--", label="읽기만 할 때")
axes[1].set_xticks(list(x)); axes[1].set_xticklabels(summary["알고리즘"]); axes[1].set_ylabel("처리량 (천 rows/s)")
axes[1].legend(fontsize=8); axes[1].set_title("초당 처리량")
save("01_memory_time_summary.png")

# 02 Bloom
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
a = bf_df[bf_df["실험"] == "m 변화(최적 k)"]
axes[0].semilogy(a["bits/원소"], a["FPR(음성 질의 20만)"], "o-", label="실측 FPR", color="#4C72B0")
axes[0].semilogy(a["bits/원소"], a["이론 FPR"], "--", color="gray", label="이론 FPR")
for _, r in a.iterrows():
    axes[0].annotate(f"k={r['k']}\n{r['메모리(KB)']:,.0f}KB", (r["bits/원소"], r["FPR(음성 질의 20만)"]), fontsize=7,
                     textcoords="offset points", xytext=(4, 4))
axes[0].set_xlabel("원소당 비트 수 m/n"); axes[0].set_ylabel("False Positive Rate (로그)"); axes[0].legend()
axes[0].set_title("Bloom Filter: 비트 배열 크기 m 증가")
b = bf_df[bf_df["실험"] == "k 변화(m=8n)"]
ax2 = axes[1]; ax3 = ax2.twinx()
ax2.plot(b["k"], b["FPR(음성 질의 20만)"] * 100, "o-", color="#4C72B0", label="실측 FPR")
ax2.plot(b["k"], b["이론 FPR"] * 100, "--", color="gray", label="이론 FPR")
ax3.plot(b["k"], b["시간(s)"], "s:", color="#DD8452", label="처리 시간")
best = b.loc[b["FPR(음성 질의 20만)"].idxmin()]
ax2.axvline(best["k"], color="green", alpha=0.4)
ax2.set_xlabel("해시 함수 개수 k (m = 8n 고정)"); ax2.set_ylabel("FPR (%)"); ax3.set_ylabel("처리 시간 (s)")
ax3.grid(False)
h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=8); ax2.set_title("Bloom Filter: 해시 개수 k 변화")
save("02_bloom_params.png")

# 03 CMS
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
a = cms_df[cms_df["실험"] == "width 변화(d=5)"]
axes[0].loglog(a["width"], a["평균 상대오차(전체 4,070종)"], "o-", label="전체 상품 평균 상대오차", color="#4C72B0")
axes[0].loglog(a["width"], a["상위 100개 평균 상대오차"], "s-", label="상위 100개 상품", color="#55A868")
axes[0].loglog(a["width"], a["빈도 ≤10 상품 평균 상대오차"], "^-", label="빈도 10 이하 상품", color="#C44E52")
for _, r in a.iterrows():
    axes[0].annotate(f"{r['메모리(KB)']:,.0f}KB", (r["width"], r["평균 상대오차(전체 4,070종)"]), fontsize=7,
                     textcoords="offset points", xytext=(3, 5))
axes[0].set_xlabel("width (depth=5)"); axes[0].set_ylabel("평균 상대오차 (로그)"); axes[0].legend(fontsize=8)
axes[0].set_title("Count-Min Sketch: width 증가")
b = cms_df[cms_df["실험"] == "depth 변화(w=1000)"]
ax2 = axes[1]; ax3 = ax2.twinx()
ax2.plot(b["depth"], b["평균 절대오차"], "o-", color="#4C72B0", label="평균 절대오차")
ax3.plot(b["depth"], b["시간(s)"], "s:", color="#DD8452", label="처리 시간")
ax2.set_xlabel("depth (width=1000)"); ax2.set_ylabel("평균 절대오차 (건)"); ax3.set_ylabel("처리 시간 (s)"); ax3.grid(False)
h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=8); ax2.set_title("Count-Min Sketch: depth 증가")
save("03_cms_params.png")

# 04 HLL
fig, ax = plt.subplots(figsize=(8, 4.2))
for t, col in [("CustomerID", "#C44E52"), ("Invoice|Stock 쌍", "#4C72B0")]:
    s = hll_p_df[hll_p_df["대상"] == t]
    ax.plot(s["p"], s["RMSE(상대오차)"] * 100, "o-", color=col, label=f"{t} 실측 RMSE (실제 {GT_DISTINCT[t]:,})")
s = hll_p_df[hll_p_df["대상"] == "CustomerID"]
ax.plot(s["p"], s["이론 표준오차"] * 100, "k--", label="이론 표준오차 1.04/√m")
ax.set_yscale("log"); ax.set_xlabel("p (버킷 수 m = 2^p, 메모리 = m byte)"); ax.set_ylabel("상대오차 RMSE (%) 로그")
ax.set_xticks(P_LIST); ax.set_xticklabels([f"{p}\n{(1 << p) if (1 << p) < 1024 else str((1 << p) // 1024) + 'K'}B" for p in P_LIST], fontsize=7)
ax.legend(fontsize=8); ax.set_title("HyperLogLog: 버킷 수에 따른 오차 (해시 seed 10개)")
save("04_hll_params.png")

# 06 Reservoir k
fig, ax = plt.subplots(figsize=(8, 4))
ax.errorbar(rs_df["k"], rs_df["영국 비율 평균"] * 100, yerr=rs_df["영국 비율 표준편차"] * 100, fmt="o-", capsize=3,
            label="표본의 영국 비율 (30회 평균 ± 표준편차)")
ax.axhline(country_true["United Kingdom"] * 100, color="k", ls="--", label="실제 영국 비율")
ax.set_xscale("log"); ax.set_xlabel("표본 크기 k (로그)"); ax.set_ylabel("영국 비율 (%)")
ax2 = ax.twinx(); ax2.plot(rs_df["k"], rs_df["평균 TVD"], "s:", color="#C44E52", label="국가 분포 TVD"); ax2.grid(False)
ax2.set_ylabel("TVD (0이면 분포 일치)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right"); ax.set_title("Reservoir Sampling: 표본 크기 k 변화")
save("06_reservoir_params.png")

log("완료")
