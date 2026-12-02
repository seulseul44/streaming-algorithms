# UCI Online Retail 원본(xlsx) → 스트림 처리용 gzip CSV 변환 (한 번만 실행)
# 원본: https://archive.ics.uci.edu/dataset/352/online+retail
# 실행: python prepare_data.py "Online Retail.xlsx"
import csv
import gzip
import sys

import openpyxl

src = sys.argv[1] if len(sys.argv) > 1 else "Online Retail.xlsx"
wb = openpyxl.load_workbook(src, read_only=True)   # read_only = 행 단위로 읽음
n = 0
with gzip.open("data/online_retail.csv.gz", "wt", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for row in wb.active.iter_rows(values_only=True):
        w.writerow(["" if v is None else v for v in row])
        n += 1
print(f"{n - 1:,} rows → data/online_retail.csv.gz")
