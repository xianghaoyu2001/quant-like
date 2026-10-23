import glob, os, time, pickle, sys
from pathlib import Path
cands = sorted(glob.glob(r"E:\aiq-portable\data\cache\features_*.pkl"))
for p in cands:
    st = os.stat(p)
    print("%-60s %8.1f MB  %s" % (Path(p).name, st.st_size/1e6, time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))))
print()
p = cands[-1]
t0 = time.time()
df = __import__("pandas").read_pickle(p)
t1 = time.time()
print("read_pickle: %.1fs" % (t1-t0))
print("shape:", df.shape, " mem=%.1f MB" % (df.memory_usage(deep=True).sum()/1e6))
print("date range:", df["date"].min(), "->", df["date"].max())
print("n symbols:", df["symbol"].nunique())
print("dtypes:", dict(df.dtypes.value_counts()))
print()
print("columns (%d):" % len(df.columns))
cols = list(df.columns)
for i in range(0, len(cols), 6):
    print("   ", cols[i:i+6])
