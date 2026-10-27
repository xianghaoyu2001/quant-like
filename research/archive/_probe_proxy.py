# -*- coding: utf-8 -*-
"""Probe domestic data endpoints with and without the system proxy."""
import os, sys, time
import requests

URLS = {
    "eastmoney_push2his": "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.600000&fields1=f1,f2&fields2=f51,f52,f53&klt=101&fqt=1&beg=20261001&end=20261022",
    "eastmoney_push2delay": "https://push2delay.eastmoney.com/api/qt/stock/get?secid=1.600000&fields=f43,f57,f58",
    "tencent_qt": "https://qt.gtimg.cn/q=sh600000",
    "sina_hq": "https://hq.sinajs.cn/list=sh600000",
}

def probe(label, trust_env):
    s = requests.Session()
    s.trust_env = trust_env
    s.headers.update({"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"})
    print(f"\n--- {label} (trust_env={trust_env})")
    for name, url in URLS.items():
        t0 = time.time()
        try:
            r = s.get(url, timeout=8)
            txt = r.text[:90].replace("\n", " ")
            print(f"  {name:24s} HTTP {r.status_code}  {time.time()-t0:.1f}s  {txt!r}")
        except Exception as e:
            print(f"  {name:24s} FAIL {type(e).__name__}: {str(e)[:110]}")

print("env proxies:", {k: v for k, v in os.environ.items() if "proxy" in k.lower()})
probe("system proxy (trust_env=True)", True)
probe("bypass proxy (trust_env=False)", False)

# urllib getproxies view
import urllib.request
print("\nurllib getproxies():", urllib.request.getproxies())
