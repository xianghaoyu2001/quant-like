"""网络/数据源连通性探测（Phase 0 验证用）。

探测：东财(akshare 核心)、腾讯行情、新浪行情、DeepSeek、微信通道、GitHub。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests  # noqa: E402

PROBES = [
    ("东财 push2 (akshare 实时)", "https://push2.eastmoney.com/api/qt/clist/get?pn=1&pz=1&po=1&np=1&fltt=2&invt=2&fid=f3&fs=m:1+t:2&fields=f12"),
    ("东财 push2his (K线)", "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.688981&fields1=f1&fields2=f51&klt=101&fqt=1&beg=20260101&end=20260201"),
    ("腾讯行情", "https://qt.gtimg.cn/q=sh688981"),
    ("新浪行情", "https://hq.sinajs.cn/list=sh688981"),
    ("DeepSeek API", "https://api.deepseek.com"),
    ("微信通道", "https://ilinkai.weixin.qq.com"),
    ("GitHub", "https://github.com"),
    ("GitHub raw", "https://raw.githubusercontent.com"),
    ("PyPI", "https://pypi.org/simple/"),
]


def _probe(name: str, url: str, headers: dict | None = None) -> tuple[str, str]:
    try:
        r = requests.get(url, headers=headers, timeout=10)
        return name, f"{r.status_code}"
    except requests.RequestException as e:
        return name, f"FAIL: {type(e).__name__}"


def main() -> int:
    sina_headers = {"Referer": "https://finance.sina.com.cn"}
    print("=== 连通性探测 ===")
    for name, url in PROBES:
        h = sina_headers if "sinajs" in url else None
        n, code = _probe(name, url, h)
        mark = "OK " if code.isdigit() else "BAD"
        print(f"  [{mark}] {n}: {code}")
        time.sleep(0.3)

    # akshare 东财函数实测
    print("=== akshare 实测 ===")
    try:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
        print(f"  ak.stock_zh_a_spot_em: OK, {len(df)} 行, 样例: {df['代码'].head(2).tolist()}")
    except Exception as e:  # noqa: BLE001
        print(f"  ak.stock_zh_a_spot_em: FAIL: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
