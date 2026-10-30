"""盘口采集/特征回归测试（2026-10-30）。"""
import pandas as pd
from aiq.data.orderbook import parse_sina_orderbook, add_orderbook_features

SAMPLE = (
    "招商银行,43.290,42.940,43.350,43.360,42.800,43.350,43.360,65082031,"
    "2807515972.000,52200,43.350,41600,43.340,7500,43.330,2100,43.320,"
    "1200,43.310,184000,43.360,126925,43.370,256270,43.380,285200,43.390,"
    "209100,43.400,2026-10-30,13:50:51,00,"
)


def test_parse_sina_orderbook():
    r = parse_sina_orderbook(SAMPLE, '600036')
    assert r is not None
    assert r['symbol'] == '600036'
    assert abs(r['bid1_px'] - 43.35) < 1e-6 and abs(r['bid1_vol'] - 52200) < 1e-6
    assert abs(r['ask1_px'] - 43.36) < 1e-6 and abs(r['ask5_px'] - 43.40) < 1e-6


def test_orderbook_features():
    r = parse_sina_orderbook(SAMPLE, '600036')
    df = add_orderbook_features(pd.DataFrame([r]))
    row = df.iloc[0]
    assert -1.0 <= row['ob_imbalance5'] <= 1.0
    assert row['ob_bid_ask_spread'] > 0
    assert row['ob_depth'] > 0
