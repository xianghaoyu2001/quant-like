# -*- coding: utf-8 -*-
"""盘口（5 档买卖）采集与特征——盘中选股的新增数据源（2026-10-30）。

数据源（原始接口，需 Referer）：
- 新浪：https://hq.sinajs.cn/list=sh600036,sz000001
  字段：name,open,prev_close,price,high,low,bid1,ask1,volume(股),amount,
        bid1_vol,bid1_px,...,bid5_vol,bid5_px,  ask1_vol,ask1_px,...,ask5_vol,ask5_px,
        date,time,status
- 腾讯：https://qt.gtimg.cn/q=sh600036
  字段（~分隔）：…,price,prev_close,open,volume_hand,…,bid1px,bid1vol(手),...
"""
from __future__ import annotations

import re
import time
from typing import Iterable

import pandas as pd
import requests

_SINA_URL = "https://hq.sinajs.cn/list={codes}"
_HEADERS = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}
_RE = re.compile(r'var hq_str_(?P<code>[a-z]{2}\d{6})="(?P<body>[^"]*)"')


def _code(symbol: str) -> str:
    s = str(symbol).zfill(6)
    return ("sh" if s.startswith("6") else "sz") + s


def parse_sina_orderbook(body: str, symbol: str) -> dict | None:
    """解析新浪单只股票原始字段 → 盘口 dict（价格无效时返回 None）。"""
    f = body.split(",")
    if len(f) < 32:
        return None
    try:
        price = float(f[3])
        if price <= 0:
            return None
        out = {
            "symbol": str(symbol).zfill(6),
            "name": f[0],
            "price": price,
            "open": float(f[1] or 0),
            "prev_close": float(f[2] or 0),
            "high": float(f[4] or 0),
            "low": float(f[5] or 0),
            "volume": float(f[8] or 0),      # 股
            "amount": float(f[9] or 0),      # 元
        }
        # 新浪字段顺序：… amount, **bid1_vol, bid1_px, bid2_vol, bid2_px, …**
        for i in range(5):
            out[f"bid{i+1}_vol"] = float(f[10 + 2 * i] or 0)
            out[f"bid{i+1}_px"] = float(f[11 + 2 * i] or 0)
            out[f"ask{i+1}_vol"] = float(f[20 + 2 * i] or 0)
            out[f"ask{i+1}_px"] = float(f[21 + 2 * i] or 0)
        return out
    except (ValueError, IndexError):
        return None


def fetch_orderbook(symbols: Iterable[str], batch: int = 120,
                    timeout: float = 8.0) -> pd.DataFrame:
    """抓取 5 档盘口（新浪，分批）。返回 DataFrame，附带盘口特征。"""
    syms = [str(s).zfill(6) for s in symbols]
    rows: list[dict] = []
    for i in range(0, len(syms), batch):
        chunk = syms[i:i + batch]
        codes = ",".join(_code(s) for s in chunk)
        try:
            r = requests.get(_SINA_URL.format(codes=codes), headers=_HEADERS, timeout=timeout)
            r.encoding = "gbk"
            for m in _RE.finditer(r.text):
                sym = m.group("code")[2:]
                rec = parse_sina_orderbook(m.group("body"), sym)
                if rec is not None:
                    rows.append(rec)
        except Exception:  # noqa: BLE001
            continue
        if i + batch < len(syms):
            time.sleep(0.05)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return add_orderbook_features(df)


def add_orderbook_features(df: pd.DataFrame) -> pd.DataFrame:
    """由 5 档盘口生成特征：价差、5 档不平衡、深度、微价格偏离。"""
    out = df.copy()
    eps = 1e-12
    bid_sum = sum(out[f"bid{i}_vol"] for i in range(1, 6))
    ask_sum = sum(out[f"ask{i}_vol"] for i in range(1, 6))
    out["ob_imbalance5"] = (bid_sum - ask_sum) / (bid_sum + ask_sum + eps)
    out["ob_bid_ask_spread"] = (out["ask1_px"] - out["bid1_px"]) / ((out["ask1_px"] + out["bid1_px"]) / 2 + eps)
    out["ob_depth"] = bid_sum + ask_sum
    out["ob_depth_ratio"] = (bid_sum + 1.0) / (ask_sum + 1.0)
    out["ob_microprice"] = (out["bid1_px"] * out["ask1_vol"] + out["ask1_px"] * out["bid1_vol"]) / (
        out["bid1_vol"] + out["ask1_vol"] + eps)
    out["ob_micro_dev"] = out["ob_microprice"] / (out["price"] + eps) - 1.0
    return out


def merge_orderbook_features(features: pd.DataFrame, orderbook: pd.DataFrame) -> pd.DataFrame:
    """把盘口特征并入股票特征帧（按 symbol）。"""
    if orderbook is None or orderbook.empty:
        return features
    cols = ["symbol", "ob_imbalance5", "ob_bid_ask_spread", "ob_depth",
            "ob_depth_ratio", "ob_micro_dev", "price"]
    add = orderbook[[c for c in cols if c in orderbook.columns]].copy()
    add["symbol"] = add["symbol"].astype(str).str.zfill(6)
    add = add.rename(columns={"price": "f_ob_price"})
    feats = features.copy()
    feats["symbol"] = feats["symbol"].astype(str).str.zfill(6)
    return feats.merge(add, on="symbol", how="left")
