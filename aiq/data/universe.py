"""股票池构建：板块过滤 + 停牌/ST 排除 + 市值价格过滤。"""

from __future__ import annotations

import pandas as pd


def build_universe(spot: pd.DataFrame, cfg: dict) -> list[str]:
    """从实时快照构建目标股票池（按代码前缀 + 过滤条件）。"""
    boards = [str(b) for b in cfg["universe"]["boards"]]
    include_main = cfg["universe"]["include_main_board"]
    exclude_st = cfg["universe"]["exclude_st"]
    min_cap = float(cfg["universe"].get("min_market_cap", 0) or 0)
    min_price = float(cfg["universe"].get("min_price", 0) or 0)
    max_price = float(cfg["universe"].get("max_price", 1e9) or 1e9)

    if spot.empty or "symbol" not in spot.columns:
        return []

    df = spot.copy()
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    prefixes = list(boards)
    if include_main:
        prefixes += ["600", "601", "603", "605", "000", "001", "002", "003"]
    df = df[df["symbol"].str[:3].isin(prefixes)]

    if exclude_st and "name" in df.columns:
        df = df[~df["name"].astype(str).str.contains("ST|退", na=False)]

    # 停牌/无效价排除
    if "price" in df.columns:
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df = df[df["price"].notna() & (df["price"] > 0)]
        df = df[(df["price"] >= min_price) & (df["price"] <= max_price)]

    if "market_cap" in df.columns and min_cap > 0:
        cap = pd.to_numeric(df["market_cap"], errors="coerce")
        # 数据源无市值列（如新浪降级）时跳过该过滤，避免股票池被清空（codex 审查 P2-10）
        if cap.notna().any():
            df = df[cap.notna() & (cap >= min_cap)]

    return sorted(df["symbol"].unique().tolist())
