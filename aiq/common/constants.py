"""A 股交易规则常量。"""

# 板块前缀 → 涨跌停幅度
PRICE_LIMIT_BOARDS = {
    "688": 0.20,  # 科创板
    "689": 0.20,
    "300": 0.20,  # 创业板
    "301": 0.20,
    "600": 0.10,  # 沪主板
    "601": 0.10,
    "603": 0.10,
    "605": 0.10,
    "000": 0.10,  # 深主板
    "001": 0.10,
    "002": 0.10,
    "003": 0.10,
    # 北交所（2021-11 开市）：涨跌幅 30%。430xxx 为原精选层平移代码，
    # 83x/87x 为老三板转板代码，920xxx 为 2024 起的新号段（三者并存）。
    # ST 不额外下调（北交所无 ST 差异化涨跌幅），故在 is_st 分支之前返回。
    "430": 0.30,
    "920": 0.30,
    **{f"83{i}": 0.30 for i in range(10)},
    **{f"87{i}": 0.30 for i in range(10)},
}

BOARD_NAMES = {
    "688": "科创板", "689": "科创板",
    "300": "创业板", "301": "创业板",
    "600": "沪主板", "601": "沪主板", "603": "沪主板", "605": "沪主板",
    "000": "深主板", "001": "深主板", "002": "深主板", "003": "深主板",
    "430": "北交所", "920": "北交所",
    **{f"83{i}": "北交所" for i in range(10)},
    **{f"87{i}": "北交所" for i in range(10)},
}

# 北交所判定（30% 档，且 ST 不降档）——与 PRICE_LIMIT_BOARDS 保持同一口径
_BSE_PREFIX3 = frozenset({"430", "920"}) | frozenset(
    f"83{i}" for i in range(10)) | frozenset(f"87{i}" for i in range(10))


def is_bse_market(symbol: str) -> bool:
    """北交所股票（430xxx / 83xxxx / 87xxxx / 920xxx）。"""
    return str(symbol)[:3] in _BSE_PREFIX3


def price_limit_ratio(symbol: str, is_st: bool = False) -> float:
    """按代码前缀返回涨跌停幅度；主板 ST 5%（创业板/科创板 ST 仍 20%）。

    档位优先级（**顺序即规则**）：
      1. 科创板/创业板（含 ST）20%——这两板 ST 不下调
      2. 北交所（含 ST）30%——北交所无 ST 差异化涨跌幅
      3. 主板 ST 5%
      4. 其余按 PRICE_LIMIT_BOARDS，未知前缀兜底 10%

    P（2026-10-23 修复 A 审计 P0-1）：原实现完全没有北交所档位 —— 920/83x/87x/430
    一律落到兜底 10%，导致北交所 25.7 万行涨跌停参考价按 1/3 幅度落库
    （生产库实测：920 板块 255,484/256,861 行 ratio≈10%）。北交所真实规则是
    ±30%，错档会让回测/撮合的"一字板不可成交"判定对 331 只股票全错。

    is_st 来自 instrument 表的静态标记（历史 ST 变动不可得的近似）——总比一律
    按 10% 推导错误参考价好；推导结果还会经 bracket 自校验（incremental.
    _normalize_bars），被证伪的参考价不会落库。
    """
    prefix = str(symbol)[:3]
    if prefix in ("688", "689", "300", "301", "302"):
        return 0.20
    if prefix in _BSE_PREFIX3:
        return 0.30
    if is_st:
        return 0.05
    return PRICE_LIMIT_BOARDS.get(prefix, 0.10)


def is_star_market(symbol: str) -> bool:
    return symbol.startswith(("688", "689"))


def lot_size(symbol: str) -> int:
    """买入最小数量：科创板 200 股起步、其后可 1 股递增；其余 100 股整数倍。"""
    if is_star_market(symbol):
        return 200
    return 100


def lot_increment(symbol: str) -> int:
    """买入递增单位。"""
    if is_star_market(symbol):
        return 1
    return 100


# 交易时段（北京时间）
MORNING_OPEN = "09:30"
MORNING_CLOSE = "11:30"
AFTERNOON_OPEN = "13:00"
AFTERNOON_CLOSE = "15:00"


def is_trading_time(dt) -> bool:
    """判断给定时刻（北京时间）是否处于连续竞价时段。"""
    t = dt.strftime("%H:%M")
    return (MORNING_OPEN <= t <= MORNING_CLOSE) or (AFTERNOON_OPEN <= t <= AFTERNOON_CLOSE)
