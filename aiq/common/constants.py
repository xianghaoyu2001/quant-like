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
}

BOARD_NAMES = {
    "688": "科创板", "689": "科创板",
    "300": "创业板", "301": "创业板",
    "600": "沪主板", "601": "沪主板", "603": "沪主板", "605": "沪主板",
    "000": "深主板", "001": "深主板", "002": "深主板", "003": "深主板",
}


def price_limit_ratio(symbol: str, is_st: bool = False) -> float:
    """按代码前缀返回涨跌停幅度；主板 ST 5%（创业板/科创板 ST 仍 20%）。

    未知前缀按主板 10%。is_st 来自 instrument 表的静态标记（历史 ST 变动
    不可得的近似）——总比一律按 10% 推导错误参考价好。
    """
    prefix = str(symbol)[:3]
    if prefix in ("688", "689", "300", "301", "302"):
        return 0.20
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
