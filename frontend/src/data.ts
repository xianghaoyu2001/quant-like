import type { Overview, Signal, StockDetail, Verdict } from './types';

const MOCK_DEBATE: Record<string, Verdict> = {
  '601318': {
    ts: '2026-12-09T12:00:01+08:00',
    symbol: '601318',
    action: 'hold',
    conviction: 0.6,
    reasoning:
      '公告与新闻无实质利空，但基本面缺乏真实、明确的支撑：三季度营收同比 -12.58%，ROE 仅 9.4%，属营收承压、盈利弱修复；PE/PB、净利润同比、股息率等关键指标缺失，无法验证估值安全边际。近 60 日 +6.5% 更多是市场对业绩压力的消化与估值修复博弈，推断性而非可验证逻辑；55 元支撑仅为技术判断，尚未放量站稳。新闻均为 35 天以上旧公告，无新增催化。按从严买入标准，基本面与行业逻辑支撑不足，不构成 buy；亦无重大利空，不构成 sell。故持有观察，不追高，待放量站稳 55 元或出现明确基本面改善/新增催化再评估；若放量跌破 55 元则减仓。',
    analyst_note:
      '核心观点：中国平安当前处于“营收承压、盈利弱修复”阶段，三季度营收同比 -12.6%、ROE 9.4%，基本面尚未给出强反转信号；但近 60 日股价 +6.5%，说明市场已部分消化业绩压力并博弈估值修复。技术面 55 元附近是短期关键支撑，若放量站稳可延续修复，否则更可能维持区间震荡，操作上宜持有观察、不追高。',
    researcher_note:
      '事实要点：三季度营收同比 -12.58%、ROE 9.4% 与分析师表述基本一致；最新收盘 55.9、近 60 日 +6.5% 亦吻合；但 PE、PB、净利润同比、股息率等关键估值/盈利指标缺失，且新闻均为 35 天前公告，暂无新增催化。关键风险：营收负增长与 ROE 偏低显示基本面修复尚不牢固，“市场已消化并博弈估值修复”属推断而非事实；55 元支撑仅为技术判断，需放量验证，否则区间震荡风险较高。',
    trader_note:
      '交易立场：观望（持有观察，不追高）。公告/新闻无实质利空，但营收同比 -12.6%、ROE 9.4% 显示基本面仍是弱修复，真实支撑不足；55.9 元近 55 元关键支撑，待放量站稳或新增催化再考虑加仓，若放量跌破 55 元则减仓。',
    risk_note:
      '风险等级：中。近 60 日 +6.5% 属估值修复反弹，非趋势反转；55 元支撑未经放量确认，跌破则回撤风险上升。营收同比负增长、ROE 偏低，基本面支撑不足；关键估值/盈利指标缺失，影响判断可靠性。单票仓位建议不超过 8%，跌破 55 元减仓，避免追高。',
  },
};

const MOCK_OVERVIEW: Overview = {
  generated_at: '2026-12-09T12:00:00+08:00',
  account: { cash: 1572, market_value: 25645, total_asset: 27217 },
  pnl: { day_pct: 0, cum: 0.0104, cum_pnl: 280.8, max_drawdown: -0.0885 },
  position_ratio: 0.942,
  cash_ratio: 0.058,
  cycle: { cycle_id: 'lf516_20261130_093203', n: 90, candidates: 1 },
  positions: [
    { symbol: '603936', name: '博敏电子', industry: '电子', qty: 900, avg_cost: 11.93, price: 12.81, pnl: 790.3, pnl_pct: 0.0736, weight: 0.45, days_held: 15, spark: [14, 12.9, 12.3, 12.7, 12, 12.8, 12.9, 12.3, 12.6, 13, 13.6, 14, 13, 12, 11.8, 11.9, 11.7, 11.4, 12, 11.8, 11, 11.5, 12.6, 13.5, 13.5, 14.1, 13.9, 13, 12.3, 12.8] },
    { symbol: '600857', name: '宁波中百', industry: '百货', qty: 700, avg_cost: 12.88, price: 12.73, pnl: -107, pnl_pct: -0.0119, weight: 0.35, days_held: 15, spark: [14.8, 14.1, 13.4, 13.8, 13, 13.4, 13.8, 13.2, 13.1, 13.6, 13.6, 15, 16.3, 14.7, 13.2, 13.3, 12.8, 11.6, 12.5, 12.6, 12.4, 12.2, 12.8, 13.4, 13.5, 13.3, 13, 12.2, 12, 12.7] },
    { symbol: '600116', name: '三峡水利', industry: '电力', qty: 300, avg_cost: 5.61, price: 5.6, pnl: -1.7, pnl_pct: -0.001, weight: 0.065, days_held: 9, spark: [5.7, 5.76, 5.73, 5.8, 5.92, 6.03, 5.96, 6.03, 5.99, 5.92, 5.87, 5.82, 5.79, 5.81, 5.85, 5.8, 5.78, 5.69, 5.61, 5.53, 5.5, 5.5, 5.61, 5.57, 5.7, 5.62, 5.6, 5.51, 5.53, 5.6] },
    { symbol: '601186', name: '中国铁建', industry: '基建市政工程', qty: 300, avg_cost: 5.8, price: 5.76, pnl: -10.7, pnl_pct: -0.0062, weight: 0.067, days_held: 9, spark: [6.1, 6.09, 6.08, 5.86, 5.97, 6.04, 6, 5.99, 5.98, 5.94, 5.88, 5.9, 5.85, 5.88, 5.89, 5.9, 5.88, 5.86, 5.79, 5.74, 5.7, 5.68, 5.78, 5.77, 5.79, 5.72, 5.71, 5.67, 5.73, 5.76] },
    { symbol: '601800', name: '中国交建', industry: '基建市政工程', qty: 300, avg_cost: 5.91, price: 5.99, pnl: 25.2, pnl_pct: 0.0142, weight: 0.07, days_held: 9, spark: [6.16, 6.12, 6.17, 6.15, 6.3, 6.27, 6.22, 6.2, 6.25, 6.13, 6.06, 6.07, 5.95, 6.02, 6.02, 6.02, 6.01, 5.98, 5.9, 5.84, 5.84, 5.8, 5.9, 5.9, 5.95, 5.87, 5.83, 5.72, 5.87, 5.99] },
  ],
  equity: Array.from({ length: 8 }, (_, i) => ({ date: ['11-19', '11-20', '11-23', '11-24', '11-25', '11-27', '11-30', '12-08'][i], total: [26936, 27010, 27090, 27200, 27280, 27100, 28283, 27217][i] })),
  top_signals: [
    { rank: 1, symbol: '601318', name: '中国平安', industry: '保险Ⅱ', score: 0.0491, price: 55.01, beta: -0.038, action: 'candidate', candidate: true, reasons: '中证全指 Beta -0.038' },
    { rank: 2, symbol: '600116', name: '三峡水利', industry: '电力', score: 0.047, price: 5.61, beta: 0.018, action: 'candidate', candidate: true, reasons: '中证全指 Beta +0.018' },
    { rank: 3, symbol: '601186', name: '中国铁建', industry: '基建市政工程', score: 0.0457, price: 5.78, beta: 0.021, action: 'candidate', candidate: true, reasons: '中证全指 Beta +0.021' },
    { rank: 4, symbol: '601800', name: '中国交建', industry: '基建市政工程', score: 0.0445, price: 5.9, beta: 0.026, action: 'candidate', candidate: true, reasons: '中证全指 Beta +0.026' },
    { rank: 5, symbol: '600905', name: '三峡能源', industry: '风力发电', score: 0.0432, price: 3.15, beta: 0.024, action: 'candidate', candidate: true, reasons: '中证全指 Beta +0.024' },
  ],
  llm_enabled: true,
};

async function json<T>(url: string): Promise<T | null> {
  try {
    const res = await fetch(url, { cache: 'no-store' });
    if (!res.ok) return null;
    return (await res.json()) as T;
  } catch {
    return null;
  }
}

export async function loadOverview(): Promise<Overview> {
  const live = await json<Overview>('/api/overview?profile=main');
  return live ?? MOCK_OVERVIEW;
}

export async function loadDebate(): Promise<Record<string, Verdict>> {
  const live = await json<Record<string, Verdict>>('/static/agent_debate.json');
  return live ?? MOCK_DEBATE;
}

export async function loadSignals(): Promise<Signal[]> {
  const live = await json<{ rows?: Signal[] }>('/api/signals?profile=main&limit=50');
  return live?.rows ?? MOCK_OVERVIEW.top_signals;
}

export async function loadStock(symbol: string): Promise<StockDetail | null> {
  return json<StockDetail>('/api/stock?symbol=' + encodeURIComponent(symbol));
}

export const mockDebate = MOCK_DEBATE;
