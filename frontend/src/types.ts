export type Verdict = {
  ts: string;
  symbol?: string;
  action: string;
  conviction: number;
  reasoning: string;
  analyst_note?: string;
  researcher_note?: string;
  trader_note?: string;
  risk_note?: string;
  cycle_id?: string;
};

export type Position = {
  symbol: string;
  name: string;
  industry?: string;
  qty: number;
  avg_cost: number;
  price: number;
  pnl: number;
  pnl_pct: number;
  weight: number;
  days_held?: number;
  spark?: number[];
};

export type Signal = {
  rank: number;
  symbol: string;
  name: string;
  industry?: string;
  score: number;
  ml_score?: number;
  price: number;
  beta?: number;
  action?: string;
  candidate?: boolean;
  held?: boolean;
  reasons?: string;
};

export type EquityPoint = { date: string; total: number; cash?: number; market_value?: number };

export type Overview = {
  generated_at: string;
  account: { cash: number; market_value: number; total_asset: number; updated_at?: string };
  pnl: { day_pct?: number; cum?: number; cum_pnl?: number; max_drawdown?: number };
  position_ratio: number;
  cash_ratio: number;
  positions: Position[];
  equity: EquityPoint[];
  top_signals: Signal[];
  cycle?: { cycle_id?: string; n?: number; candidates?: number; ts?: string };
  llm_enabled?: boolean;
};

export type StockDetail = {
  symbol: string;
  name: string;
  industry?: string;
  price?: number;
  change_pct?: number;
  bars?: { trade_date: string; close: number; open?: number; high?: number; low?: number }[];
  verdicts?: Verdict[];
};
