import { useEffect, useMemo, useState } from 'react'
import { loadDebate, loadOverview, loadSignals, loadStock } from './data'
import type { EquityPoint, Overview, Position, Signal, StockDetail, Verdict } from './types'

type Page = 'overview' | 'signals' | 'portfolio' | 'agents' | 'system'

const NAV: { id: Page; label: string; en: string }[] = [
  { id: 'overview', label: '总览', en: 'OVERVIEW' },
  { id: 'signals', label: '信号', en: 'SIGNALS' },
  { id: 'portfolio', label: '持仓', en: 'PORTFOLIO' },
  { id: 'agents', label: '智能体', en: 'AGENTS' },
  { id: 'system', label: '系统', en: 'SYSTEM' },
]

const ACTION: Record<string, string> = { buy: '买入', hold: '持有', sell: '卖出' }
const ACTION_CLASS: Record<string, string> = { buy: 'up', hold: 'neutral', sell: 'down' }

function pct(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return (value > 0 ? '+' : '') + (value * 100).toFixed(digits) + '%'
}
function money(value: number | null | undefined, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return '¥' + value.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}
function num(value: number | null | undefined, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return value.toFixed(digits)
}
function cls(value: number | null | undefined) {
  if (value === null || value === undefined) return 'neutral'
  return value > 0 ? 'up' : value < 0 ? 'down' : 'neutral'
}

function Badge({ action }: { action?: string }) {
  const key = action || 'hold'
  return <span className={'badge ' + (ACTION_CLASS[key] || 'neutral')}>{ACTION[key] || '—'}</span>
}

function Sparkline({ values, width = 112, height = 34 }: { values?: number[]; width?: number; height?: number }) {
  if (!values || values.length < 2) return <span className="muted">—</span>
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = max - min || 1
  const points = values.map((v, i) => {
    const x = (i / (values.length - 1)) * width
    const y = height - ((v - min) / span) * (height - 4) - 2
    return x.toFixed(1) + ',' + y.toFixed(1)
  }).join(' ')
  const last = values[values.length - 1]
  const first = values[0]
  const color = last >= first ? 'var(--green)' : 'var(--red)'
  return (
    <svg className="sparkline" width={width} height={height} viewBox={'0 0 ' + width + ' ' + height} aria-hidden="true">
      <polyline points={points} fill="none" stroke={color} strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function EquityChart({ points }: { points: EquityPoint[] }) {
  if (!points || points.length < 2) return <div className="empty">暂无净值曲线</div>
  const width = 640
  const height = 170
  const values = points.map((p) => p.total)
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = max - min || 1
  const coords = values.map((v, i) => {
    const x = (i / (values.length - 1)) * width
    const y = height - ((v - min) / span) * (height - 24) - 8
    return x.toFixed(1) + ',' + y.toFixed(1)
  })
  const line = coords.join(' ')
  const area = '0,' + height + ' ' + line + ' ' + width + ',' + height
  const last = values[values.length - 1]
  const positive = last >= values[0]
  return (
    <div className="equity-wrap">
      <svg className="equity" viewBox={'0 0 ' + width + ' ' + height} preserveAspectRatio="none" aria-label="净值曲线">
        <defs>
          <linearGradient id="equityFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={positive ? 'var(--green)' : 'var(--red)'} stopOpacity="0.25" />
            <stop offset="100%" stopColor="var(--bg)" stopOpacity="0" />
          </linearGradient>
        </defs>
        {[0, 1, 2, 3].map((i) => (
          <line key={i} x1="0" x2={width} y1={(height / 3) * i} y2={(height / 3) * i} stroke="var(--line)" strokeDasharray="3 5" />
        ))}
        <polygon points={area} fill="url(#equityFill)" />
        <polyline points={line} fill="none" stroke={positive ? 'var(--green)' : 'var(--red)'} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      <div className="equity-axis">
        <span>{points[0].date}</span>
        <span>{points[points.length - 1].date}</span>
      </div>
    </div>
  )
}

function Panel(props: { title: string; en?: string; action?: React.ReactNode; className?: string; children: React.ReactNode }) {
  return (
    <section className={'panel ' + (props.className || '')}>
      <header className="panel-head">
        <div>
          <div className="eyebrow">{props.en || 'SECTION'}</div>
          <h2>{props.title}</h2>
        </div>
        {props.action}
      </header>
      <div className="panel-body">{props.children}</div>
    </section>
  )
}

function Kpi(props: { label: string; value: string; sub?: string; tone?: 'up' | 'down' | 'neutral' }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{props.label}</div>
      <div className={'kpi-value ' + (props.tone || '')}>{props.value}</div>
      {props.sub && <div className="kpi-sub">{props.sub}</div>}
    </div>
  )
}

function DebateBlock({ verdict }: { verdict: Verdict }) {
  const roles = [
    ['金融分析师', verdict.analyst_note],
    ['研究员', verdict.researcher_note],
    ['交易员', verdict.trader_note],
    ['风控', verdict.risk_note],
  ].filter((r) => Boolean(r[1])) as [string, string][]
  return (
    <article className="debate-block">
      <header className="debate-head">
        <div className="debate-action">
          <Badge action={verdict.action} />
          <span className="debate-conviction">确信度 {num(verdict.conviction * 100, 0)}%</span>
        </div>
        <span className="muted small">{verdict.ts?.slice(0, 16).replace('T', ' ')}</span>
      </header>
      <div className="debate-summary">{verdict.reasoning}</div>
      <div className="role-grid">
        {roles.map(([label, text]) => (
          <div className="role" key={label}>
            <div className="role-label">{label}</div>
            <p>{text}</p>
          </div>
        ))}
      </div>
    </article>
  )
}

function App() {
  const [page, setPage] = useState<Page>('overview')
  const [overview, setOverview] = useState<Overview | null>(null)
  const [signals, setSignals] = useState<Signal[]>([])
  const [debate, setDebate] = useState<Record<string, Verdict>>({})
  const [selected, setSelected] = useState<string | null>(null)
  const [detail, setDetail] = useState<StockDetail | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([loadOverview(), loadSignals(), loadDebate()]).then(([ov, sig, db]) => {
      setOverview(ov)
      setSignals(sig)
      setDebate(db)
      setLoading(false)
    })
  }, [])

  useEffect(() => {
    if (!selected) { setDetail(null); return }
    let alive = true
    loadStock(selected).then((d) => { if (alive) setDetail(d) })
    return () => { alive = false }
  }, [selected])

  const nameOf = useMemo(() => {
    const map: Record<string, string> = {}
    overview?.positions.forEach((p) => { map[p.symbol] = p.name })
    signals.forEach((s) => { map[s.symbol] = s.name })
    Object.values(debate).forEach((d) => { if (d.symbol) map[d.symbol] = d.symbol })
    return map
  }, [overview, signals, debate])

  const debateList = useMemo(() => {
    const fromOverview = new Set([...(overview?.positions || []).map((p) => p.symbol), ...(overview?.top_signals || []).map((s) => s.symbol)])
    const all = Object.entries(debate).map(([symbol, v]) => ({ ...v, symbol }))
    const preferred = all.filter((v) => fromOverview.has(v.symbol || ''))
    return (preferred.length ? preferred : all).sort((a, b) => (b.conviction || 0) - (a.conviction || 0))
  }, [debate, overview])

  const openStock = (symbol: string) => setSelected(symbol)

  if (loading || !overview) {
    return (
      <div className="app-shell">
        <header className="topbar"><div className="brand">AIQ<span>·</span>QUANT</div></header>
        <main className="main"><div className="loading">正在载入终端数据…</div></main>
      </div>
    )
  }

  const p = overview.pnl
  const cycleId = overview.cycle?.cycle_id?.slice(-8) || '—'

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">AIQ<span>·</span>QUANT</div>
        <nav className="nav" aria-label="主导航">
          {NAV.map((item) => (
            <button key={item.id} className={page === item.id ? 'active' : ''} onClick={() => setPage(item.id)}>
              {item.label}<span>{item.en}</span>
            </button>
          ))}
        </nav>
        <div className="top-meta">
          <span className={'dot ' + (overview.llm_enabled ? 'ok' : 'off')} />
          <span>{overview.llm_enabled ? 'LLM 已开启' : 'LLM 关闭'}</span>
          <span className="sep" />
          <span>信号日 {overview.positions[0] ? overview.generated_at.slice(0, 10) : '—'}</span>
        </div>
      </header>

      <main className="main">
        {page === 'overview' && (
          <>
            <section className="page-head">
              <div>
                <div className="eyebrow">OVERVIEW / 01</div>
                <h1>今天该看什么</h1>
                <p>先看结论，再看证据。当前周期 <b>{cycleId}</b>，账户与信号严格 as-of。</p>
              </div>
              <div className="head-status">
                <span className="pill ok">低频已接管</span>
                <span className="muted small">账本 {overview.account.updated_at?.slice(0, 16).replace('T', ' ') || '—'}</span>
              </div>
            </section>

            <section className="kpi-grid">
              <Kpi label="总资产" value={money(overview.account.total_asset, 0)} sub={'现金 ' + money(overview.account.cash, 0)} />
              <Kpi label="今日盈亏" value={pct(p.day_pct)} sub="相对上一交易日" tone={cls(p.day_pct)} />
              <Kpi label="累计收益" value={pct(p.cum)} sub={money(p.cum_pnl, 0)} tone={cls(p.cum)} />
              <Kpi label="最大回撤" value={pct(p.max_drawdown)} sub={'仓位 ' + pct(overview.position_ratio, 1)} tone="down" />
            </section>

            <div className="grid-12">
              <Panel title="信号" en="SIGNALS / TOP" className="col-8" action={<button className="link" onClick={() => setPage('signals')}>全部信号 →</button>}>
                <div className="table-wrap">
                  <table className="table">
                    <thead><tr><th>#</th><th>标的</th><th>行业</th><th className="num">分数</th><th className="num">Beta</th><th className="num">现价</th><th>动作</th></tr></thead>
                    <tbody>
                      {overview.top_signals.slice(0, 7).map((s) => (
                        <tr key={s.symbol} onClick={() => openStock(s.symbol)}>
                          <td className="rank">{s.rank}</td>
                          <td><span className="sym">{s.name}</span><span className="code">{s.symbol}</span></td>
                          <td className="muted">{s.industry || '—'}</td>
                          <td className="num">{num(s.score * 100, 1)}</td>
                          <td className={'num ' + cls(s.beta)}>{num(s.beta, 3)}</td>
                          <td className="num">{num(s.price)}</td>
                          <td><Badge action={s.candidate ? 'buy' : 'hold'} /></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>

              <Panel title="智能体" en="AGENTS / LATEST" className="col-4" action={<button className="link" onClick={() => setPage('agents')}>辩论记录 →</button>}>
                <div className="agent-list">
                  {debateList.slice(0, 4).map((v) => (
                    <button className="agent-row" key={v.symbol} onClick={() => v.symbol && openStock(v.symbol)}>
                      <div className="agent-row-top">
                        <span className="sym">{nameOf[v.symbol || ''] || v.symbol}</span>
                        <Badge action={v.action} />
                      </div>
                      <div className="agent-meta">
                        <span className="code">{v.symbol}</span>
                        <span>确信度 {num(v.conviction * 100, 0)}%</span>
                      </div>
                      <p>{v.reasoning?.slice(0, 90)}…</p>
                    </button>
                  ))}
                </div>
              </Panel>

              <Panel title="持仓" en="BOOK / POSITIONS" className="col-8" action={<button className="link" onClick={() => setPage('portfolio')}>账本 →</button>}>
                <div className="position-list">
                  {overview.positions.map((p) => (
                    <button className="position-row" key={p.symbol} onClick={() => openStock(p.symbol)}>
                      <div className="pos-id"><span className="sym">{p.name}</span><span className="code">{p.symbol} · {p.industry}</span></div>
                      <Sparkline values={p.spark} />
                      <div className="pos-num"><b className={cls(p.pnl)}>{money(p.pnl, 0)}</b><span className={cls(p.pnl_pct)}>{pct(p.pnl_pct)}</span></div>
                      <div className="pos-weight">{pct(p.weight, 1)}</div>
                    </button>
                  ))}
                </div>
              </Panel>

              <Panel title="净值" en="EQUITY / LEDGER" className="col-4">
                <EquityChart points={overview.equity} />
              </Panel>
            </div>
          </>
        )}

        {page === 'signals' && (
          <>
            <section className="page-head"><div><div className="eyebrow">SIGNALS / 02</div><h1>信号与理由</h1><p>按模型分数排序，点击任意行查看 K 线与智能体辩论。</p></div><span className="pill">{signals.length} 只</span></section>
            <Panel title="低频候选" en="LOWFREQ / RANKED">
              <div className="table-wrap"><table className="table">
                <thead><tr><th>#</th><th>标的</th><th>行业</th><th className="num">分数</th><th className="num">Beta</th><th className="num">现价</th><th>动作</th><th>理由</th></tr></thead>
                <tbody>{signals.map((s) => (
                  <tr key={s.symbol} onClick={() => openStock(s.symbol)}>
                    <td className="rank">{s.rank}</td><td><span className="sym">{s.name}</span><span className="code">{s.symbol}</span></td>
                    <td className="muted">{s.industry || '—'}</td><td className="num">{num((s.score || 0) * 100, 1)}</td>
                    <td className={'num ' + cls(s.beta)}>{num(s.beta, 3)}</td><td className="num">{num(s.price)}</td>
                    <td><Badge action={s.candidate ? 'buy' : 'hold'} /></td><td className="muted small">{s.reasons || '—'}</td>
                  </tr>
                ))}</tbody>
              </table></div>
            </Panel>
          </>
        )}

        {page === 'portfolio' && (
          <>
            <section className="page-head"><div><div className="eyebrow">PORTFOLIO / 03</div><h1>账户与持仓</h1><p>独立账本、风险线与成交；所有数字只读。</p></div><span className="pill">仓位 {pct(overview.position_ratio, 1)}</span></section>
            <div className="kpi-grid"><Kpi label="总资产" value={money(overview.account.total_asset, 0)} /><Kpi label="持仓市值" value={money(overview.account.market_value, 0)} /><Kpi label="现金" value={money(overview.account.cash, 0)} /><Kpi label="累计收益" value={pct(p.cum)} tone={cls(p.cum)} /></div>
            <div className="card-grid">{overview.positions.map((p) => (
              <button className="pos-card" key={p.symbol} onClick={() => openStock(p.symbol)}>
                <div className="pos-card-top"><div><div className="code">{p.symbol} · {p.industry}</div><h3>{p.name}</h3></div><Badge action="hold" /></div>
                <div className="pos-card-price">{num(p.price)}<span className={cls(p.pnl_pct)}>{pct(p.pnl_pct)}</span></div>
                <Sparkline values={p.spark} width={240} height={44} />
                <div className="pos-card-foot"><span>成本 {num(p.avg_cost)}</span><span>市值 {money(p.price * p.qty, 0)}</span><span>权重 {pct(p.weight, 1)}</span></div>
              </button>
            ))}</div>
            <Panel title="净值曲线" en="EQUITY / CURVE"><EquityChart points={overview.equity} /></Panel>
          </>
        )}

        {page === 'agents' && (
          <>
            <section className="page-head"><div><div className="eyebrow">AGENTS / 04</div><h1>智能体辩论</h1><p>DeepSeek 五角色：分析师 → 研究员 → 交易员 → 风控 → 组合经理。LLM 不接触 ML 分。</p></div><span className="pill ok">LLM 已开启</span></section>
            <div className="debate-list">{debateList.map((v) => (
              <div key={v.symbol} className="debate-card">
                <div className="debate-stock"><span className="sym">{nameOf[v.symbol || ''] || v.symbol}</span><span className="code">{v.symbol} · {v.ts?.slice(0, 10)}</span></div>
                <DebateBlock verdict={v} />
              </div>
            ))}</div>
          </>
        )}

        {page === 'system' && (
          <>
            <section className="page-head"><div><div className="eyebrow">SYSTEM / 05</div><h1>系统状态</h1><p>调度、数据新鲜度、LLM 与模型版本。</p></div><span className="pill">{overview.llm_enabled ? 'LLM ON' : 'LLM OFF'}</span></section>
            <div className="kpi-grid"><Kpi label="账户" value="低频已接管" sub={overview.account.updated_at?.slice(0, 16).replace('T', ' ')} /><Kpi label="信号周期" value={cycleId} sub={overview.cycle?.n ? overview.cycle.n + ' 只短名单' : ''} /><Kpi label="LLM" value={overview.llm_enabled ? '已开启' : '关闭'} sub="DeepSeek 五角色" /><Kpi label="数据" value={overview.generated_at.slice(0, 10)} sub="as-of 快照" /></div>
            <Panel title="运行说明" en="NOTES"><div className="notes">
              <p>当前终端只读展示：信号、持仓、智能体裁定均来自生产库，不触发下单。</p>
              <p>LLM 辩论与 ML 分结构隔离：智能体只看新闻、基本面、事件与价格，不读取模型分数。</p>
              <p>数据新鲜度以页面顶部信号日为准；若行情源异常，界面会保留上一有效快照并标注。</p>
            </div></Panel>
          </>
        )}
      </main>

      {selected && (
        <div className="drawer-layer" onClick={() => setSelected(null)}>
          <aside className="drawer" onClick={(e) => e.stopPropagation()}>
            <header className="drawer-head">
              <div>
                <div className="eyebrow">STOCK / DETAIL</div>
                <h2>{detail?.name || nameOf[selected] || selected}</h2>
                <div className="code">{selected} · {detail?.industry || '—'}</div>
              </div>
              <button className="icon-btn" onClick={() => setSelected(null)} aria-label="关闭">×</button>
            </header>
            <div className="drawer-price">{detail?.price ? num(detail.price) : '—'}<span className={cls(detail?.change_pct)}>{pct(detail?.change_pct ? detail.change_pct / 100 : null)}</span></div>
            {detail?.bars && detail.bars.length > 1 && (
              <div className="drawer-spark"><Sparkline values={detail.bars.map((b) => b.close)} width={420} height={64} /></div>
            )}
            <div className="drawer-section-title">智能体辩论</div>
            {(detail?.verdicts?.[0] || debate[selected]) ? <DebateBlock verdict={(detail?.verdicts?.[0] || debate[selected]) as Verdict} /> : <div className="empty">该标的暂无智能体裁定</div>}
          </aside>
        </div>
      )}
    </div>
  )
}

export default App
