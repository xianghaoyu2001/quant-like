# -*- coding: utf-8 -*-
"""股东增持 paper 信号：按 docs/HOLDER_PREREG_20261215.md 冻结规则生成。
用法：
  python experiments/holder_paper.py --date 2026-12-14 --recent <parquet>
不自动下单；只输出 paper 信号与 20k/1M 可买性。
"""
import argparse, json, os, sqlite3
import pandas as pd
import numpy as np

def load_recent(path):
    d = pd.read_parquet(path)
    d['symbol'] = d.SECURITY_CODE.astype(str).str.zfill(6)
    d['name'] = d.SECURITY_NAME
    d['announce_date'] = pd.to_datetime(d.CHANGE_DATE).dt.strftime('%Y-%m-%d')
    d['direction'] = np.where(d.CHANGE_SHARES > 0, '增持', np.where(d.CHANGE_SHARES < 0, '减持', '其他'))
    d['shares'] = d.CHANGE_SHARES.abs().astype(float)
    d['ratio'] = d.CHANGE_RATIO.astype(float).abs()
    d['price'] = d.AVERAGE_PRICE.astype(float)
    d['holder'] = d.PERSON_NAME; d['reason'] = d.CHANGE_REASON
    return d[['symbol','name','announce_date','direction','holder','shares','ratio','price','reason']]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', default=None)
    ap.add_argument('--recent', default=os.path.join(os.path.dirname(__file__), '..', 'data', 'shareholder_recent.parquet'))
    ap.add_argument('--db', default=os.environ.get('AIQ_DB', r'E:\aiq-portable\data\aiq.db'))
    a = ap.parse_args()
    con = sqlite3.connect(a.db, timeout=60)
    inst = pd.read_sql_query('select symbol,name,is_st from instrument', con)
    con.close()
    ev = load_recent(a.recent)
    if a.date: ev = ev[ev.announce_date == a.date]
    ev = ev[ev.direction == '增持']
    ev = ev.merge(inst[['symbol','name','is_st']], on='symbol', how='left', suffixes=('', '_inst'))
    ev['name'] = ev['name'].fillna(ev['name_inst'])
    ev['is_st'] = ev.name.fillna('').str.contains('ST') | (ev.is_st.fillna(0) == 1)
    ev = ev[~ev.is_st]
    g = ev.groupby(['symbol','name','announce_date'], as_index=False).agg(ratio=('ratio','sum'), shares=('shares','sum'), n=('holder','nunique'), price=('price','mean'))
    g = g[g.ratio >= 0.02].sort_values('ratio', ascending=False).head(3)
    out = []
    for _, r in g.iterrows():
        lot_cost = r.price * 100
        out.append({'symbol': r.symbol, 'name': r['name'], 'income': round(r.ratio*100,2),
                    'holders': int(r.n), 'price_ref': round(r.price,2), 'lot_cost': round(lot_cost,0),
                    '20k_target': round(20000/5,0), '20k_buyable': bool(lot_cost <= 20000/5),
                    '1m_target': round(1000000/20,0), '1m_buyable': bool(lot_cost <= 1000000/20)})
    print(json.dumps({'date': a.date, 'n_signals': len(out), 'signals': out}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
