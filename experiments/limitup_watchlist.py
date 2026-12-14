# -*- coding: utf-8 -*-
"""Generate 20%-board limit-up watchlist for the next session (paper only)."""
import sqlite3, pandas as pd, os
DB=os.environ.get('AIQ_DB', r'E:\aiq-portable\data\aiq.db')
c=sqlite3.connect(DB,timeout=30)
d=pd.read_sql_query("select max(trade_date) d from daily_bar where data_version='v1'",c).d[0]
pool=pd.read_sql_query("select * from limit_up_pool where trade_date=?",c,params=(d,))
inst=pd.read_sql_query("select symbol,name from instrument",c); c.close()
pool=pool.merge(inst,on='symbol',how='left')
pool['board']=pool.symbol.map(lambda s:20 if s.startswith(('300','301','688','689')) else (30 if s.startswith(('920','8','4')) else 10))
x=pool[(pool.board==20)&(pool.is_zt==1)].copy()
x['first_min']=x.first_limit_time.map(lambda s:int(str(s).zfill(6)[:2])*60+int(str(s).zfill(6)[2:4]))
x=x.sort_values('first_min')
print('trade_date',d,'20% board limit-up',len(x))
print(x[['symbol','name','latest_price','turnover_rate','first_limit_time','open_times','limit_stat','flow_amt']].to_string(index=False))
out=os.path.join(r'E:\西西弗斯\lab\out', 'limitup_watchlist_'+d.replace('-','')+'.csv')
x[['symbol','name','latest_price','turnover_rate','first_limit_time','open_times','limit_stat','flow_amt']].to_csv(out,index=False,encoding='utf-8-sig')
print('saved',out)
