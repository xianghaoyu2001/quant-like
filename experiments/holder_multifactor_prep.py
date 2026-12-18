# -*- coding: utf-8 -*-
import sqlite3,pandas as pd,numpy as np,time
t0=time.time(); DB=r'E:\aiq-portable\data\aiq.db'; c=sqlite3.connect(DB,timeout=120)
# events
sh=pd.read_sql_query("select symbol,announce_date,shares,ratio from shareholder_action where announce_date>='2020-01-01' and direction='增持'",c)
inst=pd.read_sql_query("select symbol,name,is_st from instrument",c)
# price bars
b=pd.read_sql_query("select symbol,trade_date,open,close,limit_up from daily_bar where trade_date>='2019-01-01' and data_version='v1'",c)
print('events/bars loaded',round(time.time()-t0,1),flush=True)
sh=sh.groupby(['symbol','announce_date'],as_index=False).agg(shares=('shares','sum'),ratio=('ratio','sum')); sh=sh.merge(inst,on='symbol',how='left'); sh['is_st']=(sh.name.fillna('').str.contains('ST'))|(sh.is_st.fillna(0)==1); sh=sh[~sh.is_st]
b['trade_date']=pd.to_datetime(b['trade_date']); b=b.sort_values(['symbol','trade_date']); g=b.groupby('symbol',sort=False)
b['next_open']=g['open'].shift(-1); b['next_limit_up']=g['limit_up'].shift(-1); b['ret20']=g['close'].pct_change(20); b['vol20']=g['close'].pct_change().groupby(b.symbol).transform(lambda s:s.rolling(20).std())
dates=pd.DatetimeIndex(sorted(b.trade_date.unique())); dmap={d:i for i,d in enumerate(dates)}
O=b.pivot(index='trade_date',columns='symbol',values='open'); C=b.pivot(index='trade_date',columns='symbol',values='close'); NO=b.pivot(index='trade_date',columns='symbol',values='next_open'); NL=b.pivot(index='trade_date',columns='symbol',values='next_limit_up')
sh['announce_date']=pd.to_datetime(sh['announce_date']); sh['i']=np.searchsorted(dates,sh['announce_date'],side='left'); sh=sh[(sh.ratio>=0.02)&(sh.i+22<len(dates))].copy()
print('ratio2 events',len(sh),flush=True)
# valuation exact at signal day
val=pd.read_sql_query("select symbol,trade_date,pb_mrq,pe_ttm,market_cap,turnover_rate from daily_valuation where trade_date>='2020-01-01' and data_version='v1'",c)
print('valuation loaded',len(val),round(time.time()-t0,1),flush=True)
val['trade_date']=pd.to_datetime(val['trade_date']); val=val.rename(columns={'trade_date':'sig_date'})
sh['sig_date']=pd.to_datetime(sh.i.map(lambda i:dates[i]))
sh=sh.merge(val,on=['symbol','sig_date'],how='left',suffixes=('','_v'))
# fundamentals PIT latest by announce date
fun=pd.read_sql_query("select symbol,announce_date,report_date,roe,net_profit_yoy,revenue_yoy from fundamental where data_version='v1' and announce_date>='2019-01-01'",c); c.close()
fun['announce_date']=pd.to_datetime(fun['announce_date']); fun=fun.sort_values(['symbol','announce_date']).drop_duplicates(['symbol','announce_date'],keep='last')
# merge_asof by symbol? simpler per symbol loop on sh 3900 events
fun=fun.dropna(subset=['announce_date']).sort_values('announce_date')
# asof per symbol
parts=[]
for sym,g in sh.groupby('symbol'):
 f=fun[fun.symbol==sym]
 if f.empty: continue
 gg=pd.merge_asof(g.sort_values('announce_date'),f.sort_values('announce_date'),on='announce_date',direction='backward',suffixes=('','_f'))
 parts.append(gg)
sh=pd.concat(parts,ignore_index=True) if parts else sh
print('merged fund',len(sh),round(time.time()-t0,1),flush=True)
# price factors at signal day: use arrays via indexing
# use pivot
R20=b.pivot(index='trade_date',columns='symbol',values='ret20'); V20=b.pivot(index='trade_date',columns='symbol',values='vol20')
sh['ret20']=[R20.at[d,s] if s in R20.columns else np.nan for s,d in zip(sh.symbol,sh.sig_date)]
sh['vol20']=[V20.at[d,s] if s in V20.columns else np.nan for s,d in zip(sh.symbol,sh.sig_date)]
# entry/exit
sh['entry']=[NO.at[d,s] if s in NO.columns else np.nan for s,d in zip(sh.symbol,sh.sig_date)]
# entry is next_open on sig_date; exit at i+1+20 close
sh['exit']=[C.iloc[i+21][s] if s in C.columns else np.nan for s,i in zip(sh.symbol,sh.i)]
sh['lim']=[NL.at[d,s] if s in NL.columns else np.nan for s,d in zip(sh.symbol,sh.sig_date)]
sh=sh[(sh.entry>0)&(sh.exit.notna())&(sh.entry<sh.lim*0.995)]
sh['ret']=sh.exit/sh.entry-1-0.003
sh.to_parquet(r'E:\西西弗斯\lab\out\holder_multifactor_events.parquet',index=False)
print('final',len(sh),'cols',list(sh.columns),'elapsed',round(time.time()-t0,1)); print(sh[['ratio','pb_mrq','pe_ttm','market_cap','turnover_rate','roe','net_profit_yoy','revenue_yoy','ret20','vol20']].describe().T[['count','mean','50%']].round(2).to_string())
