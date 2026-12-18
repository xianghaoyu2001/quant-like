# -*- coding: utf-8 -*-
import sqlite3,pandas as pd,numpy as np,re
from pathlib import Path
DB=r'E:\aiq-portable\data\aiq.db'; Q=r'E:\西西弗斯\lab\qcore\data'; THS=r'E:\西西弗斯\lab\out\delisted_holder_ths.parquet'
c=sqlite3.connect(DB,timeout=60)
b=pd.read_sql_query("select symbol,trade_date,open,close,limit_up from daily_bar where trade_date>='2019-06-01' and data_version='v1'",c)
sh=pd.read_sql_query("select symbol,announce_date,shares,ratio from shareholder_action where announce_date>='2020-01-01' and direction='增持'",c)
inst=pd.read_sql_query("select symbol,name,is_st from instrument",c); c.close()
# --- survivor events ---
sh=sh.groupby(['symbol','announce_date'],as_index=False).agg(shares=('shares','sum'),ratio=('ratio','sum'))
sh=sh.merge(inst,on='symbol',how='left'); sh['is_st']=(sh.name.fillna('').str.contains('ST'))|(sh.is_st.fillna(0)==1); sh=sh[~sh.is_st]
sh['announce_date']=pd.to_datetime(sh['announce_date']); sh['source']='survivor'
# --- survivor price maps ---
b['trade_date']=pd.to_datetime(b['trade_date']); b=b.sort_values(['symbol','trade_date']); bg=b.groupby('symbol',sort=False)
b['next_open']=bg['open'].shift(-1); b['next_limit_up']=bg['limit_up'].shift(-1); b=b.drop_duplicates(['symbol','trade_date'])
dates=pd.DatetimeIndex(sorted(b.trade_date.unique())); dmap={d:i for i,d in enumerate(dates)}
def smap(df,col):
 p=df.pivot(index='trade_date',columns='symbol',values=col).reindex(dates); return p
O=smap(b,'open'); C=smap(b,'close'); NO=smap(b,'next_open'); NL=smap(b,'next_limit_up')
mkt_surv=C.pct_change().mean(axis=1)
# --- delisted prices ---
p=pd.read_parquet(Q+r'\panel_delist.parquet'); p['trade_date']=pd.to_datetime(p['trade_date'])
p=p.sort_values(['symbol','trade_date']); pg=p.groupby('symbol',sort=False)
p['prev_close']=pg['close'].shift(1)
p['board']=p.symbol.map(lambda s:20 if s.startswith(('300','301','688','689')) else (30 if s.startswith(('8','4','920')) else 10))
p['pct']=np.where(p.is_st.fillna(0)==1,0.05,p.board/100)
p['limit_up']=p.prev_close*(1+p.pct)
p['next_open']=pg['open'].shift(-1); p['next_limit_up']=pg['limit_up'].shift(-1)
DO=p.pivot(index='trade_date',columns='symbol',values='open').reindex(dates); DC=p.pivot(index='trade_date',columns='symbol',values='close').reindex(dates)
DNO=p.pivot(index='trade_date',columns='symbol',values='next_open').reindex(dates); DNL=p.pivot(index='trade_date',columns='symbol',values='next_limit_up').reindex(dates)
mkt_del=DC.pct_change().mean(axis=1)
# combined equal-weight market (sum returns / count)
cnt_s=C.notna().sum(axis=1); cnt_d=DC.notna().sum(axis=1)
mkt_surv=C.pct_change().replace([np.inf,-np.inf],np.nan).mean(axis=1); mkt_del=DC.pct_change().replace([np.inf,-np.inf],np.nan).mean(axis=1)
mkt=(mkt_surv.fillna(0)*cnt_s + mkt_del.fillna(0)*cnt_d)/(cnt_s+cnt_d).replace(0,np.nan)
# --- delisted THS events ---
th=pd.read_parquet(THS); th['announce_date']=pd.to_datetime(th['公告日期'],errors='coerce'); th=th[th['变动数量'].astype(str).str.startswith('增持')].copy()
def parse(x):
 s=str(x).replace('增持',''); m=1
 if '亿' in s: m=1e8
 elif '万' in s: m=1e4
 s=re.sub(r'[^0-9.]','',s)
 try: return float(s)*m
 except: return np.nan
th['shares']=th['变动数量'].map(parse); th=th[(th.shares>0)&(th.announce_date>='2020-01-01')].copy()
rows=[]
for sym,g in th.groupby('symbol'):
 x=p[p.symbol==sym]
 if x.empty: continue
 for _,r in g.iterrows():
  z=x[x.trade_date<=r.announce_date].tail(1)
  if z.empty: z=x.head(1)
  close=float(z.close.iloc[0]); cap=float(z.cap.iloc[0]); ratio=r.shares/(cap/close) if close>0 and cap>0 else np.nan
  rows.append((sym,r.announce_date,r.shares,ratio,'delisted'))
de=pd.DataFrame(rows,columns=['symbol','announce_date','shares','ratio','source'])
de=de.groupby(['symbol','announce_date','source'],as_index=False).agg(shares=('shares','sum'),ratio=('ratio','sum'))
# name/ST for delisted
dl=pd.read_parquet(Q+r'\stock_basic_D.parquet'); de=de.merge(dl[['symbol','name','delist_date']],on='symbol',how='left'); de['is_st']=de.name.fillna('').str.contains('ST')
de=de[~de.is_st]
ev=pd.concat([sh[['symbol','announce_date','shares','ratio','source']],de[['symbol','announce_date','shares','ratio','source']]],ignore_index=True)
ev['i']=np.searchsorted(dates, ev.announce_date, side='left'); ev=ev[ev.i<len(dates)]; ev['i']=ev['i'].astype(int); ev=ev[ev.i+22<len(dates)]
H=20
def run(events, use_delisted):
 vals=[]; ex=[]; yrs=[]; src=[]
 for _,r in events.iterrows():
  i=int(r.i); sym=r.symbol
  is_del=r.source=='delisted'
  if is_del and not use_delisted: continue
  if is_del:
   if sym not in DO.columns: continue
   entry=DNO[sym].iloc[i]; lim=DNL[sym].iloc[i]
   if pd.isna(entry) or entry<=0 or pd.isna(lim) or entry>=lim*0.995: continue
   exit_=DC[sym].iloc[min(i+1+H,len(DC)-1)]
   m=mkt.iloc[i+1:i+1+H].sum() if use_delisted else mkt_surv.iloc[i+1:i+1+H].sum()
  else:
   entry=NO[sym].iloc[i] if sym in NO.columns else np.nan; lim=NL[sym].iloc[i] if sym in NL.columns else np.nan
   if pd.isna(entry) or entry<=0 or pd.isna(lim) or entry>=lim*0.995: continue
   exit_=C[sym].iloc[min(i+1+H,len(C)-1)]
   m=mkt.iloc[i+1:i+1+H].sum() if use_delisted else mkt_surv.iloc[i+1:i+1+H].sum()
  if pd.isna(exit_): continue
  vals.append(exit_/entry-1); ex.append(exit_/entry-1-m); yrs.append(dates[i].year); src.append(r.source)
 return pd.Series(vals),pd.Series(ex),pd.Series(yrs),pd.Series(src)
for use in [False,True]:
 print('\n========== use_delisted',use,'==========')
 for label,df in [('all',ev),('ratio>=0.02%',ev[ev.ratio>=0.02])]:
  v,e,y,s=run(df,use); print('\n',label,'n',len(v),'ret %+6.2f%% excess %+6.2f%% win %4.1f%%'%(v.mean()*100,e.mean()*100,(v>0).mean()*100))
  for yr in [2020,2021,2022,2023,2024,2025,2026]:
   m=y==yr; print(' ',yr,'n',int(m.sum()),'ret %+6.2f%% excess %+6.2f%% win %4.1f%%'%(v[m].mean()*100,e[m].mean()*100,(v[m]>0).mean()*100))
  if use: print('  sources',s.value_counts().to_dict())
