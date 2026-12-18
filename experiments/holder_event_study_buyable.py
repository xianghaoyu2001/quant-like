import sqlite3,pandas as pd,numpy as np
c=sqlite3.connect(r'E:\aiq-portable\data\aiq.db',timeout=60)
bars=pd.read_sql_query("select symbol,trade_date,open,close,limit_up,suspended from daily_bar where trade_date>='2023-06-01' and data_version='v1'",c)
sh=pd.read_sql_query("select symbol,announce_date,shares,ratio,price from shareholder_action where announce_date>='2024-01-01' and direction='增持'",c)
inst=pd.read_sql_query("select symbol,name,is_st from instrument",c); c.close()
sh=sh.groupby(['symbol','announce_date'],as_index=False).agg(shares=('shares','sum'),ratio=('ratio','sum'),price=('price','mean'))
bars['trade_date']=pd.to_datetime(bars['trade_date']); bars=bars.sort_values(['symbol','trade_date']); g=bars.groupby('symbol',sort=False)
bars['next_open']=g['open'].shift(-1); bars['next_limit_up']=g['limit_up'].shift(-1)
bars=bars.drop_duplicates(['symbol','trade_date'])
C=bars.pivot(index='trade_date',columns='symbol',values='close'); O=bars.pivot(index='trade_date',columns='symbol',values='open'); NO=bars.pivot(index='trade_date',columns='symbol',values='next_open'); NL=bars.pivot(index='trade_date',columns='symbol',values='next_limit_up')
dates=O.index; dmap={d:i for i,d in enumerate(dates)}; mkt=C.pct_change().mean(axis=1)
sh=sh.merge(inst,on='symbol',how='left'); sh['is_st']=(sh.name.fillna('').str.contains('ST'))|(sh.is_st.fillna(0)==1); sh=sh[~sh.is_st]
sh['announce_date']=pd.to_datetime(sh['announce_date']); sh['i']=sh['announce_date'].map(dmap); sh=sh.dropna(subset=['i']); sh['i']=sh['i'].astype(int); sh=sh[sh.i+22<len(dates)]
H=20
def evret(df):
 vals=[]; ex=[]; yrs=[]; nbuy=0
 for _,r in df.iterrows():
  i=r.i; sym=r.symbol
  if sym not in O.columns: continue
  entry=NO[sym].iloc[i]; lim=NL[sym].iloc[i]
  if pd.isna(entry) or entry<=0 or pd.isna(lim): continue
  if entry>=lim*0.995: continue  # 开盘涨停不可买
  exit_=C[sym].iloc[min(i+1+H,len(C)-1)]
  if pd.isna(exit_): continue
  ret=exit_/entry-1; vals.append(ret); ex.append(ret-mkt.iloc[i+1:i+1+H].sum()); yrs.append(dates[i].year)
 return pd.Series(vals),pd.Series(ex),pd.Series(yrs)
print('usable events',len(sh))
for label,df in [('all',sh),('ratio>0.02%',sh[sh.ratio>=0.02])]:
 v,e,y=evret(df); print('\n',label,'buyable n',len(v),'ret %+6.2f%% excess %+6.2f%% win %4.1f%%'%(v.mean()*100,e.mean()*100,(v>0).mean()*100))
 for yr in [2024,2025,2026]:
  m=(y==yr); print(' ',yr,'n',int(m.sum()),'ret %+6.2f%% excess %+6.2f%% win %4.1f%%'%(v[m].mean()*100,e[m].mean()*100,(v[m]>0).mean()*100))
