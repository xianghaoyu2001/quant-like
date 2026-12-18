import sqlite3,pandas as pd,numpy as np
c=sqlite3.connect(r'E:\aiq-portable\data\aiq.db',timeout=60)
bars=pd.read_sql_query("select symbol,trade_date,open,close,limit_up from daily_bar where trade_date>='2019-06-01' and data_version='v1'",c)
sh=pd.read_sql_query("select symbol,announce_date,shares,ratio,price from shareholder_action where announce_date>='2020-01-01' and direction='增持'",c)
inst=pd.read_sql_query("select symbol,name,is_st,delist_date,status from instrument",c); c.close()
sh=sh.groupby(['symbol','announce_date'],as_index=False).agg(shares=('shares','sum'),ratio=('ratio','sum'),price=('price','mean'))
sh=sh.merge(inst,on='symbol',how='left'); sh['is_st']=(sh.name.fillna('').str.contains('ST'))|(sh.is_st.fillna(0)==1); sh=sh[~sh.is_st]
print('events',len(sh),'delisted',sh.delist_date.notna().sum(),'2020-23',len(sh[sh.announce_date<'2024-01-01']))
bars['trade_date']=pd.to_datetime(bars['trade_date']); bars=bars.sort_values(['symbol','trade_date']); g=bars.groupby('symbol',sort=False)
bars['next_open']=g['open'].shift(-1); bars['next_limit_up']=g['limit_up'].shift(-1); bars=bars.drop_duplicates(['symbol','trade_date'])
O=bars.pivot(index='trade_date',columns='symbol',values='open'); C=bars.pivot(index='trade_date',columns='symbol',values='close'); NO=bars.pivot(index='trade_date',columns='symbol',values='next_open'); NL=bars.pivot(index='trade_date',columns='symbol',values='next_limit_up')
dates=O.index; dmap={d:i for i,d in enumerate(dates)}; mkt=C.pct_change().mean(axis=1); sh['announce_date']=pd.to_datetime(sh['announce_date']); sh['i']=sh['announce_date'].map(dmap); sh=sh.dropna(subset=['i']); sh['i']=sh['i'].astype(int); sh=sh[sh.i+22<len(dates)]
H=20
for label,df in [('all',sh),('ratio>=0.02%',sh[sh.ratio>=0.02])]:
 vals=[]; ex=[]; yrs=[]
 for _,r in df.iterrows():
  i=r.i; sym=r.symbol
  if sym not in O.columns: continue
  entry=NO[sym].iloc[i]; lim=NL[sym].iloc[i]
  if pd.isna(entry) or pd.isna(lim) or entry<=0 or entry>=lim*0.995: continue
  exit_=C[sym].iloc[min(i+1+H,len(C)-1)]
  if pd.isna(exit_): continue
  vals.append(exit_/entry-1); ex.append(exit_/entry-1-mkt.iloc[i+1:i+1+H].sum()); yrs.append(pd.Timestamp(dates[i]).year)
 v=pd.Series(vals); e=pd.Series(ex); y=pd.Series(yrs); print('\n',label,'n',len(v),'ret %+6.2f%% excess %+6.2f%% win %4.1f%%'%(v.mean()*100,e.mean()*100,(v>0).mean()*100))
 for yr in sorted(y.unique()): m=(y==yr); print(' ',yr,'n',int(m.sum()),'ret %+6.2f%% excess %+6.2f%% win %4.1f%%'%(v[m].mean()*100,e[m].mean()*100,(v[m]>0).mean()*100))
