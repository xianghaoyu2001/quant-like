# -*- coding: utf-8 -*-
import sqlite3,pandas as pd,numpy as np,time
t0=time.time(); DB=r'E:\aiq-portable\data\aiq.db'; con=sqlite3.connect(DB,timeout=120)
b=pd.read_sql_query("select symbol,trade_date,open,close,amount from daily_bar where trade_date>='2019-06-01' and data_version='v1'",con)
print('bars',len(b),round(time.time()-t0,1),flush=True)
b['trade_date']=pd.to_datetime(b['trade_date']); b=b.sort_values(['symbol','trade_date'])
O=b.pivot(index='trade_date',columns='symbol',values='open'); C=b.pivot(index='trade_date',columns='symbol',values='close'); A=b.pivot(index='trade_date',columns='symbol',values='amount')
R=C.pct_change(); V=R.rolling(20).std(); RET20=C/C.shift(20)-1; RET60=C/C.shift(60)-1
dates=C.index; snap=pd.Series(dates).groupby([dates.year,dates.month]).max().tolist(); snap=[d for d in snap if d>=pd.Timestamp('2020-01-01')]
print('snapshots',len(snap),snap[-3:],round(time.time()-t0,1),flush=True)
# monthly valuations at snapshot dates
val=pd.read_sql_query("select symbol,trade_date,pe_ttm,pb_mrq,ps_ttm,turnover_rate,market_cap from daily_valuation where data_version='v1' and trade_date in (%s)"%','.join('?'*len(snap)),con,params=[d.strftime('%Y-%m-%d') for d in snap])
val['trade_date']=pd.to_datetime(val['trade_date']); print('val',len(val),round(time.time()-t0,1),flush=True)
# fundamental all
fun=pd.read_sql_query("select symbol,announce_date,report_date,roe,net_profit_yoy,revenue_yoy,gross_margin,dividend_yield from fundamental where data_version='v1' and announce_date<='2026-12-18'",con); con.close()
fun['announce_date']=pd.to_datetime(fun['announce_date'],errors='coerce'); fun=fun.dropna(subset=['announce_date']).sort_values(['symbol','announce_date']).drop_duplicates(['symbol','announce_date'],keep='last'); print('fun',len(fun),round(time.time()-t0,1),flush=True)
# build panel by snapshot
parts=[]
for t in snap:
 if t not in C.index: continue
 i=dates.get_loc(t)
 if i+21>=len(dates): continue
 fwd=(C.iloc[i+21]/O.iloc[i+1]-1).rename('fwd')
 p=pd.DataFrame({'fwd':fwd}); p.index.name='symbol'; p['date']=t; p['ret20']=RET20.loc[t]; p['ret60']=RET60.loc[t]; p['vol20']=V.loc[t]; p['amt20']=A.loc[t]/A.loc[t].rolling(20).mean() if False else np.nan
 parts.append(p.reset_index())
panel=pd.concat(parts,ignore_index=True)
panel=panel.merge(val,left_on=['symbol','date'],right_on=['symbol','trade_date'],how='left').drop(columns=['trade_date'])
# attach fundamental via merge_asof
panel=panel.sort_values(['date','symbol']); fun=fun.sort_values(['announce_date','symbol'])
panel=pd.merge_asof(panel,fun,left_on='date',right_on='announce_date',by='symbol',direction='backward',suffixes=('','_f'))
inst=pd.read_sql_query("select symbol,name,is_st from instrument",sqlite3.connect(DB,timeout=60)); panel=panel.merge(inst,on='symbol',how='left'); panel['is_st']=(panel.name.fillna('').str.contains('ST'))|(panel.is_st.fillna(0)==1)
panel=panel[(panel.fwd.notna())&(~panel.is_st)].copy()
print('panel',len(panel),'dates',panel.date.nunique(),round(time.time()-t0,1),flush=True)
panel.to_parquet(r'E:\西西弗斯\lab\out\factor_monthly_panel.parquet',index=False)
# factors
panel['ep']=np.where(panel.pe_ttm>0,1/panel.pe_ttm,np.nan); panel['bp']=np.where(panel.pb_mrq>0,1/panel.pb_mrq,np.nan); panel['sp']=np.where(panel.ps_ttm>0,1/panel.ps_ttm,np.nan); panel['logcap']=np.log(panel.market_cap.clip(lower=1)); panel['amihud']=np.log1p(panel.amount.clip(lower=1)) if 'amount' in panel else np.nan
factors=['ep','bp','sp','dividend_yield','roe','net_profit_yoy','revenue_yoy','gross_margin','vol20','ret20','ret60','turnover_rate','logcap']
panel['year']=panel.date.dt.year
def icstats(f):
 out=[]
 for y,df in panel.groupby('year'):
  ics=[]
  for _,g in df.groupby('date'):
   x=g[[f,'fwd']].dropna()
   if len(x)>=50 and x[f].nunique()>5: ics.append(x[f].rank().corr(x.fwd.rank()))
  out.append('%.3f'%(np.mean(ics)) if ics else 'na')
 return out
print('\ncoverage and IC by year')
for f in factors:
 cov=panel[f].notna().mean(); print('%-18s cov %.2f  IC '%(f,cov), ' '.join(icstats(f)))
# IC mean by period
print('\nIC means and Q5-Q1')
for f in factors:
 rows=[]
 for lab,mask in [('design',panel.year<=2023),('val',panel.year>=2024),('2026',panel.year==2026)]:
  df=panel[mask]; ics=[]; q5=[]; q1=[]
  for _,g in df.groupby('date'):
   x=g[[f,'fwd']].dropna()
   if len(x)<50: continue
   ics.append(x[f].rank().corr(x.fwd.rank()))
   try:
    q=pd.qcut(x[f].rank(method='first'),5,labels=False)
    q1.append(x[q==0].fwd.mean()); q5.append(x[q==4].fwd.mean())
   except: pass
  rows.append('IC %+.3f spread %+.2f%%'%(np.mean(ics)*100,np.mean(q5)-np.mean(q1))*100 if False else (np.mean(ics), (np.mean(q5)-np.mean(q1))*100))
 print('%-18s'%f,' | '.join('%s IC=%+.3f spread=%+.2f%%'%(lab,a,b) for lab,(a,b) in zip(['design','val','2026'],rows)))
