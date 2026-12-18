# -*- coding: utf-8 -*-
import sqlite3,pandas as pd,numpy as np
c=sqlite3.connect(r'E:\aiq-portable\data\aiq.db',timeout=120)
b=pd.read_sql_query("select symbol,trade_date,open,close,limit_up from daily_bar where trade_date>='2019-06-01' and data_version='v1'",c); c.close()
b['trade_date']=pd.to_datetime(b['trade_date']); b=b.sort_values(['symbol','trade_date']); g=b.groupby('symbol',sort=False)
b['next_limit_up']=g['limit_up'].shift(-1); b=b.drop_duplicates(['symbol','trade_date'])
dates=pd.DatetimeIndex(sorted(b.trade_date.unique())); dmap={d:i for i,d in enumerate(dates)}
O=b.pivot(index='trade_date',columns='symbol',values='open'); C=b.pivot(index='trade_date',columns='symbol',values='close'); NL=b.pivot(index='trade_date',columns='symbol',values='next_limit_up')
e=pd.read_parquet(r'E:\西西弗斯\lab\out\holder_multifactor_events.parquet')
# use i from prep; check match dates
e['date']=pd.to_datetime(e.sig_date); e['i2']=e.date.map(dmap); print('i mismatch', (e.i!=e.i2).sum(),len(e))
e=e[e.i+22<len(dates)].copy()
def bt(ev,capital=20000,maxpos=5,topk=3,cost=0.0015,minfee=5.0):
 eq=capital; cash=capital; pos={}; rows=[]; trades=[]
 for t in range(1,len(dates)):
  sig=ev[ev.i==t-1].sort_values('ratio',ascending=False).head(topk)
  for _,r in sig.iterrows():
   if len(pos)>=maxpos: break
   sym=r.symbol
   if sym in pos or sym not in O.columns: continue
   px=O[sym].iloc[t]; lim=NL[sym].iloc[t-1] if t-1<len(NL) else np.nan
   if pd.isna(px) or px<=0 or (pd.notna(lim) and px>=lim*0.995): continue
   qty=int((eq/maxpos)/(px*100))*100
   if qty<=0: continue
   fee=max(minfee,qty*px*cost)
   if qty*px+fee>cash: continue
   cash-=qty*px+fee; pos[sym]={'qty':qty,'entry':px,'exit':t+20}; trades.append(('BUY',dates[t],sym,qty,px))
  for sym in list(pos):
   if pos[sym]['exit']<=t:
    px=C[sym].iloc[t]
    if pd.isna(px): continue
    qty=pos[sym]['qty']; fee=max(minfee,qty*px*cost)+qty*px*0.0005
    cash+=qty*px-fee; trades.append(('SELL',dates[t],sym,qty,px)); del pos[sym]
  mv=sum(p['qty']*C[s].iloc[t] for s,p in pos.items() if pd.notna(C[s].iloc[t])); eq=cash+mv
  rows.append((dates[t],eq,len(pos)))
 return pd.DataFrame(rows,columns=['date','equity','npos']).set_index('date'),trades
def stats(res,l):
 eq=res.equity; r=eq.pct_change().dropna(); yrs=len(r)/252; ann=(eq.iloc[-1]/eq.iloc[0])**(1/yrs)-1; vol=r.std()*np.sqrt(252); mdd=(eq/eq.cummax()-1).min(); print('\n%-28s ann %+6.1f%% vol %5.1f%% sharpe %.2f mdd %6.1f%%'%(l,ann*100,vol*100,ann/vol,mdd*100))
 print('  '+' '.join('%d:%+.1f%%'%(y,((1+g).prod()-1)*100) for y,g in r.groupby(r.index.year)))
print('events',len(e))
res,tr=bt(e[(e.ratio>=0.02)],); stats(res,'ratio only 20k top3')
res2,tr2=bt(e[(e.ratio>=0.02)&(e.roe>0)&(e.net_profit_yoy>0)&(e.revenue_yoy>0)]); stats(res2,'quality filter 20k top3')
print('trades q',len(tr2),'win?')
# design / val split not trivial for equity; report yearly is enough
# save trades & equity for doc
pd.DataFrame(tr2,columns=['side','date','symbol','qty','price']).to_csv(r'E:\西西弗斯\lab\out\holder_v2_trades_20261218.csv',index=False,encoding='utf-8-sig')
res2.to_csv(r'E:\西西弗斯\lab\out\holder_v2_equity_20261218.csv',encoding='utf-8-sig')
print('\nlast equity',res2.equity.iloc[-1].round(2),'npos',res2.npos.iloc[-1])
