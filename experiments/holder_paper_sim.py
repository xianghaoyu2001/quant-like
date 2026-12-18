# -*- coding: utf-8 -*-
import sqlite3,pandas as pd,numpy as np,json
DB=r'E:\aiq-portable\data\aiq.db'
c=sqlite3.connect(DB,timeout=60)
bars=pd.read_sql_query("select symbol,trade_date,open,close,limit_up from daily_bar where trade_date between '2026-12-14' and '2026-12-18' and data_version='v1'",c)
inst=pd.read_sql_query("select symbol,name,is_st from instrument",c); c.close()
bars['trade_date']=pd.to_datetime(bars['trade_date']); cal=pd.DatetimeIndex(sorted(bars.trade_date.unique()))
# recent events
def load(p):
 d=pd.read_parquet(p); d['symbol']=d.SECURITY_CODE.astype(str).str.zfill(6); d['name']=d.SECURITY_NAME
 d['announce_date']=pd.to_datetime(d.CHANGE_DATE).dt.normalize(); d['direction']=np.where(d.CHANGE_SHARES>0,'增持',np.where(d.CHANGE_SHARES<0,'减持','其他'))
 d['ratio']=d.CHANGE_RATIO.astype(float); d['shares']=d.CHANGE_SHARES.abs(); d['price']=d.AVERAGE_PRICE; return d
ev=pd.concat([load(r'E:\西西弗斯\lab\out\shareholder_recent_em.parquet'),load(r'E:\西西弗斯\lab\out\shareholder_recent_1218.parquet')],ignore_index=True)
ev=ev[(ev.direction=='增持')&(ev.announce_date>=pd.Timestamp('2026-12-14'))].copy()
ev=ev.groupby(['symbol','name','announce_date'],as_index=False).agg(ratio=('ratio','sum'),shares=('shares','sum'),price=('price','mean'),n=('PERSON_NAME','nunique'))
ev=ev[ev.ratio>=0.02].sort_values(['announce_date','ratio'],ascending=[True,False])
ev['is_st']=ev.name.fillna('').str.contains('ST'); ev=ev[~ev.is_st]
ev['top3']=ev.groupby('announce_date').cumcount()<3; ev=ev[ev.top3]
# entry date next trading day
def next_td(d):
 x=[t for t in cal if t>pd.Timestamp(d)]
 return x[0] if x else None
ev['entry']=ev.announce_date.map(next_td)
print(ev[['announce_date','entry','symbol','name','ratio','price','n']].to_string(index=False))
O=bars.pivot(index='trade_date',columns='symbol',values='open'); C=bars.pivot(index='trade_date',columns='symbol',values='close'); L=bars.pivot(index='trade_date',columns='symbol',values='limit_up')
def simulate(capital,maxpos):
 cash=capital; pos={}; trades=[]; equity_hist=[]
 for day in cal[cal>=pd.Timestamp('2026-12-15')]:
  # exits: none implemented before 20d; handle if any scheduled
  for sym in list(pos):
   if pos[sym]['exit_day'] is not None and pos[sym]['exit_day']<=day:
    px=C.at[day,sym]; fee=max(5,pos[sym]['qty']*px*0.0015)+pos[sym]['qty']*px*0.0005
    cash+=pos[sym]['qty']*px-fee; trades.append(('SELL',day,sym,pos[sym]['qty'],px)); del pos[sym]
  # mark equity at prior close for sizing
  eq=cash+sum(p['qty']*C.at[prev,s] for s,p in pos.items() if pd.notna(C.at[prev,s])) if day!=cal[cal>=pd.Timestamp('2026-12-15')][0] or True else cash
  # use last available close (row previous day)
  idx=list(cal).index(day); prev=cal[idx-1] if idx>0 else day
  eq=cash+sum(p['qty']*C.at[prev,s] for s,p in pos.items() if pd.notna(C.at[prev,s]))
  for _,r in ev[ev.entry==day].sort_values('ratio',ascending=False).iterrows():
   if len(pos)>=maxpos: break
   sym=r.symbol
   if sym in pos or sym not in O.columns: continue
   px=O.at[day,sym]; lim=L.at[day,sym]
   if pd.isna(px) or px<=0 or (pd.notna(lim) and px>=lim*0.995): continue
   target=eq/maxpos; qty=int(target/(px*100))*100
   if qty<=0: continue
   fee=max(5,qty*px*0.0015); need=qty*px+fee
   if need>cash: continue
   cash-=need; pos[sym]={'qty':qty,'entry':px,'exit_day':cal[idx+20] if idx+20<len(cal) else None}
   trades.append(('BUY',day,sym,qty,px))
  eq=cash+sum(p['qty']*C.at[day,s] for s,p in pos.items() if pd.notna(C.at[day,s])); equity_hist.append((day,eq,len(pos)))
 out=pd.DataFrame(equity_hist,columns=['date','equity','npos']).set_index('date')
 return out,trades,pos
for cap,maxp in [(20000,5),(1000000,20)]:
 out,tr,pos=simulate(cap,maxp); print('\n=== cap',cap,'maxpos',maxp,'==='); print(out.to_string()); print('trades:'); [print(t) for t in tr]; print('open positions',pos)
