import pandas as pd,numpy as np
e=pd.read_parquet(r'E:\西西弗斯\lab\out\holder_multifactor_events.parquet'); e['year']=e.sig_date.dt.year
def show(df,name):
 x=df.sort_values(['sig_date','ratio'],ascending=[True,False]).groupby('sig_date').head(3)
 print('\n%-40s n=%d avg=%+.2f%% design=%+.2f%% val=%+.2f%%'%(name,len(x),x.ret.mean()*100,x[x.year<=2023].ret.mean()*100,x[x.year>=2024].ret.mean()*100))
 print('  '+' '.join('%d:%+.2f'%(y,x[x.year==y].ret.mean()*100) for y in range(2020,2027)))
show(e,'top3 ratio base')
for name,mask in [('roe>0',e.roe>0),('npy>0',e.net_profit_yoy>0),('rev>0',e.revenue_yoy>0),('roe>0&npy>0',(e.roe>0)&(e.net_profit_yoy>0)),('roe>0&npy>0&rev>0',(e.roe>0)&(e.net_profit_yoy>0)&(e.revenue_yoy>0)),('roe>0&npy>0&rev>0&vol<med',(e.roe>0)&(e.net_profit_yoy>0)&(e.revenue_yoy>0)&(e.vol20<e.vol20.median()))]:
 show(e[mask],name)
# event-level quality filter averages
for name,mask in [('base',e.ratio>=0.02),('roe>0',e.roe>0),('roe>0&npy>0',(e.roe>0)&(e.net_profit_yoy>0)),('roe>0&npy>0&rev>0',(e.roe>0)&(e.net_profit_yoy>0)&(e.revenue_yoy>0))]:
 x=e[mask]; print('EV %-25s n=%d avg=%+.2f%% 2026=%+.2f%%'%(name,len(x),x.ret.mean()*100,x[x.year==2026].ret.mean()*100))
