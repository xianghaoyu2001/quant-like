import pandas as pd,numpy as np
e=pd.read_parquet(r'E:\西西弗斯\lab\out\holder_multifactor_events.parquet')
e['year']=e.sig_date.dt.year
def rp(col, asc=True):
 r=e.groupby('sig_date')[col].rank(pct=True)
 return r if asc else 1-r
R={'ratio':rp('ratio'),'roe':rp('roe'),'npy':rp('net_profit_yoy'),'rev':rp('revenue_yoy'),'lowvol':rp('vol20',False),'rev20':rp('ret20',False),'mom20':rp('ret20'),'lowturn':rp('turnover_rate',False),'pb':rp('pb_mrq',False),'pe':rp('pe_ttm',False),'small':rp('market_cap',False)}
def run(name,score):
 x=e.copy(); x['score']=score.fillna(0.5); top=x.sort_values(['sig_date','score'],ascending=[True,False]).groupby('sig_date').head(3)
 a=top[top.year<=2023].ret.mean()*100; b=top[top.year>=2024].ret.mean()*100; c=top[top.year==2026].ret.mean()*100
 print('%-38s design20-23 %+5.2f%%  val24-26 %+5.2f%%  2026 %+5.2f%%'%(name,a,b,c))
run('ratio only',R['ratio'])
run('ratio+quality',(R['ratio']+R['roe']+R['npy']+R['rev'])/4)
run('ratio+qual+lowvol',(R['ratio']+R['roe']+R['npy']+R['rev']+R['lowvol'])/5)
run('ratio+qual+lowvol+rev20',(R['ratio']+R['roe']+R['npy']+R['rev']+R['lowvol']+R['rev20'])/6)
run('ratio+qual2+lowvol+rev20',(R['ratio']+R['roe']+R['npy']+R['lowvol']+R['rev20'])/5)
run('quality only',(R['roe']+R['npy']+R['rev']+R['lowvol']+R['rev20'])/5)
run('ratio+qual+lowvol+lowturn',(R['ratio']+R['roe']+R['npy']+R['rev']+R['lowvol']+R['lowturn'])/6)
run('ratio+qual+lowvol+small',(R['ratio']+R['roe']+R['npy']+R['rev']+R['lowvol']+R['small'])/6)
run('ratio+qual+pb (n~26%)',(R['ratio']+R['roe']+R['npy']+R['rev']+R['pb'])/5)
run('ratio+qual+pe',(R['ratio']+R['roe']+R['npy']+R['rev']+R['pe'])/5)
run('ratio+qual+lowvol+mom20',(R['ratio']+R['roe']+R['npy']+R['rev']+R['lowvol']+R['mom20'])/6)
