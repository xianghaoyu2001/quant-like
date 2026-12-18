import pandas as pd,numpy as np
p=pd.read_parquet(r'E:\西西弗斯\lab\out\factor_monthly_panel.parquet'); p['year']=p.date.dt.year
for c in ['fwd','vol20','turnover_rate','ret20','ret60','market_cap','pe_ttm','pb_mrq','roe','net_profit_yoy','revenue_yoy','dividend_yield']:
 p[c]=pd.to_numeric(p[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
p['ep']=np.where(p.pe_ttm>0,1/p.pe_ttm,np.nan); p['bp']=np.where(p.pb_mrq>0,1/p.pb_mrq,np.nan); p['logcap']=np.log(p.market_cap.clip(lower=1))
p=p[p.fwd.notna()].copy(); p['bench']=p.groupby('date').fwd.transform('mean')
def rp(col,asc=True):
 r=p.groupby('date')[col].rank(pct=True); return r if asc else 1-r
S={'lowvol':rp('vol20',False),'lowturn':rp('turnover_rate',False),'bp':rp('bp'),'reversal':rp('ret20',False),'rev60':rp('ret60',False),'small':rp('logcap',False),'dy':rp('dividend_yield')}
def run(name,score):
 x=p.copy(); x['score']=score.replace([np.inf,-np.inf],np.nan).fillna(0.5); ics=[]
 for _,g in x.groupby('date'): ics.append(g.score.rank().corr(g.fwd.rank()))
 top=x.sort_values(['date','score'],ascending=[True,False]).groupby('date').head(max(1,int(round(len(x)/x.date.nunique()*0.1)))); top=top.assign(net=top.fwd-0.003,ex=top.fwd-0.003-top.bench)
 print('%-26s IC %+.3f | '%(name,np.mean(ics))+' '.join('%d:%+.1f%%'%(y,g.net.mean()*100) for y,g in top.groupby('year')))
 print('   excess: '+' '.join('%d:%+.1f%%'%(y,g.ex.mean()*100) for y,g in top.groupby('year')))
run('lowvol',S['lowvol']); run('lowturn',S['lowturn']); run('lowvol+lowturn',(S['lowvol']+S['lowturn'])/2); run('lowvol+lowturn+bp',(S['lowvol']+S['lowturn']+S['bp'])/3); run('lowvol+lowturn+bp+rev',(S['lowvol']+S['lowturn']+S['bp']+S['reversal'])/4); run('bp',S['bp']); run('lowvol+lowturn+rev',(S['lowvol']+S['lowturn']+S['reversal'])/3)
