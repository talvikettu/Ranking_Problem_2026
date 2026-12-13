"""Парный бутстрэп и диагностика по полным выдачам контрольного дня."""
import numpy as np
import pandas as pd
from select_recall import OUT,CACHE,positions
from recall_models import e

def compare(x,name):
    z=pd.DataFrame(index=x.index)
    mask=x.target.eq(3).to_numpy()
    z['contacts']=mask.astype(int)
    z['gain']=x.target
    z['total']=1
    for key in ['Blend80',name]:
        p=positions(x,x[key].to_numpy())
        z['in_'+key]=(p<=10).astype(int)
        z['contact_'+key]=z['in_'+key]*z.contacts
        z['gain_'+key]=z['in_'+key]*x.target
    z=z.groupby(x.search_id,sort=False).sum()
    delta=e.evaluate(x,x[name].to_numpy())-e.evaluate(x,x.Blend80.to_numpy())
    assert delta.index.equals(z.index)
    metrics={'ndcg':(delta.to_numpy(),np.ones(len(z))),
             'recall':((z['contact_'+name]-z.contact_Blend80).to_numpy(),z.contacts.to_numpy()),
             'target_recall':((z['gain_'+name]-z.gain_Blend80).to_numpy(),z.gain.to_numpy())}
    rng=np.random.default_rng(42)
    boot={k:[] for k in metrics}
    for _ in range(50):
        ix=rng.integers(len(z),size=(50,len(z)))
        for k,(num,den) in metrics.items():
            boot[k].extend(num[ix].sum(axis=1)/den[ix].sum(axis=1))
    records=[]
    for k,(num,den) in metrics.items():
        lo,hi=np.quantile(boot[k],[.025,.975])
        records.append(dict(model=name,metric=k,delta=num.sum()/den.sum(),low=lo,high=hi))
    return records

if __name__=='__main__':
    data=pd.read_parquet(CACHE/'control_predictions.parquet')
    rows=[]
    for name in ['balanced','contact_max','target_max','ndcg_max']:
        rows+=compare(data,name)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'intervals_day4.csv',index=False)
    print(table.round(6).to_string(index=False))

