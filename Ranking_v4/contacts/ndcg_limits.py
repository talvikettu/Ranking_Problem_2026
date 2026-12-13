"""Диагностика по известным меткам. Нельзя использовать как прогноз или для обучения."""
from pathlib import Path
import numpy as np
import pandas as pd
from recall_models import CACHE,OUT,Eval

def main():
    x=pd.read_parquet(CACHE/'control_predictions.parquet')
    ev=Eval(x)
    order=ev.order(x.balanced.to_numpy())
    m=np.zeros_like(order)
    m[ev.row,ev.local]=ev.y
    truth=np.take_along_axis(m,order,axis=1)
    def score(y):
        return ev.dcg(y[:,:10])/ev.ideal
    current=score(truth)
    active_contact=truth.max(axis=1)==3
    result={'Balanced':current.mean(),
            'random_expected':np.mean(truth.sum(axis=1)/ev.n*np.cumsum(ev.discount)[np.minimum(ev.n,10)-1]/ev.ideal),
            'perfect_contact_groups_only':np.where(active_contact,1,current).mean(),
            'preserve_top5_oracle_rest':score(np.column_stack([truth[:,:5],np.sort(truth[:,5:],axis=1)[:,::-1]])).mean()}
    for k in [10,15,20,30,truth.shape[1]]:
        assert k>=10
        result[f'oracle_top_{k}']=score(np.sort(truth[:,:k],axis=1)[:,::-1]).mean()
    assert abs(result[f'oracle_top_{truth.shape[1]}']-1)<1e-10
    print('Выдач',len(x.search_id.unique()),'с контактом',active_contact.sum(),
          'без действия в топ-10',(current==0).sum(),'с одним действием',(np.count_nonzero(truth,axis=1)==1).sum())
    table=pd.Series(result,name='ndcg')
    print(table.round(6))
    table.to_csv(OUT/'limits_day4.csv',index_label='scenario')

if __name__=='__main__':main()

