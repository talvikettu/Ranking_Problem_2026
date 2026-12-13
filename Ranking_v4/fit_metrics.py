"""Общий журнал для запусков Ranking_v4. Каждая запись относится к одной обученной модели."""
from datetime import datetime, timezone
from pathlib import Path
import csv, json
import numpy as np
import pandas as pd

FIELDS=('ndcg','recall','target_recall','contacts','total_contacts','opens',
        'total_opens','gain','total_gain','actions','hit','groups')

def save_fit(path, stage, model, params, days, train, valid_day=None, valid=None, scope='all_active', subset=None):
    if (valid is None)!=(valid_day is None):
        raise ValueError('Укажите день и метрики проверки вместе')
    if valid_day in days:
        raise ValueError('Недопустимо совпадение дней train и valid')
    record=dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,model=model,
                train_days=','.join(map(str,days)),valid_day=valid_day,fit_scope=scope,
                params=json.dumps(params,sort_keys=True,ensure_ascii=False,default=str))
    for label,metrics in [('train',train),('valid',valid),('fit_subset',subset)]:
        for key in FIELDS:
            record[label+'_'+key]=None if metrics is None else metrics[key]
    for k in ['ndcg','recall','target_recall']:
        record['gap_'+k]=None if valid is None else train[k]-valid[k]
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('a',newline='',encoding='utf-8-sig' if not path.exists() else 'utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=record)
        if stream.tell()==0:
            writer.writeheader()
        writer.writerow(record)
    return record

def score_frame(x,scores):
    """Порядок строк внутри каждой выдачи должен быть по возрастанию item_id."""
    key=x.search_id
    target=x.target.to_numpy(dtype=np.float64)
    scores=np.asarray(scores)
    if scores.shape!=(len(x),) or not np.isfinite(scores).all():
        raise ValueError('Invalid prediction vector')
    def compute(v):
        r=pd.Series(v,index=x.index).groupby(key,sort=False).rank(method='first',ascending=False).to_numpy()
        keep=r<=10
        dcg=pd.Series(np.where(keep,target/np.log2(1+r),0),index=x.index).groupby(key,sort=False).sum().to_numpy()
        return keep,dcg
    keep,dcg=compute(scores)
    _,ideal=compute(target)
    active=ideal>0
    contacts=int((target[keep]==3).sum())
    opens=int((target[keep]==1).sum())
    total_contacts=int((target==3).sum())
    total_opens=int((target==1).sum())
    gain=3*contacts+opens
    total=3*total_contacts+total_opens
    return dict(ndcg=float(np.mean(dcg[active]/ideal[active])) if active.any() else np.nan,
        recall=contacts/total_contacts if total_contacts else np.nan,
        target_recall=gain/total if total else np.nan,contacts=contacts,total_contacts=total_contacts,
        opens=opens,total_opens=total_opens,gain=gain,total_gain=total,actions=contacts+opens,
        hit=int((dcg>0).sum()),groups=int(active.sum()))

