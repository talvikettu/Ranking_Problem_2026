"""Запуск из корня проекта после создания семантического кеша."""
from pathlib import Path
import sys, gc, time
import numpy as np
import pandas as pd
ROOT = Path.cwd()
sys.path[:0] = [str(ROOT/'Ranking_v4'), str(ROOT/'src')]
import experiment as e
OUT = Path(__file__).resolve().parent
CACHE = OUT/'cache'
TAB = ROOT/'outputs/ranking_semantic_baseline/cache/f0787fda828db9fc0965'
CV = ROOT/'outputs/ranking_cosine_undersampling_cv'
RATIO = CV/'positive_ratios'
COLS = e.BASE + ['semantic_cosine'] + e.LEX
for name in ['char_cosine','semantic_cosine','coverage'] + e.LEX[:2]:
    COLS += [name+'_pct',name+'_gap']


def prepare(day, enc):
    test = day == 'test'
    p = e.one(TAB,'test-*.parquet') if test else TAB/f'day{day}.parquet'
    x = pd.read_parquet(p,columns=e.KEY+e.BASE+['query','title']+([] if test else ['target']))
    e.check_order(x)
    sim = np.load(e.one(TAB, f'semantic/*/{day}-cosine.npy'),allow_pickle=False)
    assert len(x)==len(sim)
    x['semantic_cosine']=sim
    if not test:
        # Полные группы. Группы без действия не дают пар LambdaRank и не входят в NDCG.
        x=x[x.groupby('search_id',sort=False).target.transform('max').gt(0)].copy()
    else:
        f=RATIO/'blend_pos20_weight20_submission/submission.csv'
        pred=pd.read_csv(f,dtype=dict.fromkeys(e.KEY,'string'),float_precision='round_trip')
        assert x[e.KEY].astype('string').equals(pred[e.KEY].astype('string'))
        x['blend']=pred.score.to_numpy()
    x['row_id']=x.index.to_numpy()
    x.reset_index(drop=True,inplace=True)
    parts=[]
    for i in range(0,len(x),12000):
        chunk=x.iloc[i:i+12000][['query','title']].astype('string[python]')
        parts.append(enc.transform(chunk).reindex(columns=e.LEX).astype('float32'))
    x=pd.concat([x.drop(columns=['query','title']),pd.concat(parts)],axis=1)
    for k in ['char_cosine','semantic_cosine','coverage']+e.LEX[:2]:
        g=x.groupby('search_id',sort=False)[k]
        x[k+'_pct']=g.rank(method='average',pct=True).astype('float32')
        x[k+'_gap']=(g.transform('max')-x[k]).astype('float32')
    assert x.groupby('search_id',sort=False).item_id.transform('size').eq(x.search_size).all()
    for c in e.CAT:
        x[c]=pd.to_numeric(x[c],errors='raise').astype('int32')
    temp=CACHE/f'{day}.tmp'
    x.to_parquet(temp,index=False)
    temp.replace(CACHE/f'{day}.parquet')
    print(day,len(x),len(COLS),'features',flush=True)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    enc=e.build_text(TAB,[0])
    for d in [0,1,2,3,4,'test']:
        if not (CACHE/f'{d}.parquet').exists():
            t=time.perf_counter()
            prepare(d,enc)
            gc.collect()
            print(round(time.perf_counter()-t,1),'sec')

