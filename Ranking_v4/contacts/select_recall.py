"""Подбор весов только по дням 2 и 3. Оценка выбранных конфигураций на дне 4."""
import argparse, gc, json
from pathlib import Path
import numpy as np
import pandas as pd
from recall_models import CACHE, OUT, read, rank, baseline, Eval, pooled, dataset, matrix, fit, e
from prepare_recall import ROOT, RATIO
from recall_models import TrainAudit

def positions(x,s):
    return pd.Series(s).groupby(x.search_id,sort=False).rank(method='first',ascending=False).to_numpy()

def combine(base, pos, expert, weight, protect):
    score=(1-weight)*base+weight*expert
    # Для защищённых позиций сохраняем в точности исходный порядок.
    if protect:
        score=np.where(pos<=protect,2+1./pos,score)
    return score

def table(d):
    x=read(d)
    base,other=baseline(x,d)
    ev=Eval(x)
    assert abs(ev.metrics(other['Full'])['ndcg']-e.REF[d])<1e-8
    ref={name:ev.metrics(score) for name,score in dict(other,Blend80=base).items()}
    assert abs(ref['Blend80']['ndcg']-{2:.3007820128458415,3:.2932082574325373,4:.29513351902097107}[d])<1.e-9
    return x,base,positions(x,base),ev,ref

def choose():
    trials=pd.read_csv(OUT/'trials.csv').set_index('trial')
    assert len(trials)>2
    params={str(i):json.loads(r.params) for i,r in trials.iterrows()}
    # Средние ранги трёх лидеров каждой цели уменьшают зависимость от одного запуска.
    pools={}
    for col in ['ndcg','recall','target_recall']:
        order=trials.sort_values([col]+(['ndcg'] if col!='ndcg' else ['recall']),ascending=False)
        pools[col]=list(map(int,order.index[:3]))
    pools['mixed']=sorted(set(sum(pools.values(),[])))
    folds={d:table(d) for d in [2,3]}
    # Отдельный ранкер для сравнения контактных объявлений с остальными.
    # По 1–2 дням контактов мало, поэтому ограничиваем сложность деревьев.
    pools['specialist']=['contact']
    params['contact']=dict(gain=3,max_depth=3,num_leaves=6,learning_rate=.05,trees=80,
        min_data_in_leaf=120,lambda_l1=.2,lambda_l2=25.,feature_fraction=.8,
        lambdarank_truncation_level=16)
    for d,(x,_,_,_,_) in folds.items():
        clf=fit(dataset(range(d-1),contact_only=True),params['contact'])
        pred=clf.predict(matrix(x),num_threads=4)
        TrainAudit(range(d-1)).log(clf,'contact','choose',params['contact'],d,
                                  folds[d][3].metrics(pred),contact=True)
        np.save(CACHE/f'trialcontact_{d}.npy',pred)
    results=[]
    def record(label,ms,weight=0.,protect=0):
        row=dict(model=label,weight=weight,protect=protect,**pooled(ms))
        for d,m in zip([2,3],ms):
            for k in ['ndcg','contacts','gain']:
                row[f'{k}_day{d}']=m[k]
        results.append(row)
    for name in ['Blend80','Full','Pos20']:
        record(name,[f[4][name] for f in folds.values()])
    for name,ids in pools.items():
        experts={}
        for d,(x,base,pos,ev,ref) in folds.items():
            experts[d]=np.mean([rank(x,np.load(CACHE/f'trial{i}_{d}.npy',allow_pickle=False)) for i in ids],axis=0)
        for w in [.15,.3,.5,.7,1.]:
            for keep in [0,5]:
                ms=[ev.metrics(combine(base,pos,experts[d],w,keep))
                    for d,(x,base,pos,ev,ref) in folds.items()]
                record(name,ms,w,keep)
    grid=pd.DataFrame(results)
    grid.to_csv(OUT/'grid_days23.csv',index=False)
    ref=grid.iloc[0]
    good=grid[(grid.ndcg>=ref.ndcg-.0005)&(grid.gain>=ref.gain)]
    stable=good[(good.contacts_day2>=ref.contacts_day2)&(good.contacts_day3>=ref.contacts_day3)]
    def best(data,cols):
        return data.sort_values(cols,ascending=False).iloc[0]
    choices={'balanced':best(stable,['contacts','gain','ndcg']),
             'contact_max':best(grid,['contacts','gain','ndcg']),
             'target_max':best(grid,['gain','contacts','ndcg']),
             'ndcg_max':best(grid,['ndcg','contacts','gain'])}
    conf={}
    for key,r in choices.items():
        ids=pools.get(r.model,[])
        conf[key]=dict(model=str(r.model),weight=float(r.weight),protect=int(r.protect),
                       trials={str(i):params[str(i)] for i in ids})
        print(key,r[['model','weight','protect','ndcg','contacts','gain']].to_dict(),flush=True)
    (OUT/'choices.json').write_text(json.dumps(conf,indent=2),encoding='utf8')
    pd.DataFrame(choices).T.to_csv(OUT/'selected_days23.csv',index_label='choice')

def score_model(x,base,pos,scores,config,other):
    name=config['model']
    if name=='Blend80':
        return base
    if name in other:
        return other[name]
    return combine(base,pos,np.mean([scores[i] for i in config['trials']],axis=0),
                   config['weight'],config['protect'])

def train_ranks(x,days,configs,tag):
    ids={i:p for config in configs.values() for i,p in config['trials'].items()}
    data=dataset(days)
    val=matrix(x)
    ranks={}
    audit=None
    valid_ev=Eval(x) if tag=='control' else None
    for i,p in ids.items():
        f=CACHE/f'{tag}_rank_{i}.npy'
        if not f.exists():
            model=fit(dataset(days,contact_only=True) if i=='contact' else data,p)
            pred=model.predict(val,num_threads=4)
            if audit is None:
                audit=TrainAudit(days)
            valid=valid_ev.metrics(pred) if valid_ev is not None else None
            audit.log(model,str(i),tag,p,4 if valid is not None else None,valid,contact=i=='contact')
            np.save(f,rank(x,pred),allow_pickle=False)
            if tag=='test':
                model.save_model(str(CACHE/f'test_model_{i}.txt'))
            del model
        ranks[i]=np.load(f,allow_pickle=False)
        print(tag,'ready',i,flush=True)
    return ranks

def control():
    conf=json.loads((OUT/'choices.json').read_text('utf8'))
    x,base,pos,ev,ref=table(4)
    other=baseline(x,4)[1]
    ranks=train_ranks(x,[0,1,2],conf,'control')
    result=[]
    out=x[e.KEY+['target']].copy()
    topbase=pos<=10
    for name,score in [('Blend80',base),*other.items()]+[(k,score_model(x,base,pos,ranks,c,other)) for k,c in conf.items()]:
        metrics=pooled([ev.metrics(score)])
        assert abs(e.evaluate(x,score).mean()-metrics['ndcg'])<1e-9
        top=positions(x,score)<=10
        c=x.target.to_numpy()==3
        metrics['contacts_added']=int((c & top & ~topbase).sum())
        metrics['contacts_lost']=int((c & ~top & topbase).sum())
        result.append(dict(model=name,**metrics))
        out[name]=score
    out.to_parquet(CACHE/'control_predictions.parquet',index=False)
    pd.DataFrame(result).to_csv(OUT/'control_day4.csv',index=False)
    print(pd.DataFrame(result).to_string(index=False),flush=True)

def submit(names):
    from pack_submission import pack_submission,align_predictions
    configs=json.loads((OUT/'choices.json').read_text('utf8'))
    configs={k:configs[k] for k in names}
    x=read('test')
    base,other=baseline(x,'test')
    pos=positions(x,base)
    ranks=train_ranks(x,range(5),configs,'test')
    gc.collect()
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=e.KEY,dtype='string',keep_default_na=False)
    template=pd.read_csv(ROOT/'sample_submission.csv',usecols=e.KEY,dtype='string',keep_default_na=False)
    pair=x[e.KEY].astype('string')
    original=(RATIO/'blend_pos20_weight20_submission/submission-top10.txt').read_text('ascii')
    assert pack_submission(align_predictions(keys,pair.assign(score=base)))==original
    for name,c in configs.items():
        if c['model'] in ('Full','Pos20'):
            raise ValueError('Нужны отдельные тестовые скоры ' + c['model'])
        score=score_model(x,base,pos,ranks,c,other)
        # Целые места устраняют ошибки округления при записи и чтении CSV.
        order=positions(x,score)
        sub=align_predictions(template,pair.assign(score=-order))
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        sub.to_csv(folder/'submission.csv',index=False)
        loaded=pd.read_csv(folder/'submission.csv',dtype=dict.fromkeys(e.KEY,'string'),keep_default_na=False)
        packed=pack_submission(align_predictions(keys,loaded))
        assert packed.splitlines()[:2]==original.splitlines()[:2]
        (folder/'submission-top10.txt').write_text(packed,encoding='ascii')
        print(name,len(sub),len(packed),'changed top10 slots',int(((order<=10)&(pos>10)).sum()))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['choose','control','submit'])
    parser.add_argument('names',nargs='*')
    args=parser.parse_args()
    if args.stage=='choose': choose()
    elif args.stage=='control': control()
    else: submit(args.names or ['balanced'])

