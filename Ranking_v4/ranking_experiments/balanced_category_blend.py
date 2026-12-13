"""Blend Balanced with category ranks, keeping its first five positions."""
import itertools
import json
import numpy as np
import pandas as pd

from ranking_experiment_common import (
    ROOT, prep, setup, fold, fit, predict, report, raw, pooled, fraction, baseline, Eval,
)
from select_recall import positions, combine
import recall_models

WEIGHTS = (0., .15, .30, .50)
DOMAINS = ('apparel', 'auto_parts', 'electronics')


def balanced(x, day, out):
    base,_ = baseline(x,day)
    cache = prep.CACHE
    path = cache/('control_rank_contact.npy' if day==4 else f'trialcontact_{day}.npy')
    if path.exists():
        cached = np.load(path,allow_pickle=False)
        contact = cached if day==4 else fraction(x,cached)
    else:
        recall_models.CACHE = cache
        recall_models.OUT = out
        days = list(range(day-1))
        config = json.loads((ROOT/'Ranking_v4/contacts/choices.json').read_text('utf8'))
        params = config['balanced']['trials']['contact']
        clf = recall_models.fit(recall_models.dataset(days,contact_only=True),params)
        pred = predict(clf,x)
        recall_models.TrainAudit(days).log(clf,'contact','balanced_reconstruction',params,
                                          day,raw(x,pred),contact=True)
        contact = fraction(x,pred)
    result = combine(base,positions(x,base),contact,.3,5)
    if day==4:
        assert abs(raw(x,result)['ndcg']-.29705399989743325)<1e-10
        file=cache/'control_predictions.parquet'
        if file.exists():
            saved = pd.read_parquet(file,columns=prep.e.KEY+['balanced'])
            assert saved[prep.e.KEY].equals(x[prep.e.KEY])
            assert np.array_equal(result,saved.balanced.to_numpy())
    return result


def variants(x, reference, category_pred, weight):
    if weight==0:
        return reference
    preserve = positions(x,reference)
    new = combine(fraction(x,reference),preserve,category_pred,weight,5)
    # A percentile converts the old scale for blending. Preserve original tie order at zero weight.
    assert np.array_equal(positions(x,new)[preserve<=5],preserve[preserve<=5])
    return new


def evaluate_fold(out, day, category_config, picked=None):
    tr, va = fold(day)
    ref = balanced(va, day, out)
    base_metric = raw(va,ref)
    global_model=fit(tr)
    t,v=predict(global_model,tr),predict(global_model,va)
    report(out,'global',day,tr,va,t,v)
    del global_model
    domain_stats = {}
    candidate = ref.copy()
    for domain in DOMAINS:
        codes=category_config['categories'][domain]
        i,j=tr.category.isin(codes).to_numpy(),va.category.isin(codes).to_numpy()
        left,right=tr.loc[i].reset_index(drop=True),va.loc[j].reset_index(drop=True)
        for part in (left,right):
            assert part.groupby('search_id').item_id.transform('size').eq(part.search_size).all()
        model=fit(left)
        p,q=predict(model,left),predict(model,right)
        report(out,domain,day,left,right,p,q,domain,{'categories':codes})
        del model
        w=category_config['weights'][domain]
        category_score=(1-w)*fraction(right,v[j])+w*fraction(right,q)
        current=raw(right,ref[j])
        for weight in (WEIGHTS if picked is None else sorted({0.,picked[domain]})):
            pred=variants(right,ref[j],category_score,weight)
            stats=raw(right,pred)
            domain_stats[domain,weight]=stats
            if picked is not None and weight==picked[domain]:
                candidate[j]=pred
        print(day,domain,'baseline',round(current['ndcg'],6),flush=True)
    if picked is not None:
        assert np.array_equal(positions(va,candidate)[positions(va,ref)<=5],
                              positions(va,ref)[positions(va,ref)<=5])
        return va,ref,candidate,domain_stats
    return base_metric,domain_stats


def combine_stats(base, domains, weights):
    output=base.copy()
    for domain,w in zip(DOMAINS,weights):
        before,after=domains[domain,0.],domains[domain,w]
        output['ndcg'] += (after['ndcg']-before['ndcg'])*before['groups']/output['groups']
        for k in ('contacts','opens','gain','hit'):
            output[k]+=after[k]-before[k]
    return output


def choose(dev,out):
    results=[]
    for weights in itertools.product(WEIGHTS,repeat=len(DOMAINS)):
        scores=[combine_stats(*dev[d],weights) for d in (2,3)]
        row=dict(zip(DOMAINS,weights))
        results.append(dict(**row,**pooled(scores),day2_ndcg=scores[0]['ndcg'],
                            day3_ndcg=scores[1]['ndcg']))
    grid=pd.DataFrame(results)
    base=grid.iloc[0]
    eligible=grid[grid.contacts.ge(base.contacts) & grid.gain.ge(base.gain)].copy()
    eligible['sum_weights']=eligible[list(DOMAINS)].sum(axis=1)
    best=eligible.sort_values(['ndcg','contacts','gain','sum_weights'],
                              ascending=[False,False,False,True]).iloc[0]
    grid.to_csv(out/'weight_grid_days23.csv',index=False)
    chosen={d:float(best[d]) for d in DOMAINS}
    (out/'choice.json').write_text(json.dumps(chosen,indent=2),encoding='utf8')
    pd.DataFrame([base,best],index=['Balanced','Combined']).to_csv(out/'selection.csv',index_label='model')
    print('Зафиксированы веса',chosen,flush=True)
    return chosen


def control_scores(out,x,ref,mix,domains):
    rows=[dict(model=name,**pooled([raw(x,s)])) for name,s in [('Balanced',ref),('Combined',mix)]]
    pd.DataFrame(rows).to_csv(out/'control_day4.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    pd.DataFrame([dict(domain=domain,weight=w,**pooled([m]))
                  for (domain,w),m in domains.items()]).to_csv(out/'control_categories.csv',index=False)
    ev=Eval(x)
    a,b=ev.top(ref),ev.top(mix)
    values=np.stack([(ev.dcg(b)-ev.dcg(a))/ev.ideal,
                     (b==3).sum(1)-(a==3).sum(1),
                     b.sum(1)-a.sum(1)],axis=1)
    contacts=np.bincount(ev.row,weights=ev.y==3,minlength=len(a))
    gain=np.bincount(ev.row,weights=ev.y,minlength=len(a))
    scale=np.column_stack([np.ones(len(a)),contacts,gain])
    rng=np.random.default_rng(42)
    boot=[]
    for _ in range(50):
        ix=rng.integers(len(a),size=(50,len(a)))
        boot.append(values[ix].sum(1)/scale[ix].sum(1))
    limits=np.quantile(np.concatenate(boot),[.025,.975],axis=0)
    pd.DataFrame(dict(metric=['ndcg','contact_recall','target_recall'],
                      delta=values.sum(0)/scale.sum(0),low95=limits[0],high95=limits[1])).to_csv(
                          out/'paired_intervals.csv',index=False)
    print('Изменились выдачи',x.search_id[(positions(x,ref)<=10)!=(positions(x,mix)<=10)].nunique())


def main():
    out=setup('balanced_category_blend')
    config=json.loads((ROOT/'outputs/ranking_experiments/category/choice.json').read_text('utf8'))
    dev={d:evaluate_fold(out,d,config) for d in (2,3)}
    choice=choose(dev,out)
    x,a,b,slices=evaluate_fold(out,4,config,choice)
    control_scores(out,x,a,b,slices)


if __name__=='__main__':
    main()

