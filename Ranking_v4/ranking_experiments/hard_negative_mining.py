"""Compare hard negatives with full data and a size-matched random control."""
import numpy as np
import pandas as pd
from ranking_experiment_common import (setup, fold, fit, predict, report, raw, pooled,
                                      external_reference, export)

RATIOS = [.25, .50, .75]


def order_negatives(train, hard):
    """Prioritize negatives with high pCTR and text relevance within each search."""
    neg = train.loc[train.target.eq(0), ['search_id']].copy()
    rng = np.random.default_rng(42)
    neg['random'] = rng.random(len(neg))
    neg['priority'] = neg.random
    if hard:
        x = train.loc[neg.index]
        columns = ['pctr_rank','char_cosine_pct','semantic_cosine_pct','bm25_score_pct']
        relevance = .4*x[columns[0]].fillna(.5) + .2*x[columns[1:]].fillna(.5).sum(axis=1)
        # Mix the relevance order with a lower-priority uniform order.
        priority = neg.assign(relevance=relevance).sort_values(['relevance','random'],ascending=False)
        hard_rank = priority.groupby('search_id',sort=False).cumcount()
        explorer = neg.sort_values('random').groupby('search_id',sort=False).cumcount()
        hard_position = hard_rank.reindex(neg.index).to_numpy()
        uniform_position = explorer.reindex(neg.index).to_numpy()
        neg['priority'] = -np.minimum((4*hard_position)//3, 4*uniform_position+3)
    return neg.sort_values(['priority','random'],ascending=False).groupby('search_id',sort=False).cumcount()


def sample(train, order, fraction):
    count = order.groupby(train.search_id).transform('size')
    budget = np.ceil(count*fraction).astype(int)
    keep = train.target.gt(0)
    keep.loc[order.index] = order.lt(budget)
    result = train.loc[keep]
    assert result.target.gt(0).sum()==train.target.gt(0).sum()
    assert result.search_id.nunique()==train.search_id.nunique()
    return result


def weighted_run(out):
    records = {}
    candidates = [1., 1.25, 1.5, 2.]
    chosen = None
    for day in [2,3,4]:
        train, valid = fold(day)
        records.update({(day,name):m for name,m in external_reference(valid,day).items()})
        order = order_negatives(train, hard=True)
        sizes = order.groupby(train.search_id).transform('size')
        hard = order.index[order.lt(np.ceil(.25*sizes))]
        factors = candidates if day<4 else sorted({1.,chosen})
        for weight in factors:
            w = np.ones(len(train),dtype='float32')
            w[hard] = weight
            name = f'weight_{weight:.2f}'
            model = fit(train, None if weight==1 else w)
            a,b = predict(model,train),predict(model,valid)
            records[day,name] = raw(valid,b)
            report(out,name,day,train,valid,a,b,'all_active',
                   {'hard_weight':weight,'selected_hard_negatives':len(hard)})
            del model
        if day==3:
            chosen = max(candidates[1:],key=lambda w:pooled([records[d,f'weight_{w:.2f}'] for d in [2,3]])['ndcg'])
            print('Вес зафиксирован по дням 2–3',chosen,flush=True)
    export(out,records,{'hard_weight':chosen})


def main():
    out, weighted = setup('hard_negative_mining', weighted_option=True)
    if weighted:
        return weighted_run(out)
    records = {}
    train_sizes = []
    choice = None
    for day in [2,3,4]:
        train, valid = fold(day)
        records.update({(day,name):m for name,m in external_reference(valid,day).items()})
        ratios = RATIOS if day<4 else [choice]
        orders = {kind:order_negatives(train,kind=='hard') for kind in ['hard','random']}
        runs = [('global',train)]
        for r in ratios:
            for kind,order in orders.items():
                runs.append((f'{kind}_{r:.2f}',sample(train,order,r)))
        for name,rows in runs:
            model = fit(rows)
            a,b = predict(model,train),predict(model,valid)
            records[day,name] = raw(valid,b)
            report(out,name,day,train,valid,a,b,name,{'fit_rows':len(rows)})
            train_sizes.append(dict(day=day,model=name,rows=len(rows),positives=int(rows.target.gt(0).sum()),
                                    negatives=int(rows.target.eq(0).sum())))
            del model
        if day==3:
            choice=max(RATIOS,key=lambda r:pooled([records[d,f'hard_{r:.2f}'] for d in [2,3]])['ndcg'])
            print('Доля нулей зафиксирована по дням 2–3',choice,flush=True)
    pd.DataFrame(train_sizes).to_csv(out/'fit_sizes.csv',index=False)
    export(out,records,{'hard_fraction':choice})

if __name__=='__main__':
    main()

