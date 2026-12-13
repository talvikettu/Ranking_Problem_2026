"""Train three category specialists and select their blend weights on days 2–3."""
import json
import pandas as pd
from ranking_experiment_common import (setup, fold, fit, predict, report, raw, pooled,
                                      fraction, external_reference, export)

# Grouping by the most frequent day-0 queries in each category.
DOMAINS = {'apparel': [27,29], 'auto_parts': [10], 'electronics': [31,32,84,97,98,101]}
WEIGHTS = [0., .25, .50, .75, 1.]
assert len(set(sum(DOMAINS.values(),[]))) == sum(map(len,DOMAINS.values()))


def main():
    out = setup('category_rankers')
    records, slices = {}, {}
    tables, picks = [], {}
    for day in [2,3,4]:
        train,valid = fold(day)
        records.update({(day,name):m for name,m in external_reference(valid,day).items()})
        model = fit(train)
        ta,va = predict(model,train),predict(model,valid)
        report(out,'global',day,train,valid,ta,va)
        records[day,'global'] = raw(valid,va)
        gtr,gva = fraction(train,ta),fraction(valid,va)
        del model
        if day<4:
            routed_va = {w:gva.copy() for w in WEIGHTS}
        else:
            local_va = gva.copy()
            local_tr = gtr.copy()
            specialist_scores = {}
        for domain,codes in DOMAINS.items():
            a,b = train.category.isin(codes).to_numpy(),valid.category.isin(codes).to_numpy()
            tr,v = train.loc[a].reset_index(drop=True),valid.loc[b].reset_index(drop=True)
            assert tr.groupby('search_id').item_id.transform('size').eq(tr.search_size).all()
            assert v.groupby('search_id').item_id.transform('size').eq(v.search_size).all()
            expert = fit(tr)
            p,q = predict(expert,tr),predict(expert,v)
            report(out,domain,day,tr,v,p,q,domain,{'categories':codes})
            p,q = fraction(tr,p),fraction(v,q)
            for w in WEIGHTS:
                s=(1-w)*gva[b]+w*q
                slices[day,domain,w] = raw(v,s)
                tables.append(dict(day=day,domain=domain,weight=w,**pooled([slices[day,domain,w]])))
                if day<4:
                    routed_va[w][b]=s
            if day==4:
                specialist_scores[domain]=q
                w=picks[domain]
                local_va[b]=(1-w)*gva[b]+w*q
                local_tr[a]=(1-w)*gtr[a]+w*p
            del expert
        if day<4:
            for w in WEIGHTS:
                # These are routing weights, so no additional training is performed.
                records[day,f'route_{w:.2f}']=raw(valid,routed_va[w])
            if day==3:
                picks = {g:max(WEIGHTS,key=lambda w:pooled([slices[d,g,w] for d in [2,3]])['ndcg'])
                         for g in DOMAINS}
                common = max(WEIGHTS,key=lambda w:pooled([records[d,f'route_{w:.2f}'] for d in [2,3]])['ndcg'])
                print('Веса по дням 2–3',picks,'общий вес',common,flush=True)
        else:
            records[day,'category_selected']=raw(valid,local_va)
            report(out,'category_selected',day,train,valid,local_tr,local_va,
                   'by_category',{'weights':picks,'categories':DOMAINS})
            for w in [common,1.]:
                pred = gva.copy()
                for domain,codes in DOMAINS.items():
                    mask=valid.category.isin(codes).to_numpy()
                    # Reuse selected inference predictions, stored by category.
                    pred[mask]=(1-w)*gva[mask]+w*specialist_scores[domain]
                records[day,f'route_{w:.2f}']=raw(valid,pred)
        if day==3:
            (out/'choice_before_day4.json').write_text(json.dumps(
                dict(weights=picks,common=common,categories=DOMAINS),indent=2),encoding='utf8')
    pd.DataFrame(tables).to_csv(out/'category_slices.csv',index=False)
    export(out,records,dict(weights=picks,common=common,categories=DOMAINS))

if __name__=='__main__':
    main()

