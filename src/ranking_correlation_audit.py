"""Train-only correlation audit with exact Spearman inside each search."""
from pathlib import Path
import gc
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from ranking_experimental_features import (
    HistoricalFeatures, SemanticFeatures, TextFeatures, _positive_price_bins,
    complete_search_batches, cross_features, group_features, history_keys,
    normalize_text, numeric_features, text_context,
)
from ranking_feature_workflow import stacking_predictions


def sample_searches(rows, limit=2000, seed=42):
    counts=rows.groupby(["day","search_id"],sort=False).size().rename("size").reset_index()
    sizes=pd.cut(counts["size"],[0,10,25,50,100,np.inf],labels=False)
    allocations=counts.groupby(["day",sizes],sort=True).size()
    if len(counts)<=limit:
        return rows
    target=allocations*limit/len(counts)
    n=target.astype(int)
    n.loc[(target-n).nlargest(limit-int(n.sum())).index]+=1
    selected=[]
    for key, group in counts.groupby(["day",sizes],sort=True):
        count=int(n.loc[key])
        if count:
            selected.extend(group.sample(n=count,random_state=seed)["search_id"].tolist())
    result=rows.loc[rows["search_id"].isin(selected)]
    assert result["search_id"].nunique()==limit
    return result


def build_audit_features(train, sample, base_columns, baseline_inputs, fit_baseline_text,
                         work_dir, *, encoder_path=None, cross_path=None, corpus_limit=25_000):
    work_dir=Path(work_dir)
    work_dir.mkdir(parents=True,exist_ok=True)
    titles=train[["item_id","title"]].dropna(subset=["title"]).drop_duplicates()
    titles=titles.sample(n=min(corpus_limit,len(titles)),random_state=42)
    corpus=normalize_text(titles["title"]).dropna().drop_duplicates()
    print(f"Текстовый корпус: {len(corpus):,} уникальных заголовков",flush=True)
    text_pipeline=TextFeatures(corpus)
    base_vectorizer=fit_baseline_text(train[["query","title"]].sample(n=min(60_000,len(train)),random_state=42))
    semantic=SemanticFeatures(encoder_path,train,cross_path) if encoder_path else None
    price_bins=_positive_price_bins(train)
    history=history_keys(train,price_bins)
    del titles
    stacking=stacking_predictions(sample,sample,threads=4)
    v,i,c=(train[col] for col in ("user_views_7d","user_item_views_7d","user_logcat_views_7d"))
    known=i.ge(0)&i.le(c)&c.le(v)&v.gt(0)
    priors=tuple((a[known]/v[known]).mean() for a in (i,c))
    daily_edges=np.r_[-np.inf,np.unique(v.dropna().quantile([.2,.4,.6,.8]).dropna()),np.inf]

    paths=[]
    baseline_columns=None
    for day,full_day in sample.groupby("day",sort=True):
        print(f"День {day}: {len(full_day):,} строк в аудите",flush=True)
        reference=HistoricalFeatures(history,day,destination=history.loc[full_day.index])
        for batch in complete_search_batches(full_day,max_rows=12_000):
            base=baseline_inputs(batch,base_columns,base_vectorizer,train[["day","item_id","target"]])
            baseline_columns=base.columns.tolist()
            direct=numeric_features(batch,user_priors=priors,quantile_edges=daily_edges)
            text=text_pipeline.transform(batch)
            temporal=reference.transform(history.loc[batch.index])
            sem=semantic.transform(batch,text) if semantic is not None else pd.DataFrame(index=batch.index)
            sources=pd.concat([batch,direct,text,temporal,sem],axis=1)
            sources=sources.loc[:,~sources.columns.duplicated()]
            grouped=group_features(batch,sources)
            context=text_context(batch,pd.concat([text,sem],axis=1))
            interactions=cross_features(pd.concat([sources,grouped],axis=1))
            extra=pd.concat([direct,text,temporal,sem,grouped,context,interactions,
                             stacking.loc[batch.index],batch["price"].rename("raw_price")],axis=1)
            merged=pd.concat([base,extra],axis=1)
            merged=merged.loc[:,~merged.columns.duplicated()]
            assert merged.index.equals(batch.index)
            path=work_dir/f"features-{len(paths):03}.pkl"
            merged.to_pickle(path)
            paths.append(path)
        del reference
        gc.collect()
    matrix=pd.concat([pd.read_pickle(p) for p in paths]).reindex(sample.index)
    assert matrix.index.equals(sample.index)
    assert matrix.columns.is_unique
    return matrix,baseline_columns


def _duplicates_and_constants(frame, priority):
    preferred=set(priority)
    completeness=frame.notna().mean()
    ordered=sorted(frame,key=lambda name:(name not in preferred,-completeness[name],name))
    retained=[]
    removed=[]
    hashes={}
    for name in ordered:
        values=frame[name]
        if values.nunique(dropna=False)<=1:
            removed.append({"removed":name,"kept":None,"reason":"constant_or_missing","rho":np.nan,"groups":0})
            continue
        signature=hashlib.blake2b(pd.util.hash_pandas_object(values,index=False).to_numpy().tobytes()).digest()
        previous=hashes.setdefault(signature,[])
        duplicate=next((key for key in previous if values.equals(frame[key])),None)
        if duplicate is not None:
            removed.append({"removed":name,"kept":duplicate,"reason":"exact_duplicate","rho":1.0,"groups":0})
            continue
        previous.append(name)
        retained.append(name)
    return retained,removed


def _standardized_ranks(values):
    ranks=rankdata(values,axis=0,method="average")
    ranks-=ranks.mean(axis=0)
    denom=np.linalg.norm(ranks,axis=0)
    return np.divide(ranks,denom,out=np.zeros_like(ranks),where=denom>0),denom>0


def _within_group_accumulate(values, sums, weights, counts, min_pairs):
    n=values.shape[0]
    if n<min_pairs:
        return
    finite=np.isfinite(values)
    usable=finite.sum(axis=0)>=min_pairs
    low=np.min(values,axis=0,where=finite,initial=np.inf)
    high=np.max(values,axis=0,where=finite,initial=-np.inf)
    columns=np.flatnonzero(usable&(high>low))
    if len(columns)<2:
        return
    masks={}
    for j in columns:
        mask=finite[:,j]
        key=mask.tobytes()
        if key not in masks:
            masks[key]=(mask,[])
        masks[key][1].append(j)
    by_mask=list(masks.values())
    for i,(ma,ca) in enumerate(by_mask):
        for j in range(i,len(by_mask)):
            mb,cb=by_mask[j]
            valid=ma&mb
            support=int(valid.sum())
            if support<min_pairs:
                continue
            ra,ok_a=_standardized_ranks(values[np.ix_(valid,ca)])
            if i==j:
                rb,ok_b=ra,ok_a
            else:
                rb,ok_b=_standardized_ranks(values[np.ix_(valid,cb)])
            if not (ok_a.any() and ok_b.any()):
                continue
            ai=np.asarray(ca)[ok_a]
            bi=np.asarray(cb)[ok_b]
            rho=ra[:,ok_a].T@rb[:,ok_b]
            cell=np.ix_(ai,bi)
            sums[cell]+=rho*(support-1)
            weights[cell]+=support-1
            counts[cell]+=1
            if i!=j:
                cell=np.ix_(bi,ai)
                sums[cell]+=rho.T*(support-1)
                weights[cell]+=support-1
                counts[cell]+=1


def spearman_prune(frame, group_ids, baseline=(), threshold=.93, min_pairs=5, min_groups=30):
    """Average exact pairwise Spearman within searches; weight by valid pairs minus one."""
    assert frame.index.equals(group_ids.index)
    assert group_ids.notna().all()
    initial,removed=_duplicates_and_constants(frame,baseline)
    categorical={"category","location_id","user_type","query_semantic_cluster","title_semantic_cluster"}
    numeric=[key for key in initial if key not in categorical and pd.api.types.is_numeric_dtype(frame[key])]
    values=frame[numeric].to_numpy(dtype="float64",na_value=np.nan)
    p=len(numeric)
    sums=np.zeros((p,p),dtype="float64")
    weights=np.zeros((p,p),dtype="float64")
    counts=np.zeros((p,p),dtype="int32")
    groups=group_ids.groupby(group_ids,sort=False).indices.values()
    with threadpool_limits(limits=1,user_api="blas"):
        for i,ix in enumerate(groups,1):
            _within_group_accumulate(values[ix],sums,weights,counts,min_pairs)
            if i%500==0:
                print(f"Ранги Спирмена: {i:,} выдач",flush=True)
    rho=np.divide(sums,weights,out=np.full_like(sums,np.nan),where=counts>=min_groups)
    np.fill_diagonal(rho,np.nan)
    eligible=np.isfinite(rho).any(axis=1)
    correlations=np.abs(rho)>=threshold
    positions={name:i for i,name in enumerate(numeric)}
    keep=[]
    chosen=[]
    for name in initial:
        idx=positions.get(name)
        linked=[j for j in chosen if idx is not None and correlations[idx,j]]
        if linked:
            j=max(linked,key=lambda k:abs(rho[idx,k]))
            removed.append({"removed":name,"kept":numeric[j],"reason":"spearman",
                            "rho":rho[idx,j],"groups":int(counts[idx,j])})
        else:
            keep.append(name)
            if idx is not None:
                chosen.append(idx)
    assert not correlations[np.ix_(chosen,chosen)].any()
    verified_pairs=np.isfinite(rho[np.ix_(chosen,chosen)]).sum()//2
    possible_pairs=len(chosen)*(len(chosen)-1)//2
    summary=pd.Series({
        "features_input":frame.shape[1],"constant_or_all_missing":sum(x["reason"]=="constant_or_missing" for x in removed),
        "exact_duplicates":sum(x["reason"]=="exact_duplicate" for x in removed),
        "removed_by_spearman":sum(x["reason"]=="spearman" for x in removed),
        "features_retained":len(keep),"retained_with_spearman_coverage":sum(eligible[j] for j in chosen),
        "retained_without_spearman_coverage":sum(not eligible[j] for j in chosen),
        "retained_categories_or_non_numeric":len(keep)-len(chosen),
        "retained_numeric_pairs_tested":verified_pairs,
        "retained_numeric_pairs_below_support":possible_pairs-verified_pairs,
    })
    exclusions=pd.DataFrame(removed,columns=["removed","kept","reason","rho","groups"])
    linked=set(exclusions["removed"])
    assert len(keep)+len(exclusions)==frame.shape[1] and not linked.intersection(keep)
    return keep,exclusions,summary
