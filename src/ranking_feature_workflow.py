"""Composable feature blocks and chronological auxiliary predictions."""
import numpy as np
import pandas as pd

from ranking_experimental_features import (
    GROUP_VALUES, CoreHistoryFeatures, HistoricalFeatures, SemanticFeatures, TextFeatures, _positive_price_bins,
    complete_search_batches, cross_features, group_features, history_keys,
    normalize_text, numeric_features, text_context,
)

BLOCKS = ("pctr_group","lexical","behavior","price_context","historical","semantic","cross","stacking","raw_price","lexical_core","behavior_core","historical_core")


def is_price(name):
    return name.startswith(("price_", "log_price","item_age_", "item_is_new_", "item_is_old_",
                             "location_", "group_price_", "group_unique_","group_zero_","group_new_","group_location_")) or name.startswith("price_vs_location")


def is_behavior(name):
    return name.startswith(("user_", "has_price_history"))


def _stacking_design(rows):
    x=rows[["pctr","price","item_age_days","user_known","user_history_present",
            "user_views_7d","user_item_views_7d","user_logcat_views_7d",
            "user_item_hours_since_view","user_logcat_hours_since_view",
            "price_vs_user_logcat_median_7d"]].astype("float32")
    q,t=(normalize_text(rows[name]).fillna("") for name in ("query","title"))
    x["text_query_len"]=q.str.len().astype("float32")
    x["text_title_len"]=t.str.len().astype("float32")
    x["text_exact"]=[float(a==b) if a and b else np.nan for a,b in zip(q,t)]
    x["text_coverage"]=[len(set(a.split())&set(b.split()))/len(set(a.split())) if a and b else np.nan
                        for a,b in zip(q,t)]
    return x


def stacking_predictions(reference, destination, seed=42, threads=6):
    from catboost import CatBoostClassifier, CatBoostRegressor
    design=_stacking_design(reference)
    query_design=_stacking_design(destination)
    result=[]
    configs=dict(iterations=80,depth=5,learning_rate=.13,verbose=False,allow_writing_files=False,
                 random_seed=seed,thread_count=threads)
    names=["pred_action_probability","pred_contact_probability","pred_open_only_probability",
           "pred_no_action_probability","pred_expected_target","pred_contact_given_action",
           "pred_contact_two_stage","pred_expected_gain_two_stage","pred_regression_target",
           "pred_text_only_relevance","pred_behavior_only_relevance","pred_tabular_only_relevance"]
    for day, rows in destination.groupby("day",sort=True):
        cutoff=reference["day"].le(day-2)
        y=reference.loc[cutoff,"target"]
        x=design.loc[cutoff]
        xt=query_design.loc[rows.index]
        block=pd.DataFrame(np.nan,index=rows.index,columns=names,dtype="float32")
        positives=y.gt(0)
        if y.nunique()<2:
            result.append(block)
            continue
        def probability(x,y,xt):
            if y.nunique()<2:
                return np.full(len(xt),np.nan)
            return CatBoostClassifier(**configs).fit(x,y).predict_proba(xt)[:,1]
        def expected(x,y,xt):
            model=CatBoostClassifier(**configs).fit(x,y)
            return model.predict_proba(xt)@np.asarray(model.classes_,dtype=int)
        action=probability(x,positives,xt)
        contact=probability(x,y.eq(3),xt)
        conditional=probability(x.loc[positives],y.loc[positives].eq(3),xt)
        multi=CatBoostClassifier(**configs).fit(x,y)
        probabilities=multi.predict_proba(xt)
        classes=np.asarray(multi.classes_,dtype=int)
        block["pred_action_probability"]=action
        block["pred_contact_probability"]=contact
        block["pred_open_only_probability"]=probabilities[:,classes==1].sum(axis=1)
        block["pred_no_action_probability"]=probabilities[:,classes==0].sum(axis=1)
        block["pred_expected_target"]=probabilities@classes
        block["pred_contact_given_action"]=conditional
        block["pred_contact_two_stage"]=action*conditional
        block["pred_expected_gain_two_stage"]=action+2*action*conditional
        block["pred_regression_target"]=CatBoostRegressor(**configs).fit(x,y).predict(xt)
        for tag,cols in (
            ("text",[c for c in x if c.startswith("text_")]),
            ("behavior",[c for c in x if c.startswith("user_") or c.startswith("price_vs_user")]),
            ("tabular",[c for c in x if not c.startswith("text_")]),
        ):
            block[f"pred_{tag}_only_relevance"]=expected(x[cols],y,xt[cols])
        for name,src in (("pred_action_group_rank","pred_action_probability"),
                         ("pred_contact_group_rank","pred_contact_probability"),
                         ("pred_expected_gain_group_rank","pred_expected_target")):
            block[name]=block[src].groupby(rows["search_id"]).rank(ascending=False)
        block["pred_contact_gap_to_best"]=block["pred_contact_probability"].groupby(
            rows["search_id"]).transform("max")-block["pred_contact_probability"]
        result.append(block)
    return pd.concat(result).reindex(destination.index).astype("float32")


class CandidatePipeline:
    def __init__(self, train, enabled, encoder_path=None, cross_path=None, corpus_limit=None):
        self.enabled=set(enabled)
        unknown=self.enabled-set(BLOCKS)
        if unknown:
            raise ValueError(f"Unknown feature blocks: {sorted(unknown)}")
        self.lexical_core="lexical_core" in self.enabled
        self.behavior_core="behavior_core" in self.enabled
        self.historical_core="historical_core" in self.enabled
        if self.historical_core:
            self.enabled.remove("historical_core")
            self.enabled.add("historical")
        if self.lexical_core:
            self.enabled.remove("lexical_core")
            self.enabled.add("lexical")
        if self.behavior_core:
            self.enabled.remove("behavior_core")
            self.enabled.add("behavior")
        self.price_bins=_positive_price_bins(train)
        needs_normalized=self.enabled.intersection(("historical","cross"))
        self.train=history_keys(train,self.price_bins) if needs_normalized else train
        self.history_cache={}
        v=train["user_views_7d"]
        i=train["user_item_views_7d"]
        c=train["user_logcat_views_7d"]
        valid=i.ge(0)&i.le(c)&c.le(v)&v.gt(0)
        self.priors=tuple((counts[valid]/v[valid]).mean() for counts in (i,c))
        quantiles=v.dropna().quantile([.2,.4,.6,.8])
        self.activity_edges=np.r_[-np.inf,np.unique(quantiles.dropna()),np.inf]
        self.text=None
        if self.enabled.intersection(("lexical","semantic","cross")):
            titles=train[["item_id","title"]].dropna(subset=["title"]).drop_duplicates(["item_id","title"])
            if corpus_limit and len(titles)>corpus_limit:
                titles=titles.sample(n=corpus_limit,random_state=42)
            titles=titles.assign(title_norm=normalize_text(titles["title"]))
            corpus=titles.dropna(subset=["title_norm"]).drop_duplicates(["item_id","title_norm"])["title_norm"]
            self.text=TextFeatures(corpus,max_features=30_000 if self.lexical_core else 80_000,
                                   compact=self.lexical_core)
        self.semantic=None
        if self.enabled.intersection(("semantic","cross")) and encoder_path:
            self.semantic=SemanticFeatures(encoder_path,self.train,cross_path)
        if "semantic" in self.enabled and not self.semantic:
            raise ValueError("The semantic block requires a local pretrained encoder.")

    def _blocks(self, rows, day):
        blocks=[]
        want=self.enabled
        if want=={"pctr_group"}:
            numeric=numeric_features(rows,user_priors=self.priors,pctr_only=True)
            group=group_features(rows,rows[["pctr"]])
            return pd.concat([numeric,group],axis=1).drop(columns=[
                "pctr_group_max_diff","pctr_group_median_diff",
            ],errors="ignore")
        numeric=pd.DataFrame(index=rows.index)
        if want.intersection(("pctr_group","price_context","behavior","cross")):
            numeric=numeric_features(rows,user_priors=self.priors,quantile_edges=self.activity_edges)
        text=self.text.transform(rows) if self.text is not None else pd.DataFrame(index=rows.index)
        semantic=self.semantic.transform(rows,text) if self.semantic is not None else pd.DataFrame(index=rows.index)
        history=pd.DataFrame(index=rows.index)
        if want.intersection(("historical","cross")):
            if day not in self.history_cache:
                self.history_cache.clear()
                factory=CoreHistoryFeatures if self.historical_core else HistoricalFeatures
                self.history_cache[day]=factory(self.train,day)
            history=self.history_cache[day].transform(history_keys(rows,self.price_bins))
        source=pd.concat([rows,numeric,text,semantic,history],axis=1)
        names=tuple(name for name in GROUP_VALUES if (
            "cross" in want or ("pctr_group" in want and name=="pctr")
            or ("price_context" in want and name in {"price","item_age_days"})
            or ("behavior" in want and name.startswith("user_"))
            or ("lexical" in want and name.startswith(("bm25_","tfidf_")))
            or ("semantic" in want and name.startswith(("embedding_","cross_encoder_")))
        ))
        grouped=group_features(rows,source,names)
        context=text_context(rows,pd.concat([text,semantic],axis=1))
        if "pctr_group" in want:
            blocks.append(numeric.loc[:,numeric.columns.str.startswith("pctr_")])
            blocks.append(grouped.loc[:,grouped.columns.str.startswith("pctr_")].drop(
                columns=["pctr_group_max_diff","pctr_group_median_diff"],errors="ignore"))
        if "price_context" in want:
            blocks.extend([part[[name for name in part if is_price(name)]] for part in (numeric,grouped)])
            blocks.append(context)
        if "behavior" in want:
            candidates=pd.concat([part[[name for name in part if is_behavior(name)]]
                                  for part in (numeric,grouped)],axis=1)
            if self.behavior_core:
                keep=[name for name in candidates if "_group_" not in name
                      or name.endswith(("_group_rank_desc","_group_percentile","_group_max_diff"))]
                candidates=candidates[keep]
            blocks.append(candidates)
        if "lexical" in want:
            names=[name for name in grouped if name.startswith(("bm25_","tfidf_"))]
            if self.lexical_core:
                names=[name for name in names if name.endswith(("_group_rank_desc","_group_max_diff",
                                                                "_group_zscore","_group_percentile"))]
            blocks.extend([text,grouped[names],context])
        if "historical" in want:
            blocks.append(history)
            for name in ("item_contact_rate_smooth_all_time","item_action_rate_smooth_all_time",
                         "item_impressions_count_all_time"):
                blocks.append(history[name].groupby(rows["search_id"],sort=False).rank(
                    ascending=False).rename(name+"_group_rank"))
        if "semantic" in want:
            blocks.extend([semantic,grouped.loc[:,grouped.columns.str.startswith(("embedding_","cross_encoder_"))],context])
        if "cross" in want:
            blocks.append(cross_features(pd.concat([source,grouped],axis=1)))
        features=pd.concat(blocks,axis=1) if blocks else pd.DataFrame(index=rows.index)
        return features.loc[:,~features.columns.duplicated()]

    def transform(self, rows, max_rows=25_000, column_filter=None):
        parts=[]
        if self.enabled != {"stacking"}:
            for day, batch in rows.groupby("day",sort=True):
                for block in complete_search_batches(batch, max_rows=max_rows):
                    values=self._blocks(block,day)
                    if column_filter is not None:
                        values=values[[name for name in values if column_filter(name)]]
                    parts.append(values)
        features=pd.concat(parts).reindex(rows.index) if parts else pd.DataFrame(index=rows.index)
        if "raw_price" in self.enabled:
            features["raw_price"] = rows["price"].astype("float32")
        if "stacking" in self.enabled:
            features=pd.concat([features,stacking_predictions(self.train,rows)],axis=1)
        return features


def fit_ranker(train_x, train_rows, valid_x, eval_rows, categoricals, *, seed=42):
    from catboost import CatBoostRanker,Pool
    train_order=train_rows["search_id"].sort_values(kind="stable").index
    valid_order=eval_rows["search_id"].sort_values(kind="stable").index
    train_pool=Pool(train_x.loc[train_order],train_rows.loc[train_order,"target"],
                    group_id=train_rows.loc[train_order,"search_id"].astype(str),
                    cat_features=categoricals)
    valid_pool=Pool(valid_x.loc[valid_order],
                    group_id=eval_rows.loc[valid_order,"search_id"].astype(str),
                    cat_features=categoricals)
    model=CatBoostRanker(
        loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
        iterations=100,depth=7,learning_rate=.22,l2_leaf_reg=.0863342355058541,
        random_seed=seed,thread_count=6,allow_writing_files=False,verbose=False,
    )
    model.fit(train_pool)
    scores=pd.Series(model.predict(valid_pool),index=valid_order).reindex(eval_rows.index).to_numpy()
    return model,scores
