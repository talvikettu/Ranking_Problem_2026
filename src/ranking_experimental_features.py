"""Candidate features for search ranking. A complete search is the unit of work."""
from collections import Counter, OrderedDict
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

KEYS = ["search_id", "item_id"]
HOURS = (24, 48, 72, 168)
GROUP_VALUES = (
    "pctr", "price", "item_age_days", "user_item_views_7d", "user_logcat_views_7d",
    "user_logcat_view_share_7d", "user_item_hours_since_view", "user_logcat_hours_since_view",
    "price_vs_user_logcat_median_7d", "user_logcat_median_view_price_7d", "bm25_score",
    "bm25_lemmatized_score", "bm25_char_score", "tfidf_word_cosine", "tfidf_char_3_5_cosine",
    "embedding_cosine_similarity", "cross_encoder_score", "user_item_interest_72h",
    "user_logcat_interest_72h", "user_price_abs_distance",
)


def numeric_frame(features, index):
    return pd.DataFrame(features, index=index).astype("float32").replace([np.inf, -np.inf], np.nan)


def safe_ratio(a, b):
    return a / b.where(b.ne(0))


def log_positive_ratio(a, b):
    return np.log(a.where(a.gt(0)) / b.where(b.gt(0)))


def known_flag(condition, known):
    return condition.astype("float32").where(known)


def normalize_text(values):
    return (values.str.normalize("NFKC").str.casefold()
            .str.replace("ё", "е", regex=False).str.replace("[скрыто]", " ", regex=False)
            .str.replace(r"[\W_]+", " ", regex=True).str.strip().replace("", pd.NA))


def group_features(rows, block, names=GROUP_VALUES, *, compact=False):
    index, search = rows.index, rows["search_id"]
    result = {}
    for name in names:
        if name not in block:
            continue
        x = block[name]
        grouped = x.groupby(search, sort=False)
        valid = grouped.transform("count")
        if compact:
            rank = grouped.rank(method="average")
            relative_rank = safe_ratio(rank - 1, valid - 1).mask(valid.eq(1), 1)
            result[f"{name}_group_percentile"] = relative_rank.where(x.notna())
            result[f"{name}_group_median_diff"] = x - grouped.transform("median")
            continue
        low, high = grouped.transform("min"), grouped.transform("max")
        mean, median = grouped.transform("mean"), grouped.transform("median")
        spread = grouped.transform("std", ddof=0)
        q = grouped.quantile([.25, .75]).unstack()
        iqr = search.map(q[.75] - q[.25])
        active = high.ne(low) | valid.eq(1)
        asc = grouped.rank(method="average").where(active)
        desc = grouped.rank(method="average", ascending=False).where(active)
        percentile = safe_ratio(asc - 1, valid - 1).where(valid.ne(1), .5).where(x.notna())
        result.update({
            f"{name}_group_rank_asc": asc, f"{name}_group_rank_desc": desc,
            f"{name}_group_percentile": percentile,
            f"{name}_group_mean_diff": x - mean, f"{name}_group_median_diff": x - median,
            f"{name}_group_max_diff": high - x, f"{name}_group_min_diff": x - low,
            f"{name}_group_zscore": safe_ratio(x - mean, spread).mask(spread.eq(0) & x.notna(), 0),
            f"{name}_group_minmax": safe_ratio(x - low, high - low).mask(high.eq(low) & x.notna(), 0),
            f"{name}_group_robust_zscore": safe_ratio(x - median, iqr).mask(iqr.eq(0) & x.eq(median), 0),
            f"{name}_group_is_max": known_flag(x.eq(high), x.notna()),
            f"{name}_group_is_min": known_flag(x.eq(low), x.notna()),
            f"{name}_group_top3": known_flag(desc.le(3), desc.notna()),
            f"{name}_group_top10": known_flag(desc.le(10), desc.notna()),
            f"{name}_group_missing_share": 1 - valid / grouped.transform("size"),
        })
        if name not in {"price_vs_user_logcat_median_7d", "cross_encoder_score", "embedding_cosine_similarity"}:
            for label, reducer in (("mean", mean), ("median", median)):
                result[f"{name}_group_{label}_ratio"] = x.where(x.ge(0)) / reducer.where(reducer.gt(0) & low.ge(0))
        if name in {"price", "item_age_days", "user_item_hours_since_view",
                    "user_logcat_hours_since_view", "user_price_abs_distance"}:
            result[f"{name}_group_bottom3"] = known_flag(asc.le(3), asc.notna())
            result[f"{name}_group_bottom10"] = known_flag(asc.le(10), asc.notna())
    return numeric_frame(result, index)


def numeric_features(rows, *, user_priors, quantile_edges=(), pctr_probability=True, pctr_only=False):
    key = rows["search_id"]
    p, price, age = (rows[name] for name in ("pctr", "price", "item_age_days"))
    pg = p.groupby(key, sort=False)
    pp = p.where(p.ge(0))
    ptop = pg.rank(method="first", ascending=False)
    max_p = pg.transform("max")
    second = p.where(ptop.eq(2)).groupby(key, sort=False).transform("max")
    threshold = p.where(ptop.eq(10)).groupby(key, sort=False).transform("max")
    top3 = p.where(ptop.le(3)).groupby(key, sort=False).transform("mean")
    top10 = p.where(ptop.le(10)).groupby(key, sort=False).transform("mean")
    p_sorted = rows[["search_id", "pctr"]].dropna().drop_duplicates().sort_values(["search_id", "pctr"])
    p_sorted["next"] = p_sorted.groupby("search_id", sort=False)["pctr"].diff()
    p_sorted["previous"] = -p_sorted.groupby("search_id", sort=False)["pctr"].diff(-1)
    neighbors = rows[["search_id","pctr"]].join(p_sorted.set_index(["search_id","pctr"])[["next","previous"]],
                                                  on=["search_id","pctr"], validate="many_to_one")
    pg_min = pg.transform("min")
    pquant = pg.quantile([.25,.75]).unstack()
    pr = price.groupby(key, sort=False)
    positive = price.where(price.gt(0))
    posg = positive.groupby(key, sort=False)
    loc = rows["location_id"]
    result = {
        "pctr_gap_to_second": p - second, "pctr_gap_to_top3_mean": p - top3,
        "pctr_gap_to_top10_mean": p - top10, "pctr_gap_to_top10_threshold": p - threshold,
        "pctr_ratio_to_best": pp / max_p.where(max_p.gt(0) & pg_min.ge(0)),
        "pctr_share": pp / pg.transform("sum").where(lambda x: x.gt(0) & pg_min.ge(0)),
        "pctr_gap_to_next": neighbors["next"], "pctr_gap_to_previous": neighbors["previous"],
        "pctr_higher_items_count": pg.rank(method="min", ascending=False) - 1,
        "pctr_lower_items_count": pg.rank(method="min") - 1,
        "pctr_group_std": pg.transform("std", ddof=0), "pctr_group_iqr": key.map(pquant[.75]-pquant[.25]),
        "pctr_top1_top2_gap": max_p - second, "pctr_top10_mean": top10, "pctr_missing": p.isna(),
        "price_log": np.log1p(price.where(price.ge(0))), "price_missing": price.isna(),
        "price_is_zero": known_flag(price.eq(0), price.notna()),
        "price_is_negative": known_flag(price.lt(0), price.notna()),
        "price_vs_group_median_log": log_positive_ratio(price, posg.transform("median")),
        "price_vs_group_min_log": log_positive_ratio(price, posg.transform("min")),
        "price_vs_group_max_log": log_positive_ratio(price, posg.transform("max")),
        "price_group_cheaper_count": pr.rank(method="min")-1,
        "price_group_expensive_count": pr.rank(method="min", ascending=False)-1,
        "price_group_cheaper_share": safe_ratio(pr.rank(method="min")-1,pr.transform("count")-1),
        "price_group_abs_median_distance": (price - pr.transform("median")).abs(),
        "item_age_log": np.log1p(age.where(age.ge(0))),
        "item_age_bucket": pd.cut(age, [-.0000001,1,3,7,14,30,90,np.inf], labels=False),
        "item_is_newest_in_group": known_flag(age.eq(age.groupby(key).transform("min")),age.notna()),
        "item_is_oldest_in_group": known_flag(age.eq(age.groupby(key).transform("max")),age.notna()),
    }
    if pctr_probability:
        prob = p.where(p.between(0, 1)).clip(1e-6, 1-1e-6)
        result["pctr_logit"] = np.log(prob / (1 - prob))
    if pctr_only:
        return numeric_frame({k:v for k,v in result.items() if k.startswith("pctr_")}, rows.index)
    for h in (1,3,7,14):
        result[f"item_is_new_{h}d"] = known_flag(age.le(h),age.ge(0))
    for h in (30,90):
        result[f"item_is_old_{h}d"] = known_flag(age.gt(h),age.ge(0))
    median = rows["user_logcat_median_view_price_7d"]
    log_price = rows["price_vs_user_logcat_median_7d"]
    similarity = np.exp(-log_price.abs())
    result.update({
        "user_price_abs_distance": log_price.abs(), "user_price_ratio": np.exp(log_price),
        "user_price_difference": price- median.where(median.gt(0)),
        "user_price_is_cheaper":known_flag(log_price.lt(0), log_price.notna()),
        "user_price_is_expensive":known_flag(log_price.gt(0), log_price.notna()),
        "user_price_relative_discount":1-np.exp(log_price),"user_price_similarity":similarity,
        "user_price_is_closest": known_flag(log_price.abs().eq(log_price.abs().groupby(key).transform("min")),log_price.notna()),
        "user_price_history_missing":~median.gt(0), "has_price_history":median.gt(0),
    })
    V,I,C = (rows[x].where(rows[x].ge(0)) for x in ("user_views_7d","user_item_views_7d","user_logcat_views_7d"))
    nested = I.le(C) & C.le(V)
    S = rows["user_logcat_view_share_7d"].where(lambda x:x.between(0,1))
    result.update({
        "user_other_items_views":(V-I).where(nested), "user_other_logcat_views":(V-C).where(nested),
        "user_same_logcat_other_items_views":(C-I).where(nested),
        "user_item_repeated_view":known_flag(I.gt(1),I.notna()),
        "user_item_viewed_before":known_flag(I.gt(0),I.notna()),
        "user_logcat_viewed_before":known_flag(C.gt(0),C.notna()),
        "user_item_view_share":safe_ratio(I,V).where(nested),
        "user_item_logcat_view_share":safe_ratio(I,C).where(nested),
        "user_other_logcat_view_share":1-S,"user_logcat_other_items_share":safe_ratio(C-I,C).where(nested),
        "user_logcat_interest_odds":((C+1)/(V-C+1)).where(nested),
        "user_item_interest_odds":((I+1)/(V-I+1)).where(nested),
        "user_item_share_smoothed":((I+50*user_priors[0])/(V+50)).where(nested),
        "user_logcat_share_smoothed":((C+50*user_priors[1])/(V+50)).where(nested),
    })
    known = rows["user_known"]
    hist = rows["user_history_present"]
    result["user_type"] = np.select(
        [known.eq(0), known.eq(1)&hist.eq(0), known.eq(1)&hist.eq(1)&nested&C.eq(0),
         known.eq(1)&hist.eq(1)&nested&C.gt(0)&I.eq(0), known.eq(1)&hist.eq(1)&nested&I.gt(0)],
        [0,1,2,3,4], default=5,
    )
    if len(quantile_edges) > 1:
        result["user_activity_bucket"] = pd.cut(V, quantile_edges, labels=False, include_lowest=True)
    for name, count in (("views", V), ("item_views", I), ("logcat_views", C)):
        result[f"user_{name}_log"] = np.log1p(count)
        result[f"user_{name}_per_day"] = count / 7
    recencies = {}
    for name, count, share in (("item", I, safe_ratio(I,V).where(nested)), ("logcat",C,S)):
        column = "user_item_hours_since_view" if name=="item" else "user_logcat_hours_since_view"
        t = rows[column].where(rows[column].ge(0))
        recencies[name] = t
        prefix = f"user_{name}"
        result[f"{prefix}_recency_log"] = np.log1p(t)
        result[f"{prefix}_days_since_view"] = t/24
        result[f"{prefix}_recency_missing"] = t.isna()
        for h in HOURS:
            decay=np.exp(-t/h).where(count.ne(0), 0)
            result[f"{prefix}_decay_{h}h"] = decay
            if h != 48:
                result[f"{prefix}_interest_{h}h"] = np.log1p(count)*decay
            if h != 168:
                result[f"{prefix}_viewed_last_{h}h"] = known_flag(t.le(h),t.notna() & count.gt(0))
        result[f"{prefix}_share_decay"] = share * result[f"{prefix}_decay_72h"]
    ti, tc = recencies["item"], recencies["logcat"]
    result["user_recency_diff"] = ti-tc
    result["user_item_is_latest_logcat_view"] = known_flag(ti.eq(tc),ti.notna() & tc.notna())
    ii = I.groupby(key, sort=False)
    rr = ti.groupby(key, sort=False)
    viewed = I.gt(0).groupby(key,sort=False).transform("sum").where(ii.transform("count").gt(0))
    result.update({
        "user_item_is_most_viewed": known_flag(I.eq(ii.transform("max"))&I.gt(0),I.notna()),
        "user_item_is_most_recent": known_flag(ti.eq(rr.transform("min")),ti.notna()),
        "user_group_viewed_items_count":viewed,
        "user_group_viewed_items_share":safe_ratio(viewed,ii.transform("count")),
        "user_group_unseen_items_share":1-safe_ratio(viewed,ii.transform("count")),
        "user_group_max_item_views":ii.transform("max"),
        "user_group_mean_item_views":ii.transform("mean"),
        "user_group_min_recency":rr.transform("min"),
        "user_group_has_viewed_item":known_flag(viewed.gt(0),viewed.notna()),
    })
    result["group_size"]=pr.transform("size")
    result["group_unique_items"]=rows["item_id"].groupby(key,sort=False).transform("nunique")
    result["group_unique_prices"]=pr.transform("nunique")
    result["group_unique_locations"]=loc.groupby(key,sort=False).transform("nunique")
    result["group_size_log"]=np.log1p(result["group_size"])
    result["group_size_le_10"]=result["group_size"]<=10
    result["group_pctr_missing_share"]=1 - pg.transform("count") / result["group_size"]
    result["group_price_missing_share"]=1 - pr.transform("count") / result["group_size"]
    result["group_zero_price_share"]=safe_ratio(price.eq(0).groupby(key).transform("sum"),pr.transform("count"))
    result["group_new_items_share"]=safe_ratio(age.le(7).groupby(key).transform("sum"),age.groupby(key).transform("count"))
    for name in ("min","max","mean","median","std","skew"):
        result[f"group_price_{name}"]=pr.transform(name)
    quant = pr.quantile([.1,.25,.75,.9]).unstack()
    for q in (10,25,75,90):
        result[f"group_price_q{q}"]=key.map(quant[q/100])
    result["group_price_iqr"]=result["group_price_q75"]-result["group_price_q25"]
    result["group_price_range"]=result["group_price_max"]-result["group_price_min"]
    result["group_price_cv"]=result["group_price_std"]/result["group_price_mean"].where(lambda x:x.gt(0))
    result["group_price_max_min_ratio"]=posg.transform("max")/posg.transform("min")
    by_loc=rows["item_id"].groupby([key,loc],sort=False).transform("size")
    result["location_group_count"]=by_loc
    result["location_group_share"]=safe_ratio(by_loc,loc.groupby(key,sort=False).transform("count"))
    unique_loc=rows[["search_id","location_id"]].assign(count=by_loc).dropna().drop_duplicates()
    unique_loc["loc_rank"]=unique_loc.groupby("search_id",sort=False)["count"].rank(ascending=False)
    result["location_group_rank"]=rows[["search_id","location_id"]].join(
        unique_loc.set_index(["search_id","location_id"])[["loc_rank"]],on=["search_id","location_id"],
        validate="many_to_one")["loc_rank"]
    result["location_is_group_mode"]=known_flag(by_loc.eq(by_loc.groupby(key).transform("max")),loc.notna())
    share=result["location_group_share"]
    result["group_dominant_location_share"]=share.groupby(key).transform("max")
    result["group_location_entropy"]=(-np.log(share)/loc.groupby(key).transform("count")).groupby(key).transform("sum",min_count=1)
    local_median=price.groupby([key,loc],sort=False).transform("median")
    result["location_price_median_in_group"]=local_median
    result["price_vs_location_group_median"]=price/local_median.where(local_median.gt(0))
    result["location_pctr_mean_in_group"]=p.groupby([key,loc],sort=False).transform("mean")
    result["pctr_vs_location_group_mean"]=p-result["location_pctr_mean_in_group"]

    density = pd.Series(np.nan, index=rows.index)
    for _, values in positive.dropna().groupby(key, sort=False):
        if len(values) < 2:
            continue
        ordered = np.sort(values.to_numpy())
        k = np.searchsorted(ordered, values*1.1, side="right") - np.searchsorted(ordered, values*.9)
        density.loc[values.index] = (k-1)/(len(values)-1)
    result["price_group_local_density"]=density
    return numeric_frame(result, rows.index)


def _ngrams(tokens,n):
    return set(zip(*(tokens[k:] for k in range(n))))


@lru_cache(maxsize=60_000)
def _tokens(text):
    words = text.split()
    return words, set(words), {w for w in words if w.isdecimal()}, {
        w for w in words if any(c.isalpha() for c in w) and any(c.isdecimal() for c in w)
    }


def _fraction(n,d):
    return n/d if d else np.nan


@lru_cache(maxsize=20_000)
def _lexical_pair(q,t):
    from rapidfuzz import fuzz, distance
    if not q or not t:
        return {}
    qw,qs,qn,qa=_tokens(q)
    tw,ts,tn,ta=_tokens(t)
    overlap=qs&ts
    m=len(overlap)
    covered=[i for i,w in enumerate(tw) if w in qs]
    numbers=qn&tn
    out={
        "token_overlap_count":m,"query_token_coverage":m/len(qs),"title_token_coverage":m/len(ts),
        "token_jaccard":m/len(qs|ts),"token_dice":2*m/(len(qs)+len(ts)),
        "query_unmatched_count":len(qs)-m,"query_unmatched_share":1-m/len(qs),
        "title_extra_words_count":len(ts)-m,"all_query_tokens_matched":m==len(qs),
        "any_query_token_matched":m>0,"exact_text_match":q==t,
        "query_is_substring":q in t,"title_is_substring":t in q,
        "query_first_token_match":qw[0] in ts,"query_last_token_match":qw[-1] in ts,
        "longest_common_substring":distance.LCSseq.similarity(q,t) if q in t or t in q else _longest_common_substring(q,t),
        "longest_common_subsequence":distance.LCSseq.similarity(qw,tw),
        "query_phrase_match":f" {q} " in f" {t} ",
        "title_starts_with_query":tw[:len(qw)]==qw,
        "levenshtein_distance":distance.Levenshtein.distance(q,t),
        "levenshtein_normalized":distance.Levenshtein.normalized_distance(q,t),
        "jaro_winkler_similarity":distance.JaroWinkler.similarity(q,t),
        "fuzzy_ratio":fuzz.ratio(q,t),"fuzzy_partial_ratio":fuzz.partial_ratio(q,t),
        "fuzzy_token_sort_ratio":fuzz.token_sort_ratio(q,t),"fuzzy_token_set_ratio":fuzz.token_set_ratio(q,t),
        "query_numbers_count":len(qn),"title_numbers_count":len(tn),"numeric_overlap_count":len(numbers),
        "numeric_query_coverage":_fraction(len(numbers),len(qn)),
        "numeric_exact_match":qn==tn if qn and tn else np.nan,
        "numeric_mismatch_count":len(qn-tn) if qn else np.nan,
        "numeric_mismatch_flag":bool(qn-tn) if qn else np.nan,
        "numeric_jaccard":_fraction(len(numbers),len(qn|tn)),
        "alphanumeric_overlap":len(qa&ta),"alphanumeric_coverage":_fraction(len(qa&ta),len(qa)),
        "query_title_word_ratio":len(qw)/len(tw),"query_title_char_ratio":len(q)/len(t),
        "query_title_word_diff":len(qw)-len(tw),"query_title_char_diff":len(q)-len(t),
        "title_extra_token_share":(len(ts)-m)/len(ts),
    }
    out["lcs_query_ratio"]=out["longest_common_subsequence"]/len(qw)
    out["query_token_order_match"]=out["longest_common_subsequence"]==len(qw)
    if covered:
        a,b=covered[0],covered[-1]
        out.update(matched_token_first_position=a, matched_token_last_position=b,
                   matched_tokens_span=b-a, matched_tokens_density=len(covered)/(b-a+1))
    best=[max(fuzz.ratio(w,v) for v in ts) for w in qs]
    out["query_avg_best_token_match"]=sum(best)/len(best)
    out["query_min_best_token_match"]=min(best)
    out["transliterated_similarity"]=fuzz.ratio(q.translate(_RU_LATIN),t.translate(_RU_LATIN))
    for n,name in ((2,"bigram"),(3,"trigram")):
        qg,tg=_ngrams(qw,n),_ngrams(tw,n)
        out[f"query_{name}_coverage"]=_fraction(len(qg&tg),len(qg))
        out[f"{name}_jaccard"]=_fraction(len(qg&tg),len(qg|tg))
        qg,tg=_ngrams(q,n),_ngrams(t,n)
        out[f"char_{name}_jaccard"]=_fraction(len(qg&tg),len(qg|tg))
    return out


def _longest_common_substring(q,t):
    # The longest matching window can be tested using hash sets of substrings.
    low, high = 0, min(len(q),len(t))
    while low<high:
        k=(low+high+1)//2
        windows={q[i:i+k] for i in range(len(q)-k+1)}
        if any(t[i:i+k] in windows for i in range(len(t)-k+1)):
            low=k
        else:
            high=k-1
    return low


def _text_description(raw, normalized, prefix):
    import unicodedata
    keys = list(zip(raw.fillna(""),normalized.fillna("")))
    def row(original, norm):
        words=norm.split()
        letters=[c for c in original if c.isalpha()]
        digits=sum(c.isdecimal() for c in norm)
        hidden=original.casefold().count("[скрыто]")
        return {
            "char_count":len(norm), "word_count":len(words),"unique_word_count":len(set(words)),
            "unique_word_share":_fraction(len(set(words)),len(words)),
            "avg_word_length":_fraction(sum(map(len,words)),len(words)),
            "max_word_length":max(map(len,words),default=np.nan),
            "digit_count":digits,"digit_share":_fraction(digits,len(norm)),
            "numeric_token_count":sum(w.isdecimal() for w in words),
            "alphanumeric_count":len(_tokens(norm)[3]),
            "cyrillic_share":_fraction(sum("CYRILLIC" in unicodedata.name(c,"") for c in letters),len(letters)),
            "latin_share":_fraction(sum("LATIN" in unicodedata.name(c,"") for c in letters),len(letters)),
            "uppercase_share":_fraction(sum(c.isupper() for c in letters),len(letters)),
            "punctuation_count":sum(unicodedata.category(c).startswith("P") for c in original),
            "hidden_count":hidden,"has_hidden":hidden>0,"is_empty":not norm,"is_single_word":len(words)==1,
        }
    cache={item:row(*item) for item in set(keys)}
    data=pd.DataFrame([cache[item] for item in keys],index=raw.index,dtype="float32")
    data.loc[raw.isna(),:]=np.nan
    data["is_missing"]=raw.isna()
    return data.add_prefix(prefix+"_")


_RU_LATIN=str.maketrans(dict(zip("абвгдежзийклмнопрстуфхцчшщъыьэюя",
    ("a","b","v","g","d","e","zh","z","i","y","k","l","m","n","o","p","r","s","t","u","f",
     "kh","ts","ch","sh","shch","","y","","e","yu","ya"))))
_WORD_PATTERN=r"(?u)\b\w+\b"


def _sparse_text_rows(estimator, texts):
    codes, unique = pd.factorize(texts, sort=False)
    return estimator.transform(unique)[codes]


def _lexical_core(q,t):
    from rapidfuzz import fuzz
    if not q or not t:
        return {}
    _, qs, qn, qa = _tokens(q)
    _, ts, tn, ta = _tokens(t)
    overlap=len(qs&ts)
    return {
        "token_overlap_count":overlap, "query_token_coverage":overlap/len(qs),
        "title_token_coverage":overlap/len(ts), "token_jaccard":overlap/len(qs|ts),
        "exact_text_match":q==t, "query_phrase_match":f" {q} " in f" {t} ",
        "fuzzy_token_set_ratio":fuzz.token_set_ratio(q,t),
        "numeric_query_coverage":_fraction(len(qn&tn),len(qn)),
        "numeric_mismatch_flag":bool(qn-tn) if qn else np.nan,
        "alphanumeric_coverage":_fraction(len(qa&ta),len(qa)),
    }


class TextFeatures:
    """Corpus statistics use training titles only. Rows are transformed in sparse batches."""

    def __init__(self, corpus, max_features=80_000, compact=False):
        from sklearn.feature_extraction.text import CountVectorizer
        if corpus.empty:
            raise ValueError("No training titles for text vectorizers.")
        self.compact=compact
        self.specs={
            "tfidf_word_cosine":("word",(1,1)), "tfidf_word_bigram_cosine":("word",(1,2)),
            "tfidf_char_2_4_cosine":("char",(2,4)), "tfidf_char_3_5_cosine":("char",(3,5)),
        }
        self.lemmatizer=None
        if compact:
            self.specs={name:self.specs[name] for name in ("tfidf_word_cosine","tfidf_char_3_5_cosine")}
        else:
            try:
                from pymorphy3 import MorphAnalyzer
            except ImportError:
                pass
            else:
                morph=MorphAnalyzer()
                self.lemmatizer=lru_cache(maxsize=100_000)(lambda word:morph.parse(word)[0].normal_form)
                self.specs["tfidf_lemmatized_cosine"]=("word",(1,1))
        self.vectorizers={}
        for name,(analyzer,ngrams) in self.specs.items():
            texts=corpus.map(self._lemma) if "lemmatized" in name else corpus
            self.vectorizers[name]=TfidfVectorizer(
                analyzer=analyzer, ngram_range=ngrams, token_pattern=_WORD_PATTERN,
                max_features=max_features,dtype=np.float32,
            ).fit(texts)
        self.bm25={}
        for name in ("bm25_score","bm25_char_score","bm25_lemmatized_score"):
            if name=="bm25_lemmatized_score" and self.lemmatizer is None:
                continue
            texts=corpus.map(self._lemma) if name=="bm25_lemmatized_score" else corpus
            args={"analyzer":"char","ngram_range":(3,3)} if name=="bm25_char_score" else {}
            estimator=CountVectorizer(token_pattern=_WORD_PATTERN,max_features=max_features,**args)
            counts=estimator.fit_transform(texts)
            df=np.asarray((counts>0).sum(axis=0)).ravel()
            avgdl=np.mean([len(estimator.build_analyzer()(text)) for text in texts])
            self.bm25[name]=(estimator,np.log1p((len(texts)-df+.5)/(df+.5)),avgdl,len(texts))

    def _lemma(self,text):
        return " ".join(self.lemmatizer(w) for w in text.split())

    def transform(self, rows, batch_size=10_000):
        q,t=(normalize_text(rows[name]) for name in ("query","title"))
        qq,tt=q.fillna(""),t.fillna("")
        pair_valid=q.notna()&t.notna()
        pair_text=list(zip(qq,tt))
        pair_features=_lexical_core if self.compact else _lexical_pair
        matches=pd.DataFrame([pair_features(*pair) for pair in pair_text],index=rows.index)
        result={f"query_title_{name}":flag for name,flag in (
            ("both_present",pair_valid),("both_missing",q.isna()&t.isna()),("one_missing",q.isna()^t.isna()))}
        lemmas=None
        if self.lemmatizer is not None:
            lemmas=tuple(x.map({w:self._lemma(w) for w in x.unique()}) for x in (qq,tt))
            lemma_overlap = [_tokens(a)[1] & _tokens(b)[1] for a,b in zip(*lemmas)]
            result["lemmatized_token_coverage"]=[_fraction(len(m),len(_tokens(a)[1])) if a and b else np.nan
                                                  for m,a,b in zip(lemma_overlap,*lemmas)]
            result["lemmatized_jaccard"]=[_fraction(len(m),len(_tokens(a)[1]|_tokens(b)[1])) if a and b else np.nan
                                         for m,a,b in zip(lemma_overlap,*lemmas)]

        for name,est in self.vectorizers.items():
            query,title=lemmas if "lemmatized" in name else (qq,tt)
            values=np.full(len(rows),np.nan,dtype="float32")
            for start in range(0,len(rows),batch_size):
                sl=slice(start,start+batch_size)
                a,b=(_sparse_text_rows(est,x.iloc[sl]) for x in (query,title))
                score=np.asarray(a.multiply(b).sum(axis=1)).ravel()
                values[sl]=np.where((a.getnnz(axis=1)>0)&(b.getnnz(axis=1)>0),score,np.nan)
            result[name]=values

        for name,(est,idf,avgdl,size) in self.bm25.items():
            query,title=lemmas if "lemmatized" in name else (qq,tt)
            values=np.full(len(rows),np.nan,dtype="float32")
            analyzer=est.build_analyzer()
            for start in range(0,len(rows),batch_size):
                sl=slice(start,start+batch_size)
                a,b=(_sparse_text_rows(est,x.iloc[sl]) for x in (query,title))
                terms=a.sign().multiply(b).tocoo()
                length=np.asarray([len(analyzer(text)) for text in title.iloc[sl]])
                norm=1.5*(.25+.75*length/max(avgdl,1e-12))
                weights=idf[terms.col]*terms.data*2.5/(terms.data+norm[terms.row])
                values[sl]=np.where(pair_valid.iloc[sl],np.bincount(terms.row,weights,minlength=b.shape[0]),np.nan)
            result[name]=values

        est,idf,_,size=self.bm25["bm25_score"]
        idf_map={term:idf[pos] for term,pos in est.vocabulary_.items()}
        oov=np.log1p((size+.5)/.5)
        for output, value in _idf_features(pair_text,idf_map,oov).items():
            result[output]=value
        raw_features=[] if self.compact else [_text_description(rows[k],norm,k) for k,norm in (("query",q),("title",t))]
        return numeric_frame(pd.concat([matches,*raw_features,pd.DataFrame(result,index=rows.index)],axis=1),
                             rows.index)


def _idf_features(pairs,vocab,oov):
    features={name:[] for name in ("idf_weighted_query_coverage","matched_tokens_idf_sum",
              "unmatched_tokens_idf_sum","query_max_idf","query_mean_idf",
              "rarest_query_token_matched","matched_token_max_idf")}
    for q,t in pairs:
        qs,ts=_tokens(q)[1],_tokens(t)[1]
        weights={w:vocab.get(w,oov) for w in qs}
        matched=[v for w,v in weights.items() if w in ts]
        total=sum(weights.values())
        maximum=max(weights.values(),default=np.nan)
        vals=(_fraction(sum(matched),total),sum(matched),total-sum(matched),
              maximum,_fraction(total,len(weights)),maximum in matched,max(matched,default=np.nan))
        for name,val in zip(features,vals):
            features[name].append(val if q and t else np.nan)
    return features


HISTORY_KEYS = {
    "item":["item_id"],"query":["query_norm"],"category":["category"],"location":["location_id"],
    "query_item":["query_norm","item_id"],"query_category":["query_norm","category"],
    "query_location":["query_norm","location_id"],"category_location":["category","location_id"],
    "category_price_bin":["category","price_bin"],"query_price_bin":["query_norm","price_bin"],
    "category_item_age_bin":["category","item_age_bin"],"title_normalized":["title_norm"],
    "query_cluster":["query_semantic_cluster"],"query_cluster_item":["query_semantic_cluster","item_id"],
}


def _key_index(rows, keys):
    if len(keys)==1:
        return pd.Index(rows[keys[0]])
    return pd.MultiIndex.from_frame(rows[keys])


def _map_stat(rows, keys, stats):
    values=stats.reindex(_key_index(rows,keys))
    values.index=rows.index
    return values


def _positive_price_bins(train,bins=10):
    price=train["price"].where(train["price"].gt(0)).dropna()
    if not len(price):
        return np.array([-np.inf,np.inf])
    return np.r_[-np.inf,np.unique(price.quantile(np.arange(1,bins)/bins)),np.inf]


def history_keys(rows, price_bins):
    values=rows.copy(deep=False)
    values["query_norm"]=normalize_text(rows["query"])
    values["title_norm"]=normalize_text(rows["title"])
    values["price_bin"]=pd.cut(rows["price"].where(rows["price"].gt(0)),price_bins,labels=False)
    values["item_age_bin"]=pd.cut(rows["item_age_days"],[-1e-10,1,3,7,14,30,90,np.inf],labels=False)
    return values


def _tail_window(rows,width):
    return rows if width is None or rows.empty else rows.loc[rows["day"].ge(rows["day"].max()-width+1)]


class HistoricalFeatures:
    """Precompute each lookup using only the supplied chronological reference rows."""

    def __init__(self, past, day, *, alpha=50,min_support=5,destination=None,
                 include_window_stats=True):
        self.past=past.loc[past["day"].lt(day)]
        windows = ()
        if include_window_stats:
            eligible=self.past.loc[self.past["day"].le(day-2)]
            span = int(past["day"].max()-past["day"].min()+1) if len(past) else 0
            windows = (("1d",1),("3d",3),("7d",7),("14d",14),("30d",30),("all_time",None))
        self.target_tables={}
        self.freq_tables={}
        self.price_tables={}
        self.min_support=min_support
        self.population=len(self.past)
        for tag,keys in HISTORY_KEYS.items():
            track_frequency = tag in {
                "item", "query", "category", "location", "query_item",
                "query_category", "query_location", "category_location", "title_normalized",
            }
            if (not windows and not track_frequency) or not set(keys).issubset(past.columns):
                continue
            relevant=self.past
            if destination is not None:
                present=_key_index(destination,keys).unique()
                relevant=self.past.loc[_key_index(self.past,keys).isin(present)]
            if track_frequency:
                field_map={
                    "item":{"unique_search_count":"search_id","unique_query_count":"query_norm",
                            "unique_category_count":"category","active_days_count":"day"},
                    "query":{"search_frequency":"search_id","unique_items_count":"item_id",
                             "unique_locations_count":"location_id","unique_categories_count":"category"},
                    "title_normalized":{"unique_items_count":"item_id"},
                }.get(tag,{})
                group=relevant.groupby(keys,sort=False,observed=True)
                name="title" if tag=="title_normalized" else tag
                table=group.size().rename(name+"_frequency").to_frame()
                for suffix,col in field_map.items():
                    table[f"{name}_{suffix}"]=group[col].nunique()
                self.freq_tables[name]=(keys,table)
            for label, days in windows:
                if days not in (None,1) and span < days:
                    continue
                reference=_tail_window(eligible,days)
                eligible_relevant=relevant.loc[relevant["day"].isin(reference["day"].unique())]
                group=eligible_relevant.groupby(keys,sort=False,observed=True)
                table=group.agg(
                    impressions_count=("target","size"),searches_count=("search_id","nunique"),
                    mean_target=("target","mean"),target_std=("target","std"),
                    mean_pctr=("pctr","mean"),median_pctr=("pctr","median"),pctr_std=("pctr","std"),
                )
                counts=group["target"].value_counts().unstack(fill_value=0).reindex(columns=[0,1,3],fill_value=0)
                table["open_only_count"]=counts[1]
                table["contact_count"]=counts[3]
                table["action_count"]=counts[1]+counts[3]
                priors={}
                for n,count,prior in (("no_action","impressions_count",reference["target"].eq(0).mean()),
                                      ("open_only","open_only_count",reference["target"].eq(1).mean()),
                                      ("contact","contact_count",reference["target"].eq(3).mean()),
                                      ("action","action_count",reference["target"].gt(0).mean())):
                    count_values=(counts[0] if n=="no_action" else table[count])
                    table[n+"_rate"]=safe_ratio(count_values,table["impressions_count"])
                    smoothed=n+"_rate_smooth"
                    table[smoothed]=(count_values+alpha*prior)/(table["impressions_count"]+alpha)
                    priors[smoothed]=prior
                gain=reference["target"].mean()
                table["mean_gain_smooth"]=(table["mean_target"]*table["impressions_count"]+alpha*gain)/(table["impressions_count"]+alpha)
                priors["mean_gain_smooth"]=gain
                table["contact_action_ratio"]=safe_ratio(counts[3], table["action_count"])
                conditional=reference.loc[reference["target"].gt(0),"target"].eq(3).mean()
                table["contact_action_ratio_smooth"]=(counts[3]+alpha*conditional)/(table["action_count"]+alpha)
                priors["contact_action_ratio_smooth"]=conditional
                self.target_tables[(tag,label)]=(keys,table,priors)

            if tag in {"category","location","category_location","query","query_category"}:
                valid=relevant.loc[relevant["price"].gt(0)]
                group=valid.groupby(keys,sort=False,observed=True)["price"]
                median=group.median().rename("median")
                table=median.to_frame().assign(count=group.size(),q25=group.quantile(.25),q75=group.quantile(.75))
                arrays=group.agg(lambda x:tuple(np.sort(x.to_numpy())))
                self.price_tables[tag]=(keys,table,arrays)

        lifecycle_rows=self.past if destination is None else self.past.loc[self.past["item_id"].isin(destination["item_id"])]
        items=lifecycle_rows.groupby("item_id",sort=False,observed=True)
        self.lifecycle=items.agg(first_day=("day","min"),last_day=("day","max"))
        self.lifecycle["historical_median"]=lifecycle_rows.loc[lifecycle_rows["price"].gt(0)].groupby("item_id", sort=False)["price"].median()

        states=lifecycle_rows.groupby(["item_id","day"],sort=True,observed=True)["price"].median().to_frame()
        title_counts=lifecycle_rows.dropna(subset=["title_norm"]).groupby(
            ["item_id","day","title_norm"],observed=True).size().rename("count").reset_index()
        modes=title_counts.sort_values(["count","title_norm"],ascending=[False,True]).drop_duplicates(["item_id","day"])
        states["title"]=modes.set_index(["item_id","day"])["title_norm"]
        self.states={}
        for name in ("price","title"):
            series=states[name].dropna()
            prior=series.groupby(level=0).shift()
            changed=series.ne(prior)&prior.notna()
            summary=pd.concat([
                series.groupby(level=0).last().rename("previous"),
                changed.groupby(level=0).sum().rename("change_count"),
                series[changed].reset_index().groupby("item_id")["day"].max().rename("last_change_day"),
            ],axis=1)
            if name=="price":
                summary["first_price"]=series[series.gt(0)].groupby(level=0).first()
            self.states[name]=summary

    def transform(self, rows):
        result={}
        for (tag, window),(keys,table,priors) in self.target_tables.items():
            aligned=_map_stat(rows,keys,table)
            known=rows[keys].notna().all(axis=1)
            for col in aligned:
                value=aligned[col]
                if col.endswith("_count"):
                    value=value.fillna(0).where(known)
                elif col in priors:
                    value=value.fillna(priors[col]).where(known)
                result[f"{tag}_{col}_{window}"]=value
        for tag,(keys,table) in self.freq_tables.items():
            aligned=_map_stat(rows,keys,table).fillna(0).where(rows[keys].notna().all(axis=1))
            result.update({k:aligned[k] for k in aligned})
        for compound,a,b in (
            ("query_item","query","item"),("query_location","query","location"),
            ("query_category","query","category"),("category_location","category","location"),
        ):
            joined=result[compound+"_frequency"]
            fa,fb=result[a+"_frequency"],result[b+"_frequency"]
            result[compound+"_pmi"]=np.log((safe_ratio(joined*self.population,fa*fb)).where(joined.ge(self.min_support)))
        for output,compound,single in (
            ("item_share_in_query","query_item","query"),("query_share_for_item","query_item","item"),
            ("location_share_in_query","query_location","query"),("category_share_in_query","query_category","query"),
            ("location_share_in_category","category_location","category"),
            ("category_share_in_location","category_location","location"),
        ):
            result[output]=safe_ratio(result[compound+"_frequency"],result[single+"_frequency"])
        category=self.price_tables["category"]
        category_stats=_map_stat(rows,category[0],category[1])
        global_price=self.past.loc[self.past["price"].gt(0),"price"]
        global_sorted=np.sort(global_price.to_numpy())
        price=rows["price"].where(rows["price"].gt(0))
        def percentiles(keys, arrays):
            answer=pd.Series(np.nan,index=rows.index)
            for key, block in rows.groupby(keys,observed=True,sort=False):
                try:
                    value=np.asarray(arrays.loc[key])
                except KeyError:
                    continue
                if len(value)>=self.min_support:
                    prices=price.loc[block.index]
                    answer.loc[block.index]=(np.searchsorted(value,prices,side="left")
                                             +np.searchsorted(value,prices,side="right"))/(2*len(value))
            return answer.where(price.notna())
        category_percentile=percentiles(category[0],category[2])
        if len(global_sorted):
            global_percentile=(np.searchsorted(global_sorted,price,side="left")
                               +np.searchsorted(global_sorted,price,side="right"))/(2*len(global_sorted))
            category_percentile=category_percentile.fillna(pd.Series(global_percentile,index=rows.index)).where(price.notna())
        for tag,(keys,table,arrays) in self.price_tables.items():
            aligned=_map_stat(rows,keys,table)
            count=aligned["count"]
            use=aligned.where(count.ge(self.min_support), axis=0).combine_first(category_stats)
            for name,q in (("median",.5),("q25",.25),("q75",.75)):
                use[name]=use[name].fillna(global_price.quantile(q))
            price=rows["price"].where(rows["price"].gt(0))
            iqr=use["q75"]-use["q25"]
            result[f"price_vs_{tag}_median"]=safe_ratio(price,use["median"])
            result[f"price_vs_{tag}_median_log"]=log_positive_ratio(price,use["median"])
            result[f"price_{tag}_robust_zscore"]=safe_ratio(price-use["median"],iqr)
            result[f"price_{tag}_iqr"]=iqr
            result[f"price_{tag}_count"]=count.fillna(0).where(rows[keys].notna().all(axis=1))
            result[f"price_{tag}_is_outlier"]=known_flag(price.lt(use["q25"]-1.5*iqr)|price.gt(use["q75"]+1.5*iqr),
                                                          price.notna()&iqr.notna())
            result[f"price_{tag}_percentile"]=percentiles(keys,arrays).fillna(category_percentile).where(price.notna())
        lifecycle=_map_stat(rows,["item_id"],self.lifecycle)
        result["item_days_since_first_impression"]=rows["day"]-lifecycle["first_day"]
        result["item_days_since_last_impression"]=rows["day"]-lifecycle["last_day"]
        result["item_price_vs_historical_median"]=safe_ratio(rows["price"].where(rows["price"].gt(0)),lifecycle["historical_median"])
        result["item_is_unseen"]=known_flag(result["item_frequency"].eq(0),rows["item_id"].notna())
        result["query_item_is_unseen"]=known_flag(result["query_item_frequency"].eq(0),rows["item_id"].notna()&rows["query_norm"].notna())
        result["item_impressions_per_active_day"]=safe_ratio(result["item_frequency"],result["item_active_days_count"])
        for name in ("category","query"):
            age=self.past.groupby(HISTORY_KEYS[name],sort=False)["item_age_days"].median()
            result[f"item_age_vs_{name}_median"]=rows["item_age_days"]-_map_stat(rows,HISTORY_KEYS[name],age)
        for name,col in (("price","price"),("title","title_norm")):
            state=_map_stat(rows,["item_id"],self.states[name])
            current=rows[col]
            result[f"item_{name}_changed"]=known_flag(current.ne(state["previous"]),current.notna()&state["previous"].notna())
            result[f"item_{name}_change_count"]=state["change_count"]
            result[f"item_days_since_{name}_change"]=rows["day"]-state["last_change_day"]
            if name=="price":
                diff=current-state["previous"]
                result["item_price_change_abs"]=diff
                result["item_price_change_relative"]=current/state["previous"].where(state["previous"].gt(0))-1
                result["item_price_decreased"]=known_flag(diff.lt(0),diff.notna())
                result["item_price_increased"]=known_flag(diff.gt(0),diff.notna())
                result["item_price_vs_first_seen_price"]=safe_ratio(current.where(current.gt(0)),state["first_price"])
        if self.target_tables:
            result["item_contacts_per_age_day"]=safe_ratio(result["item_contact_count_all_time"],rows["item_age_days"].clip(lower=1))
        result["item_impressions_per_age_day"]=safe_ratio(result["item_frequency"],rows["item_age_days"].clip(lower=1))
        if self.target_tables:
            for name,a,b in (
                ("item_contact_rate_vs_category","item_contact_rate_smooth_all_time","category_contact_rate_smooth_all_time"),
                ("item_contact_rate_vs_location","item_contact_rate_smooth_all_time","location_contact_rate_smooth_all_time"),
                ("query_item_contact_rate_vs_item","query_item_contact_rate_smooth_all_time","item_contact_rate_smooth_all_time"),
                ("query_item_contact_rate_vs_query","query_item_contact_rate_smooth_all_time","query_contact_rate_smooth_all_time"),
            ):
                result[name]=result[a]-result[b]
            result["item_historical_pctr_diff"]=rows["pctr"]-result["item_mean_pctr_all_time"]
            result["item_historical_pctr_zscore"]=safe_ratio(result["item_historical_pctr_diff"],result["item_pctr_std_all_time"])
        return numeric_frame(result, rows.index)


class CoreHistoryFeatures:
    """Small chronological ablation. The full catalog is in HistoricalFeatures."""

    def __init__(self, past, day, alpha=50):
        seen=past.loc[past["day"].lt(day)]
        eligible=seen.loc[seen["day"].le(day-2),["item_id","query_norm","category","location_id","target"]]
        mapped=eligible.assign(_action=eligible["target"].gt(0),_contact=eligible["target"].eq(3))
        self.tables={}
        self.priors=(mapped["_action"].mean(),mapped["_contact"].mean(),mapped["target"].mean())
        for tag in ("item","query","category","location","query_item","query_category","category_location"):
            keys=HISTORY_KEYS[tag]
            group=mapped.groupby(keys,sort=False,observed=True)
            freq=seen.groupby(keys,sort=False,observed=True).size().rename("frequency")
            table=group.agg(impressions_count_all_time=("target","size"), action=("_action","sum"),
                            contact=("_contact","sum"),gain=("target","sum"))
            count=table["impressions_count_all_time"]
            out=count.to_frame()
            for field,prior in zip(("action","contact","gain"),self.priors):
                out[f"{field}_smooth_all_time"]=(table[field]+alpha*prior)/(count+alpha)
            self.tables[tag]=(keys,pd.concat([freq,out],axis=1).astype("float32"))

    def transform(self, rows):
        result={}
        for tag,(keys,table) in self.tables.items():
            aligned=_map_stat(rows,keys,table)
            known=rows[keys].notna().all(axis=1)
            for field in ("frequency","impressions_count_all_time"):
                result[f"{tag}_{field}"]=aligned[field].fillna(0).where(known)
            for field,name,prior in zip(("action","contact","gain"),
                                         ("action_rate","contact_rate","mean_gain"),self.priors):
                result[f"{tag}_{name}_smooth_all_time"]=aligned[f"{field}_smooth_all_time"].fillna(prior).where(known)
        return numeric_frame(result,rows.index)


def text_context(rows, text):
    key=rows["search_id"]
    title=normalize_text(rows["title"])
    count=title.groupby(key,sort=False).transform("count")
    occurrences=rows["item_id"].groupby([key,title],sort=False).transform("size")
    result={
        "group_unique_titles":title.groupby(key,sort=False).transform("nunique"),
        "group_duplicate_title_share":safe_ratio(occurrences.ge(2).groupby(key,sort=False).transform("sum"),count),
        "group_title_missing_share":rows["title"].isna().groupby(key,sort=False).transform("mean"),
    }
    for source, prefix in (("bm25_score","group_bm25"),("embedding_cosine_similarity","group_embedding"),
                           ("title_word_count","group_title_length")):
        if source in text:
            group=text[source].groupby(key,sort=False)
            for op in ("mean","max","std"):
                result[f"{prefix}_{op}"]=group.transform(op)
    for name,prefix in (("exact_text_match","exact_match"),("query_token_coverage","full_query_coverage"),
                        ("numeric_query_coverage","numeric_match")):
        if name in text:
            x=text[name]
            matches=x.eq(1).groupby(key,sort=False).transform("sum")
            if name=="exact_text_match":
                result["group_exact_match_count"]=matches
            result[f"group_{prefix}_share"]=safe_ratio(matches,x.groupby(key,sort=False).transform("count"))
    return numeric_frame(result, rows.index)


def cross_features(frame):
    products={
        "pctr_x_bm25":("pctr","bm25_score"),
        "pctr_x_embedding_similarity":("pctr","embedding_cosine_similarity"),
        "pctr_x_query_coverage":("pctr","query_token_coverage"),
        "pctr_x_numeric_coverage":("pctr","numeric_query_coverage"),
        "pctr_x_exact_match":("pctr","exact_text_match"),
        "pctr_x_user_item_views_log":("pctr","user_item_views_log"),
        "pctr_x_user_item_share":("pctr","user_item_view_share"),
        "pctr_x_user_logcat_share":("pctr","user_logcat_view_share_7d"),
        "pctr_x_item_interest":("pctr","user_item_interest_72h"),
        "pctr_x_logcat_interest":("pctr","user_logcat_interest_72h"),
        "pctr_x_user_item_decay":("pctr","user_item_decay_72h"),
        "pctr_x_price_similarity":("pctr","user_price_similarity"),
        "pctr_x_previously_viewed":("pctr","user_item_viewed_before"),
        "bm25_x_item_interest":("bm25_score","user_item_interest_72h"),
        "bm25_x_logcat_interest":("bm25_score","user_logcat_interest_72h"),
        "semantic_x_item_interest":("embedding_cosine_similarity","user_item_interest_72h"),
        "semantic_x_logcat_share":("embedding_cosine_similarity","user_logcat_view_share_7d"),
        "semantic_x_price_similarity":("embedding_cosine_similarity","user_price_similarity"),
        "query_coverage_x_previously_viewed":("query_token_coverage","user_item_viewed_before"),
        "query_coverage_x_logcat_interest":("query_token_coverage","user_logcat_interest_72h"),
        "price_rank_x_pctr_rank":("price_group_rank_asc","pctr_group_rank_desc"),
        "price_rank_x_semantic_rank":("price_group_rank_asc","embedding_cosine_similarity_group_rank_desc"),
        "price_similarity_x_item_interest":("user_price_similarity","user_item_interest_72h"),
        "price_similarity_x_logcat_interest":("user_price_similarity","user_logcat_interest_72h"),
        "price_relative_x_item_age":("price_vs_group_median_log","item_age_days"),
        "price_decrease_x_item_interest":("item_price_decreased","user_item_interest_72h"),
        "price_decrease_x_pctr":("item_price_decreased","pctr"),
    }
    diffs={
        "pctr_rank_minus_bm25_rank":("pctr_group_rank_desc","bm25_score_group_rank_desc"),
        "pctr_rank_minus_semantic_rank":("pctr_group_rank_desc","embedding_cosine_similarity_group_rank_desc"),
        "bm25_rank_minus_semantic_rank":("bm25_score_group_rank_desc","embedding_cosine_similarity_group_rank_desc"),
        "price_rank_minus_pctr_rank":("price_group_rank_asc","pctr_group_rank_desc"),
    }
    result={name:frame[a]*frame[b] for name,(a,b) in products.items() if {a,b}<=set(frame)}
    result.update({name:frame[a]-frame[b] for name,(a,b) in diffs.items() if {a,b}<=set(frame)})
    if "pctr_rank_minus_bm25_rank" in result:
        result["pctr_text_rank_agreement"]=1-result["pctr_rank_minus_bm25_rank"].abs()/(frame["group_size"]-1).clip(lower=1)
        p,b=frame["pctr_group_rank_desc"],frame["bm25_score_group_rank_desc"]
        result["pctr_top10_text_top10"]=known_flag(p.le(10)&b.le(10),p.notna()&b.notna())
    return numeric_frame(result,frame.index)


def complete_search_batches(rows, max_rows=25_000):
    order = rows["search_id"].sort_values(kind="stable").index
    sorted_rows = rows.loc[order]
    sizes = sorted_rows.groupby("search_id", sort=False).size().to_numpy()
    boundaries = np.r_[0, sizes.cumsum()]
    start = 0
    for stop in boundaries[1:]:
        if stop-start > max_rows:
            previous=boundaries[np.searchsorted(boundaries,stop)-1]
            if previous>start:
                yield sorted_rows.iloc[start:previous]
                start=previous
    if start<len(sorted_rows):
        yield sorted_rows.iloc[start:]


def deduplicate_columns(train, validation, reference=None):
    """Filter constants and exact duplicate columns using training only."""
    from hashlib import blake2b
    seen={}
    known={} if reference is None else {name:reference[name] for name in reference}
    for values in known.values():
        signature=blake2b(pd.util.hash_pandas_object(values,index=False).to_numpy().tobytes()).digest()
        seen.setdefault(signature,[]).append(values)
    keep=[]
    for name in train:
        values=train[name]
        if values.nunique(dropna=False)<2:
            continue
        signature=blake2b(pd.util.hash_pandas_object(values,index=False).to_numpy().tobytes()).digest()
        previous=seen.setdefault(signature,[])
        if any(values.equals(other) for other in previous):
            continue
        keep.append(name)
        previous.append(values)
    return train[keep],validation.reindex(columns=keep)


class SemanticFeatures:
    """Optional offline encoder. Local model directories are supplied explicitly."""

    def __init__(self, encoder_path, train_rows, cross_path=None, sample_size=40_000, seed=42):
        from pathlib import Path
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.decomposition import PCA
        path=Path(encoder_path)
        if not path.is_dir():
            raise FileNotFoundError(path)
        self.model=SentenceTransformer(str(path),local_files_only=True)
        self.cross=None
        if cross_path:
            path=Path(cross_path)
            if not path.is_dir():
                raise FileNotFoundError(path)
            self.cross=CrossEncoder(str(path),local_files_only=True)
        self.cache=OrderedDict()
        self.cache_size=60_000
        self.e5="e5" in str(encoder_path).casefold()
        sampled=train_rows.sample(n=min(sample_size,len(train_rows)),random_state=seed)
        q,t=self._vectors(sampled)
        valid=np.isfinite(q[:,0])&np.isfinite(t[:,0])
        q,t=q[valid],t[valid]
        if len(q)<2:
            raise ValueError("Semantic transformations need two valid training pairs.")
        inputs={"query_embedding":q,"title_embedding":t,"embedding_diff":q-t,"embedding_product":q*t}
        self.pca={key:PCA(n_components=min(32,len(x),x.shape[1]),random_state=seed).fit(x)
                  for key,x in inputs.items()}
        self.kmeans=MiniBatchKMeans(n_clusters=min(32,len(q)),n_init=3,random_state=seed).fit(np.r_[q,t])
        pairs=np.column_stack([self.kmeans.predict(q),self.kmeans.predict(t)])
        self.pair_count=Counter(map(tuple,pairs))

    def _vectors(self, rows):
        def vectors(column,role):
            text=normalize_text(rows[column]).fillna("")
            distinct=[value for value in text.unique() if value]
            current={}
            for value in distinct:
                key=(role,value)
                if key in self.cache:
                    current[value]=self.cache[key]
                    self.cache.move_to_end(key)
            missing=[value for value in distinct if value not in current]
            for start in range(0,len(missing),384):
                batch=missing[start:start+384]
                model_text=[f"{role}: {x}" if self.e5 else x for x in batch]
                vectors=self.model.encode(model_text,normalize_embeddings=True,batch_size=48,show_progress_bar=False)
                for value,vector in zip(batch,vectors):
                    current[value]=vector.astype("float32")
                    self.cache[(role,value)]=current[value]
                while len(self.cache)>self.cache_size:
                    self.cache.popitem(last=False)
            blank=np.full(self.model.get_sentence_embedding_dimension(),np.nan,dtype="float32")
            return np.stack([current.get(x,blank) for x in text])
        return vectors("query","query"),vectors("title","passage")

    def transform(self, rows, text):
        q,t=self._vectors(rows)
        valid=np.isfinite(q[:,0])&np.isfinite(t[:,0])
        result={
            "embedding_cosine_similarity":np.einsum("ij,ij->i",q,t),
            "embedding_manhattan_distance":np.abs(q-t).sum(axis=1),
        }
        for name,values in (("query_embedding",q),("title_embedding",t),("embedding_diff",q-t),("embedding_product",q*t)):
            exists=np.isfinite(values[:,0])
            pca=self.pca[name]
            buf=np.full((len(rows),pca.n_components_),np.nan,dtype="float32")
            if exists.any():
                buf[exists]=pca.transform(values[exists])
            result.update({f"{name}_pca_{i}":buf[:,i] for i in range(buf.shape[1])})
        clusters=[]
        for name,vec in (("query",q),("title",t)):
            exists=np.isfinite(vec[:,0])
            c=np.full(len(rows),-1)
            c[exists]=self.kmeans.predict(vec[exists])
            result[f"{name}_semantic_cluster"]=np.where(exists,c,np.nan)
            clusters.append(c)
        qc,tc=clusters
        result["semantic_cluster_pair_frequency"]=[self.pair_count[(a,b)] if ok else np.nan for a,b,ok in zip(qc,tc,valid)]
        distance=np.full(len(rows),np.nan)
        distance[valid]=np.linalg.norm(self.kmeans.cluster_centers_[qc[valid]]-self.kmeans.cluster_centers_[tc[valid]],axis=1)
        result["semantic_cluster_distance"]=distance
        names=("title_to_group_centroid_cosine","query_to_group_centroid_cosine","title_to_top_pctr_cosine",
               "title_to_top_bm25_cosine","title_mean_similarity_to_others","title_max_similarity_to_others",
               "title_semantic_outlier_score","title_similar_items_count","title_similar_items_share","group_semantic_diversity")
        for name in names:
            result[name]=np.full(len(rows),np.nan,dtype="float32")
        for positions in rows.groupby("search_id",sort=False).indices.values():
            ix=positions[np.isfinite(t[positions,0])]
            if not len(ix):
                continue
            tv=t[ix]
            center=tv.mean(axis=0)
            norm=np.linalg.norm(center)
            if norm:
                result[names[0]][ix]=tv@(center/norm)
                result[names[1]][positions]=q[positions]@(center/norm)
            for name,col in ((names[2],rows["pctr"]),(names[3],text["bm25_score"])):
                source=col.iloc[ix]
                if source.notna().any():
                    leader=rows.iloc[ix].assign(_s=source.to_numpy()).sort_values(
                        ["_s","item_id"],ascending=[False,True]).index[0]
                    chosen=rows.index.get_loc(leader)
                    result[name][ix]=tv@t[chosen]
            if len(ix)<2:
                continue
            totals=[]
            for j in range(0,len(ix),256):
                first=tv[j:j+256]
                similarities=first@tv.T
                similarities[np.arange(len(first)),j+np.arange(len(first))]=np.nan
                index=ix[j:j+256]
                means=np.nanmean(similarities,axis=1)
                result[names[4]][index]=means
                result[names[5]][index]=np.nanmax(similarities,axis=1)
                result[names[6]][index]=1-means
                result[names[7]][index]=(similarities>=.85).sum(axis=1)
                result[names[8]][index]=result[names[7]][index]/(len(ix)-1)
                totals.extend(means)
            result[names[9]][positions]=1-np.mean(totals)
        if self.cross is not None:
            query,title=(normalize_text(rows[name]) for name in ("query","title"))
            values=np.full(len(rows),np.nan,dtype="float32")
            values[valid]=self.cross.predict(list(zip(query[valid],title[valid])),batch_size=32,show_progress_bar=False)
            result["cross_encoder_score"]=values
        return numeric_frame(result,rows.index)
