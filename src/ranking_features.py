"""Features for search ranking, with day-aware item history."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def normalize_text(values):
    return (
        values.fillna("").str.normalize("NFKC").str.casefold()
        .str.replace("[скрыто]", " ", regex=False)
        .str.replace(r"[\W_]+", " ", regex=True).str.strip()
    )


def fit_text_vectorizer(earlier_rows):
    """Fit the vocabulary and IDF on an earlier training period."""
    texts = pd.concat(
        [normalize_text(earlier_rows[name]).drop_duplicates() for name in ("query", "title")],
        ignore_index=True,
    )
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2,
        max_features=40_000, dtype=np.float32,
    )
    return vectorizer.fit(texts)


def build_search_features(rows):
    """Pass all candidates for each search so group statistics are complete."""
    groups = rows.groupby("search_id", sort=False)
    features = pd.DataFrame(index=rows.index)
    size = groups["item_id"].transform("size")
    rank = groups["pctr"].rank(method="min", ascending=False)
    features["search_size"] = size
    features["pctr_rank"] = rank
    features["pctr_relative_rank"] = (1 - (rank - 1) / (size - 1)).where(size.ne(1), rank)
    features["pctr_gap_to_max"] = groups["pctr"].transform("max") - rows["pctr"]
    features["pctr_delta_from_median"] = rows["pctr"] - groups["pctr"].transform("median")

    price = rows["price"]
    features["log_price"] = np.log1p(price.where(price.ge(0)))
    features["price_is_zero"] = price.eq(0).where(price.notna())
    features["price_search_percentile"] = groups["price"].rank(pct=True)
    features["price_delta_from_search_median"] = price - groups["price"].transform("median")
    features["age_search_percentile"] = groups["item_age_days"].rank(pct=True)

    title = normalize_text(rows["title"]).replace("", pd.NA)
    offers = price.groupby([rows["search_id"], title], sort=False)
    features["same_title_search_count"] = offers.transform("size").fillna(0)
    features["price_delta_from_same_title_min"] = price - offers.transform("min")

    item_views = rows["user_item_views_7d"]
    total_views = rows["user_views_7d"]
    features["has_item_views_7d"] = item_views.gt(0).where(item_views.notna())
    features["has_item_view_recency"] = rows["user_item_hours_since_view"].notna()
    features["item_view_share_7d"] = item_views.div(total_views.where(total_views.gt(0)))
    features["abs_price_vs_user_median"] = rows["price_vs_user_logcat_median_7d"].abs()
    return features.astype("float32")


def _word_features(query, title):
    if not query or not title:
        return np.nan, np.nan, np.nan, np.nan
    query_words, title_words = set(query.split()), set(title.split())
    numeric_terms = {word for word in query_words if any(char.isdecimal() for char in word)}
    numeric_share = len(numeric_terms & title_words) / len(numeric_terms) if numeric_terms else np.nan
    return (
        len(query_words & title_words) / len(query_words),
        float(f" {query} " in f" {title} "),
        numeric_share,
        float(numeric_share == 1) if numeric_terms else np.nan,
    )


def build_text_features(rows, vectorizer, batch_size=10_000):
    """Compute pairwise text features. Safe to run after sampling rows."""
    query = normalize_text(rows["query"])
    title = normalize_text(rows["title"])
    names = ["query_word_coverage", "query_phrase_in_title",
             "query_numeric_coverage", "all_query_numeric_terms_match"]
    values = np.asarray([_word_features(q, t) for q, t in zip(query, title)], dtype=np.float32)
    result = pd.DataFrame(values.reshape(-1, len(names)), index=rows.index, columns=names)
    similarity = np.empty(len(rows), dtype=np.float32)
    for start in range(0, len(rows), batch_size):
        batch = slice(start, start + batch_size)
        q = vectorizer.transform(query.iloc[batch])
        t = vectorizer.transform(title.iloc[batch])
        similarity[batch] = np.asarray(q.multiply(t).sum(axis=1)).ravel()
    result["query_title_char_tfidf_cosine"] = np.where(query.ne("") & title.ne(""), similarity, np.nan)
    return result


def build_item_history(rows, history, smoothing=20):
    """Use past impressions and labels mature before the scoring day.

    With daily timestamps, observations from day d-1 may still be awaiting
    outcomes on day d. Only use their impressions, with outcomes through d-2.
    For test, history should contain only labeled train rows.
    """
    result = pd.DataFrame(index=rows.index, dtype="float32")
    for day, candidates in rows.groupby("day", sort=True):
        past = history.loc[history["day"].lt(day)]
        eligible = past.loc[past["day"].lt(day - 1)]
        item_counts = past["item_id"].value_counts()
        labeled_counts = eligible["item_id"].value_counts()
        is_contact = eligible["target"].eq(3)
        contacts = eligible.loc[is_contact, "item_id"].value_counts()
        baseline = is_contact.mean() if len(eligible) else np.nan
        item = candidates["item_id"]
        exposures = item.map(item_counts).fillna(0).astype("float32")
        labeled = item.map(labeled_counts).fillna(0).astype("float32")
        converted = item.map(contacts).fillna(0).astype("float32")
        result.loc[item.index, "item_past_impressions"] = exposures
        result.loc[item.index, "item_past_labeled_impressions"] = labeled
        result.loc[item.index, "item_past_contact_rate"] = (converted + smoothing * baseline) / (labeled + smoothing)
    return result.astype("float32")


def build_ranking_features(rows, vectorizer, history, selected_index=None):
    """Build features for complete searches, optionally outputting selected rows."""
    search_features = build_search_features(rows)
    selected = rows if selected_index is None else rows.loc[selected_index]
    return pd.concat(
        [search_features.loc[selected.index], build_text_features(selected, vectorizer),
         build_item_history(selected, history)],
        axis=1,
    )
