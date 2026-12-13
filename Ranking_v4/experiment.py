"""Сравнение с Cosine 31 на локальных кешах. По умолчанию только аудит."""
import argparse
import gc
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from fit_metrics import score_frame, save_fit

KEY = ["search_id", "item_id"]
CAT = ["category", "location_id"]
BEHAVIOR = """user_known user_history_present user_views_7d user_item_views_7d
user_logcat_views_7d user_logcat_view_share_7d user_item_hours_since_view
user_logcat_hours_since_view user_logcat_median_view_price_7d
price_vs_user_logcat_median_7d""".split()
DERIVED = ["item_view_share", "viewed_before", "abs_price_distance"]
BASE = ["pctr", "price", "item_age_days"] + BEHAVIOR + CAT + (
    "search_size pctr_rank pctr_delta price_rank price_delta query_length "
    "title_length coverage jaccard phrase numbers char_cosine"
).split() + DERIVED
LEX = """bm25_score bm25_char_score tfidf_word_cosine idf_weighted_query_coverage
rarest_query_token_matched fuzzy_token_set_ratio numeric_mismatch_flag alphanumeric_coverage""".split()
REF = {2: .30127477552074505, 3: .29335414943535576, 4: .2953410107693834}


def one(folder, pattern):
    paths = list(folder.glob(pattern))
    if len(paths) != 1:
        raise ValueError(f"Ожидался один файл {folder}/{pattern}, найдено {len(paths)}")
    return paths[0]


def check_order(x):
    if x[KEY].isna().any().any() or x.duplicated(KEY).any():
        raise ValueError("Нарушена уникальность ключей")
    if not pd.MultiIndex.from_frame(x[KEY]).is_monotonic_increasing:
        raise ValueError("Кеш должен быть отсортирован по search_id и item_id")


def evaluate(x, scores):
    # При равенстве скора сохраняем лексикографический порядок item_id в кеше.
    scores = np.asarray(scores)
    if scores.shape != (len(x),) or not np.isfinite(scores).all():
        raise ValueError("Некорректный вектор прогнозов")
    key, label = x.search_id, x.target.astype(float)
    def dcg(values):
        r = values.groupby(key, sort=False).rank(method="first", ascending=False)
        return (label.where(r <= 10, 0) / np.log2(1 + r)).groupby(key, sort=False).sum()
    ideal = dcg(label)
    return (dcg(pd.Series(scores, index=x.index)) / ideal)[ideal > 0]


def paired(df, column):
    # Ресемплинг целых выдач отдельно в каждом дне. Размеры дней фиксированы.
    rng = np.random.default_rng(42)
    boot = np.zeros(2000)
    delta = df[column] - df["Full"]
    for _, values in delta.groupby(df.day):
        v = values.to_numpy()
        for start in range(0, len(boot), 40):
            boot[start:start + 40] += rng.choice(v, size=(40, len(v))).sum(axis=1)
    lo, hi = np.quantile(boot / len(delta), [.025, .975])
    print(f"{column} − Full  Δ={delta.mean():+.6f}  95% [{lo:+.6f}, {hi:+.6f}]")


def reference(tab, cache, day):
    x = pd.read_parquet(tab / f"day{day}.parquet",
                        columns=KEY + ["target", "pctr", "search_size", "user_history_present",
                                       "user_item_views_7d", "category", "query"])
    check_order(x)
    with np.load(cache / f"day{day}.npz", allow_pickle=False) as pred:
        result = pd.DataFrame({k: evaluate(x, pred[k]) for k in ("Full", "Undersampling")})
    if abs(result.Full.mean() - REF[day]) > 1e-8:
        raise ValueError("Метрика не совпала с эталоном. Проверьте кеш и порядок строк")
    result["pctr"] = evaluate(x, x.pctr)
    result["day"] = day
    result["miss"] = result.Full.eq(0)
    group = x.groupby("search_id", sort=False)
    result["history"] = group.user_history_present.first()
    result["seen"] = group.user_item_views_7d.max().gt(0)
    result["long"] = group.search_size.first().gt(35)
    result["category"] = group.category.first()
    result["digits"] = group["query"].first().str.contains("[0-9]").fillna(False)
    result["one_action"] = x.target.gt(0).groupby(x.search_id, sort=False).sum().eq(1)
    return result


def build_text(tab, train_days):
    from ranking_experimental_features import TextFeatures, normalize_text
    # Случайная выборка по 25 тыс. заголовков каждого доступного дня.
    pieces = []
    for day in train_days:
        t = pd.read_parquet(tab / f"day{day}.parquet", columns=["title"]).title
        t = t.dropna().drop_duplicates()
        pieces.append(t.sample(min(len(t), 25000), random_state=42))
    corpus = normalize_text(pd.concat(pieces, ignore_index=True).astype("string[python]"))
    return TextFeatures(corpus.dropna().drop_duplicates(), max_features=30000, compact=True)


def features(tab, day, variant, encoder, smoke):
    path = one(tab, "test-*.parquet") if day == "test" else tab / f"day{day}.parquet"
    cols = KEY + BASE + ([] if day == "test" else ["target"])
    if encoder is not None:
        cols += ["query", "title"]
    x = pd.read_parquet(path, columns=cols)
    check_order(x)
    sim = np.load(one(tab, f"semantic/*/{day}-cosine.npy"), allow_pickle=False)
    if len(sim) != len(x):
        raise ValueError("Кеш семантики не соответствует таблице")
    x["semantic_cosine"] = sim
    if smoke:
        x = x[x.search_id.isin(x.search_id.unique()[:250])].copy()
    if encoder is not None:
        parts = []
        for start in range(0, len(x), 12000):
            chunk = x.iloc[start:start+12000][["query", "title"]].astype("string[python]")
            f = encoder.transform(chunk).reindex(columns=LEX)
            parts.append(f.astype("float32"))
        x = pd.concat([x.drop(columns=["query", "title"]), pd.concat(parts)], axis=1)
    if variant in ("relative", "lexical", "nohistory"):
        for name in ["char_cosine", "semantic_cosine", "coverage"] + (LEX[:2] if encoder else []):
            g = x.groupby("search_id", sort=False)[name]
            x[name + "_pct"] = g.rank(method="average", pct=True).astype("float32")
            x[name + "_gap"] = (g.transform("max") - x[name]).astype("float32")
    if variant == "nohistory":
        x.drop(columns=BEHAVIOR + DERIVED, inplace=True)
    return x


def fit_predict(tab, day, args, folder):
    from catboost import CatBoostRanker, Pool
    train_days = list(range(5 if day == "test" else day - 1))
    encoder = build_text(tab, train_days) if args.variant in ("lexical", "nohistory") else None
    train = pd.concat([features(tab, d, args.variant, encoder, args.smoke)
                       for d in train_days], ignore_index=True)
    columns = [c for c in train if c not in KEY + ["target"]]
    groups = pd.factorize(train.search_id, sort=False)[0]
    for c in CAT:
        train[c] = train[c].astype("category")
    pool = Pool(train[columns], label=train.target.to_numpy(), group_id=groups,
                cat_features=CAT, thread_count=2)
    del groups
    gc.collect()
    model = CatBoostRanker(loss_function="YetiRank", iterations=3 if args.smoke else 100,
                           depth=6, learning_rate=.1, l2_leaf_reg=3, border_count=32,
                           max_ctr_complexity=1, random_seed=args.seed, thread_count=2,
                           allow_writing_files=False, verbose=False).fit(pool)
    del pool
    def batch_predict(frame):
        return np.concatenate([model.predict(frame.iloc[i:i+100000][columns], thread_count=2)
                               for i in range(0, len(frame), 100000)])
    train_report = score_frame(train, batch_predict(train))
    del train
    gc.collect()
    x = features(tab, day, args.variant, encoder, args.smoke)
    for c in CAT:
        x[c] = x[c].astype("category")
    score = batch_predict(x)
    if not np.isfinite(score).all():
        raise ValueError("Получен неконечный score")
    pred = x[KEY].assign(score=score)
    if folder is not None:
        save_fit(folder / 'fit_history.csv', 'final' if day=='test' else ('control' if day==4 else 'development'),
                 args.variant, model.get_params(), train_days, train_report,
                 None if day=='test' else day, None if day=='test' else score_frame(x,score))
    else:
        print('Smoke train NDCG@10', train_report['ndcg'])
    if day == "test":
        from pack_submission import align_predictions, pack_submission
        test = pd.read_csv(args.root / "data/test.csv.gz", usecols=KEY, dtype="string", keep_default_na=False)
        template = pd.read_csv(args.root / "sample_submission.csv", usecols=KEY, dtype="string", keep_default_na=False)
        sub = align_predictions(template, pred.astype(dict.fromkeys(KEY, "string")))
        packed = pack_submission(align_predictions(test, sub))
        sub.to_csv(folder / "submission.csv", index=False, mode="x")
        (folder / "submission-top10.txt").write_text(packed, encoding="ascii")
        model.save_model(str(folder / "model.cbm"))
        return
    if not args.smoke:
        pred.to_parquet(folder / f"day{day}.parquet", index=False)
    return evaluate(x, score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--variant", choices=["audit", "base", "relative", "lexical", "nohistory"], default="audit")
    parser.add_argument("--days", nargs="+", type=int, choices=REF, default=[2, 3, 4])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if args.submit and (args.smoke or args.variant == "audit"):
        parser.error("Для сборки нужен вариант модели без --smoke")
    if len(set(args.days)) != len(args.days):
        parser.error("Дни не должны повторяться")
    sys.path.insert(0, str(args.root / "src"))
    out = args.root / "outputs"
    tab = out / "ranking_semantic_baseline/cache/f0787fda828db9fc0965"
    cache = out / "ranking_cosine_undersampling_cv/cache/f33b7abcb1f44b91c3eb"
    folder = None
    if args.variant != "audit" and not args.smoke:
        import tempfile
        parent = out / "ranking_v4"
        parent.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=f"{args.variant}-{args.seed}-", dir=parent))
        print(folder, flush=True)
    if args.submit:
        return fit_predict(tab, "test", args, folder)
    rows = []
    for d in args.days:
        if args.smoke and args.variant != "audit":
            v = fit_predict(tab, d, args, None)
            print(f"Проверка кода, день {d}, выдач с действием {len(v)}")
            continue
        z = reference(tab, cache, d)
        if args.variant != "audit":
            v = fit_predict(tab, d, args, folder)
            if not v.index.equals(z.index):
                raise ValueError("Разные выдачи в сравнении")
            z["new"] = v
        rows.append(z)
        print(f"День {d}  N={len(z)}  Full={z.Full.mean():.6f}", flush=True)
    if not rows:
        return
    df = pd.concat(rows)
    metrics = ["pctr", "Full", "Undersampling", "miss"] + (["new"] if "new" in df else [])
    print(df[metrics].mean().round(6))
    for k in ["day", "history", "seen", "long", "digits", "one_action", "category"]:
        g = df.groupby(k, observed=True)
        print(g[metrics].mean().assign(n=g.size()).sort_values("n", ascending=False).head(8).round(6))
    if folder:
        df.to_csv(folder / "per_search.csv")
    for col in ["Undersampling"] + (["new"] if "new" in df else []):
        for label, subset in [("2–3", df[df.day < 4]), ("4", df[df.day == 4])]:
            if len(subset):
                print(label, end="  ")
                paired(subset, col)


if __name__ == "__main__":
    main()

