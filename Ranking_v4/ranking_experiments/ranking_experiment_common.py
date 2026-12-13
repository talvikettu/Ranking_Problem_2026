"""Shared evaluation and training for the two ranking experiments."""
import argparse
import gc
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / 'Ranking_v4/contacts/prepare_recall.py').is_file())
sys.path[:0] = [str(ROOT / 'Ranking_v4/contacts'), str(ROOT / 'Ranking_v4'), str(ROOT / 'src')]
import prepare_recall as prep
from recall_models import Eval, pooled, rank, baseline, matrix
from fit_metrics import save_fit, score_frame

FOLDS = {2: [0], 3: [0, 1], 4: [0, 1, 2]}
PARAMS = dict(objective='lambdarank', label_gain=[0, 1, 2, 3], metric='None',
              max_depth=3, num_leaves=8, learning_rate=.02107, min_data_in_leaf=595,
              lambda_l1=3.18, lambda_l2=41.78, feature_fraction=.555,
              lambdarank_truncation_level=32, max_bin=32, force_col_wise=True,
              verbosity=-1, deterministic=True, num_threads=4, seed=42)
TREES = 212


def setup(name, weighted_option=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=prep.CACHE)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs'/name)
    if weighted_option:
        parser.add_argument('--weighted', action='store_true')
    args = parser.parse_args()
    prep.CACHE = args.cache
    prep.CACHE.mkdir(parents=True, exist_ok=True)
    missing = [d for d in range(5) if not (prep.CACHE/f'{d}.parquet').is_file()]
    if missing:
        enc = prep.e.build_text(prep.TAB, [0])
        for day in missing:
            prep.prepare(day, enc)
        del enc
        gc.collect()
    args.output.mkdir(parents=True, exist_ok=False)
    return (args.output, args.weighted) if weighted_option else args.output


def read(d):
    x = pd.read_parquet(prep.CACHE/f'{d}.parquet')
    assert x.groupby('search_id', sort=False).item_id.transform('size').eq(x.search_size).all()
    assert x.groupby('search_id', sort=False).target.max().gt(0).all()
    prep.e.check_order(x)
    return x


def fold(day):
    train = pd.concat([read(d) for d in FOLDS[day]], ignore_index=True)
    valid = read(day)
    assert not valid.search_id.isin(train.search_id).any()
    return train, valid


def fit(rows, weights=None):
    groups = rows.groupby('search_id', sort=False).size().to_numpy()
    ds = lgb.Dataset(matrix(rows), label=rows.target.to_numpy(), group=groups, weight=weights,
                     feature_name=prep.COLS, categorical_feature=prep.e.CAT)
    return lgb.train(PARAMS, ds, num_boost_round=TREES)


def predict(model, x):
    return model.predict(matrix(x), num_threads=4)


def raw(x, score):
    return Eval(x).metrics(score)


def fraction(x, score):
    return rank(x.reset_index(drop=True), score)


def report(out, name, day, tr, va, pred_train, pred_valid, scope='all_active', settings=None):
    a, b = pooled([raw(tr,pred_train)]), pooled([raw(va,pred_valid)])
    assert abs(b['ndcg'] - score_frame(va,pred_valid)['ndcg']) < 1e-10
    save_fit(out/'fit_history.csv', 'control' if day==4 else 'development', name,
             dict(PARAMS, trees=TREES, **(settings or {})), FOLDS[day], a, day, b, scope)
    print(f'{day} {name:25s} train={a["ndcg"]:.6f} valid={b["ndcg"]:.6f} '
          f'gap={a["ndcg"]-b["ndcg"]:.6f} contacts={b["contacts"]}/{b["total_contacts"]}', flush=True)
    return b


def external_reference(x, day):
    blend, others = baseline(x, day)
    return {'Cosine 31': raw(x, others['Full']), '80/20': raw(x, blend)}


def export(out, records, choice):
    rows = []
    for name in sorted({k for _, k in records}):
        day_metrics = records.get((4,name))
        dev_metrics = [records[(day,name)] for day in (2,3) if (day,name) in records]
        if len(dev_metrics)==2:
            rows.append(dict(period='2–3', model=name, **pooled(dev_metrics)))
        if day_metrics is not None:
            rows.append(dict(period='4', model=name, **pooled([day_metrics])))
    pd.DataFrame([dict(day=d, model=k, **pooled([r])) for (d,k),r in records.items()]).to_csv(
        out/'folds.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    (out/'choice.json').write_text(json.dumps(choice,indent=2,ensure_ascii=False),encoding='utf8')
    print(pd.DataFrame(rows)[['period','model','ndcg','contacts','recall','gain','target_recall']].to_string(index=False))

