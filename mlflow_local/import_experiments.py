from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "mlflow_local"
URI = "http://127.0.0.1:5000"
LEADERBOARD = "Ranking · Stepik test"
MISSING = {"", "-", "—", "nan", "none", "null", "n/a", "na"}
SUMMARY_METRICS = (
    "train_ndcg_at_10", "validation_ndcg_at_10", "gap_ndcg_at_10",
    "train_contact_recall_at_10", "validation_contact_recall_at_10",
    "train_target_recall_at_10", "validation_target_recall_at_10",
    "stepik_ndcg_at_10", "stepik_evaluated_groups", "fit_seconds",
)
TABLES = {
    "comparison.csv", "final_metrics.csv", "control_day4.csv", "trials_day3.csv",
    "fold_metrics.csv", "folds.csv", "summary.csv", "fit_history.csv", "train_valid_history.csv",
    "blend_grid.csv", "nonzero_blends_day4.csv", "tree_curve.csv", "size_curve.csv",
    "category_slices.csv", "control_categories.csv", "selection.csv", "weight_grid_days23.csv",
    "selected_days23.csv", "grid_days23.csv", "trials.csv", "curves.csv", "fixed_comparison.csv",
    "limits_day4.csv", "optuna.csv",
}
NOTEBOOK_ORIGINAL_NAMES = {
    "first": "eranking_feature_engineering",
    "second": "ranking_model_training",
    "third": "ranking_baseline_clean",
    "fourth": "eranking_feature_engineering_ranker",
    "fifth": "eranking_feature_engineering_ranker_autoprep",
    "sixth": "eranking_feature_engineering_ranker_history_fix",
    "seventh": "eranking_feature_engineering_ranker_16gb",
    "eighth": "ranking_compact",
    "ninth": "ranking_clean_v2",
    "tenth": "ranking_semantic_baseline",
    "eleventh": "ranking_clean_v3",
    "twelfth": "ranking_clean_v3_optuna",
    "best_solution": "ranking_cosine_undersampling_cv",
    "thirteenth": "ranking_overfit_06",
    "fourteenth": "ranking_prepare_semantic_cache",
}
NOTEBOOK_FAMILIES = {
    "ranking_compact": "compact_ranking",
    "ranking_overfit_06": "overfit_06",
}
METRIC_ALIASES = {
    "ndcg": "ndcg_at_10", "ndcg_10": "ndcg_at_10",
    "recall": "contact_recall_at_10", "recall_10": "contact_recall_at_10",
    "contact_recall_10": "contact_recall_at_10", "target_recall": "target_recall_at_10",
}
STEP_RESULTS = [
    ("Ансамбль 80% Cosine 31 + 20% Pos20", .29163394,
     "outputs/ranking_cosine_undersampling_cv/positive_ratios/blend_pos20_weight20_submission/submission-top10.txt",
     "ranking_cosine_undersampling_cv", {"weight_full": .8, "weight_pos20": .2}),
    ("Cosine 31 · CatBoost", .29144862,
     "outputs/ranking_semantic_baseline/submission-top10.txt", "ranking_semantic_baseline", {"features": 31}),
    ("ranking_clean_v2 · Blend", .28975101,
     "outputs/ranking_clean_v2/submission-top10.txt", "ranking_clean_v2", {}),
    ("Первый CatBoost baseline", .28785404,
     "submission-top10.txt", "eranking_feature_engineering", {"artifact_association":"probable"}),
    ("LightGBM + Optuna", .28747060,
     "outputs/ranking_clean_v3/optuna_rankers/lightgbm_submission/submission-top10.txt",
     "ranking_clean_v3_optuna", {"features": 23}),
    ("ranking_compact", .27708850,
     "outputs/compact_ranking/submission-top10.txt", "ranking_compact", {"features": 21}),
]
TUNING_CATEGORIES = {
    "blend_grid", "grid_days23", "weight_grid_days23", "selected_days23", "selection",
}

def source_name(path):
    return path.relative_to(ROOT).as_posix()

def key_name(value):
    return re.sub(r"[^\w]+", "_", value.strip().lower()).strip("_")

def finite(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None

def metric_key(raw):
    key = key_name(raw).replace("validation_", "valid_", 1)
    if key in {"fit_seconds", "seconds", "evaluation_seconds"}:
        return "fit_seconds" if key == "seconds" else key
    if key in {"gap", "gap_ndcg"}:
        return "gap_ndcg_at_10"
    if key in {"gap_recall", "gap_target_recall"}:
        return "gap_" + METRIC_ALIASES[key.removeprefix("gap_")]
    for prefix in ("fit_subset_", "train_", "valid_", "day2_", "day3_"):
        if key.startswith(prefix):
            rest = key.removeprefix(prefix)
            if rest in METRIC_ALIASES:
                normalized = "validation_" if prefix == "valid_" else prefix
                return normalized + METRIC_ALIASES[rest]
            if rest in {"contacts","total_contacts","found","contacts_top10","contacts_total","opens",
                        "total_opens","gain","total_gain","actions","hit","groups"}:
                return ("validation_" if prefix == "valid_" else prefix) + rest
            if rest.startswith("δ_") and rest[2:] in METRIC_ALIASES:
                return "validation_delta_" + METRIC_ALIASES[rest[2:]]
    if key in METRIC_ALIASES:
        return "validation_" + METRIC_ALIASES[key]
    if key in {"contacts","total_contacts","found","opens","total_opens","gain","total_gain",
               "actions","hit","groups","validation_groups","contacts_added","contacts_lost"}:
        return key
    if key in {"ndcg_day2","ndcg_day3"}:
        return key.removeprefix("ndcg_") + "_ndcg_at_10"
    if key in {"δ_к_исходному_ndcg_10","δ_ndcg_10"}:
        return "validation_delta_ndcg_at_10"
    return None

def family_for(path):
    parts = path.relative_to(ROOT).parts
    if parts[0] == "Ranking_v4":
        return "Ranking_v4 · " + parts[1] if len(parts) >= 3 else "Ranking_v4"
    if parts[1] == "ranking_experiments" and len(parts) >= 4:
        return "ranking_experiments · " + parts[2]
    if parts[1] == "overfit_06" and len(parts) >= 4:
        return "overfit_06 · " + parts[2]
    if parts[1] == "ranking_clean_v3" and len(parts) >= 4 and parts[2] == "optuna_rankers":
        return "ranking_clean_v3_optuna"
    return parts[1]

def stage_tags(path, row):
    folder, file = path.parent.name, path.stem
    tags = {"stage": file}
    if row.get("train_days"):
        tags["train_days"] = row["train_days"]
    valid_day = row.get("valid_day") or row.get("day")
    if not valid_day:
        if file.endswith("day4") or (file == "comparison" and folder in ("ranking_clean_v3", "spearman_099", "ranking_semantic_baseline")) or file == "final_metrics":
            valid_day = "4"
        elif file.endswith("day3") or (folder in ("compact_ranking","ranking_clean_v2") and file in ("comparison","tree_curve","size_curve","optuna")):
            valid_day = "3"
    if valid_day in {"2","3","4"}:
        tags["validation_day"] = valid_day
        tags.setdefault("train_days", ",".join(map(str,range(int(valid_day)-1))))
    if row.get("period"):
        tags["evaluation_period"] = row["period"]
    if file in TUNING_CATEGORIES:
        tags["evaluation_period"] = "days 2–3"
    if path.name == "trials.csv" and "contacts" in path.parts:
        tags.setdefault("evaluation_period", "days 2–3")
    return tags

def make_record(family, identity, name, source, metrics=None, params=None, tags=None, artifacts=None, status="FINISHED"):
    return {"family":family, "identity":identity, "name":name, "source":source,
            "metrics":metrics or {}, "params":params or {}, "tags":tags or {},
            "artifacts":artifacts or [], "status":status}

def numeric_records(path):
    family = family_for(path)
    with path.open(encoding="utf-8-sig",newline="") as stream:
        for i,row in enumerate(csv.DictReader(stream),1):
            status_value = str(row.get("state","")).upper()
            status = {"FAIL":"FAILED","FAILED":"FAILED","PRUNED":"KILLED","RUNNING":"KILLED"}.get(status_value,"FINISHED")
            metrics, params = {}, {}
            for column,value in row.items():
                if column is None or value is None or value.strip().lower() in MISSING:
                    continue
                normalized = metric_key(column)
                if path.name == "optuna.csv" and column == "value":
                    normalized = "validation_ndcg_at_10"
                if normalized:
                    float_value = finite(value)
                    if float_value is not None:
                        metrics[normalized] = float_value
                else:
                    params[key_name(column)] = value
            if {"train_ndcg_at_10","validation_ndcg_at_10"} <= metrics.keys():
                metrics.setdefault("gap_ndcg_at_10", metrics["train_ndcg_at_10"]-metrics["validation_ndcg_at_10"])
            if not metrics and status == "FINISHED":
                continue
            name = next((row[x] for x in ("model","name","scenario","variant","domain") if row.get(x)), "")
            tokens = [path.stem, name]
            for col in ("trial","number","valid_day","day","period","variant","trees","fraction","undersampling_weight","weight"):
                if row.get(col) and row[col] != name:
                    tokens.append(f"{col}={row[col]}")
            tokens.append(f"#{i}")
            yield make_record(family, f"{source_name(path)}#{i}", " · ".join(t for t in tokens if t),
                              source_name(path), metrics, params,
                              {**stage_tags(path,row), "record_type":"table_row"}, status=status)

def file_inventory():
    for parent in (ROOT / "outputs", ROOT / "Ranking_v4"):
        if not parent.is_dir():
            continue
        for path in sorted(parent.rglob("*")):
            if not path.is_file() or any(part.lower() in {"cache",".ipynb_checkpoints","__pycache__","models"}
                                         for part in path.relative_to(parent).parts):
                continue
            if path.name == "submission.csv" or path.stat().st_size > 5_000_000:
                continue
            if path.suffix.lower() in {".csv",".json",".md",".txt",".py"}:
                yield path

def historical_records(path, notebook):
    family = NOTEBOOK_ORIGINAL_NAMES.get(path.stem, path.stem)
    if family != "eranking_feature_engineering":
        return
    relative = source_name(path)
    identity = f"src/{family}.ipynb"
    for i,cell in enumerate(notebook["cells"]):
        source = "".join(cell.get("source",[]))
        parsed = re.search(r"else:\s*\n\s*experiment_results = pd\.DataFrame\((\[.*?\])\)", source)
        if parsed:
            for j,data in enumerate(ast.literal_eval(parsed[1]),1):
                blocks = "+".join(data["blocks"]) or "baseline"
                yield make_record(family, f"{identity}#legacy-block-{j}", f"{data['model']} · {blocks}",
                    relative,{"validation_ndcg_at_10":data["NDCG@10"],"validation_groups":data["searches"]},
                    {"features":data["features"],"blocks":blocks},
                    {"stage":"historical_block_comparison","train_days":"0,1,2,3","validation_day":"4",
                     "record_type":"notebook_recorded_table"})
        for output in cell.get("outputs",[]):
            plain = "".join(output.get("data",{}).get("text/plain",[]))
            if "learning_rate" in plain and "l2_leaf_reg" in plain and "NDCG@10" in plain:
                for line in plain.splitlines():
                    values = line.split()
                    if len(values) < 6 or not values[0].isdigit() or not all(finite(v) is not None for v in values[:6]):
                        continue
                    trial,depth,trees,lr,l2,ndcg = values[:6]
                    yield make_record(family, f"{identity}#legacy-bayes-{trial}", f"Bayes · trial {trial}",relative,
                        {"validation_ndcg_at_10":float(ndcg)},
                        {"depth":depth,"trees":trees,"learning_rate":lr,"l2_leaf_reg":l2},
                        {"train_days":"0,1,2,3","validation_day":"4","record_type":"saved_notebook_output",
                         "precision":"displayed_six_decimals"})
            if "деревьев" in plain and "NDCG@10" in plain and "learning_rate" not in plain:
                for line in plain.splitlines():
                    m=re.match(r"^\s*(\d+)\s+(0\.\d+)\s*$",line)
                    if m:
                        yield make_record(family, f"{identity}#trees-{i}-{m[1]}", f"Размер модели · {m[1]} деревьев",relative,
                            {"validation_ndcg_at_10":float(m[2])},{"trees":m[1]},
                            {"train_days":"0,1,2,3","validation_day":"4","record_type":"saved_notebook_output"})
            if "RobustScaler" in plain and "NDCG@10" in plain:
                for label,result in re.findall(r"^(.+RobustScaler)\s+(0\.\d+)$",plain,re.M):
                    yield make_record(family, f"{identity}#scaler-{label}", label,relative,
                        {"validation_ndcg_at_10":float(result)}, {},
                        {"train_days":"0,1,2,3","validation_day":"4","record_type":"saved_notebook_output"})
            if "Бывший valid" in plain and "Исходный train" in plain:
                vals = [finite(re.findall(r"\d+\.\d+", line)[-1]) for line in plain.splitlines()
                        if ("Бывший valid" in line or "Исходный train" in line) and re.findall(r"\d+\.\d+",line)]
                if len(vals)==2:
                    yield make_record(family, f"{identity}#all-days-diagnostic",
                        "Финальная модель · диагностика на Train",relative,
                        {"fit_subset_ndcg_days_0_to_3":vals[0],"fit_subset_ndcg_day_4":vals[1]}, {},
                        {"train_days":"0,1,2,3,4","record_type":"saved_notebook_output",
                         "evaluation_note":"Day 4 was included in model fitting"})

def notebook_records(path, existing):
    note = json.loads(path.read_text(encoding="utf-8-sig"))
    original = NOTEBOOK_ORIGINAL_NAMES.get(path.stem, path.stem)
    family = NOTEBOOK_FAMILIES.get(original, original)
    if family == "overfit_06":
        dated_families = sorted(name for name in existing if name.startswith(family + " · "))
        if len(dated_families) == 1:
            family = dated_families[0]
    outputs = [o for c in note.get("cells",[]) if c.get("cell_type")=="code" for o in c.get("outputs",[])]
    errors = [o for o in outputs if o.get("output_type")=="error"]
    if errors:
        status, result = "FAILED", "ошибка в сохранённом выводе"
    elif family in existing:
        status, result = "FINISHED", "есть сохранённые метрики"
    elif outputs:
        status, result = "KILLED", "есть промежуточный вывод, итоговые метрики не найдены"
    else:
        status, result = "KILLED", "сохранённые выводы или метрики не найдены"
    tags = {"record_type":"notebook_inventory","source_state":result}
    if errors:
        error = errors[-1]
        tags["error_type"] = error.get("ename","")
        tags["error_excerpt"] = str(error.get("evalue",""))[:500]
    relative = source_name(path)
    yield make_record(family,f"src/{original}.ipynb",f"Ноутбук · {path.stem}",relative,tags=tags,artifacts=[path],status=status)

def collect():
    files = list(file_inventory())
    rows, artifacts = [], {}
    for path in files:
        artifacts.setdefault(family_for(path),[]).append(path)
        if path.name in TABLES:
            rows.extend(numeric_records(path))
    notebooks = sorted((ROOT/"src").glob("*.ipynb"))
    for path in notebooks:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows.extend(historical_records(path,data))
    existing = {r["family"] for r in rows if r["metrics"]}
    for path in notebooks:
        rows.extend(notebook_records(path,existing))
    for family, paths in sorted(artifacts.items()):
        rows.append(make_record(family,"artifacts:"+family,"Исходные таблицы, настройки и сабмиты",
            " | ".join(sorted({source_name(p.parent) for p in paths})),
            tags={"record_type":"source_artifacts"},artifacts=paths))
    for name,value,artifact,family,params in STEP_RESULTS:
        file = ROOT/artifact
        rows.append(make_record(LEADERBOARD,"stepik:"+name,name,"сообщение пользователя",
            {"stepik_ndcg_at_10":value,"stepik_evaluated_groups":10466}, params,
            {"record_type":"stepik_test","source_family":family,"split":"hidden_test"},
            [file] if file.exists() else []))
    extra = ROOT / "submission_feature_engineering-top10.txt"
    if extra.exists():
        rows.append(make_record("eranking_feature_engineering","legacy-submit-lexical",
            "Ranker + lexical_core · сабмит",source_name(extra),tags={"record_type":"submission",
            "source_state":"файл сформирован, результат Stepik не зафиксирован"},artifacts=[extra]))
    return rows

def import_records(rows):
    mlflow.set_tracking_uri(URI)
    client = MlflowClient()
    experiments = {}
    seen = {}
    for family in sorted({r["family"] for r in rows}):
        experiment = client.get_experiment_by_name(family)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(family)
        experiments[family] = experiment_id
        existing = client.search_runs([experiment_id], max_results=10000)
        seen[family] = {run.data.tags.get("import_id"):run for run in existing}
    started = time.time()
    for i,record in enumerate(rows,1):
        family = record["family"]
        import_id = hashlib.sha256((family + "|" + record["identity"]).encode()).hexdigest()[:24]
        previous = seen[family].get(import_id)
        if previous is not None and previous.data.tags.get("import_complete") == "yes":
            record["run_id"] = previous.info.run_id
            continue
        tags = {**record["tags"],"import_id":import_id,"source":record["source"][:4900],
                "source_status":record["status"],"mlflow.runName":record["name"][:240]}
        run = previous if previous is not None else client.create_run(experiments[family],tags=tags)
        run_id = record["run_id"] = run.info.run_id
        stamp = int(started*1000)
        client.log_batch(run_id,metrics=[Metric(k,float(v),stamp,0) for k,v in record["metrics"].items()],
                         params=[Param(k,str(v)[:5500]) for k,v in record["params"].items()],
                         tags=[RunTag(k,str(v)) for k,v in tags.items()] if previous is not None else [])
        for artifact in record["artifacts"]:
            directory = "sources/" + artifact.parent.relative_to(ROOT).as_posix()
            client.log_artifact(run_id,str(artifact),artifact_path=directory.rstrip("/."))
        client.set_terminated(run_id,status=record["status"])
        client.set_tag(run_id,"import_complete","yes")
        if i%50==0:
            print(f"IMPORT {i}/{len(rows)}",flush=True)
    return client,experiments

def write_summary(rows, experiments):
    summary = OUT / "experiment_summary.csv"
    fields = ["experiment","run","status","source","record_type","train_days","validation_day",
              *SUMMARY_METRICS,"mlflow_url"]
    ranked = sorted(rows,key=lambda r:(r["family"] != LEADERBOARD,-r["metrics"].get("stepik_ndcg_at_10",0),
                                       r["family"],r["name"]))
    with summary.open("w",encoding="utf-8-sig",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=fields)
        out.writeheader()
        for row in ranked:
            out.writerow({"experiment":row["family"],"run":row["name"],
                          "status":row["tags"].get("source_state",row["status"]),
                          "source":row["source"],"record_type":row["tags"].get("record_type","—"),
                          "train_days":row["tags"].get("train_days","—"),
                          "validation_day":row["tags"].get("validation_day","—"),
                          **{k:row["metrics"].get(k,"—") for k in SUMMARY_METRICS},
                          "mlflow_url":f"{URI}/#/experiments/{experiments[row['family']]}/runs/{row['run_id']}"})
    return summary

def main():
    rows = collect()
    if "--inventory" in sys.argv:
        from collections import Counter
        print("INVENTORY",len(rows),dict(Counter(r["family"] for r in rows),))
        return
    health = requests.get(URI+"/health",timeout=10)
    health.raise_for_status()
    client,experiments = import_records(rows)
    summary = write_summary(rows,experiments)
    leaderboard = client.search_runs([experiments[LEADERBOARD]],order_by=["metrics.stepik_ndcg_at_10 DESC"])
    assert len(leaderboard)==len(STEP_RESULTS)
    assert math.isclose(leaderboard[0].data.metrics["stepik_ndcg_at_10"],.29163394)
    observed = sum(len(client.search_runs([exp_id],max_results=10000)) for exp_id in experiments.values())
    assert observed == len(rows),(observed,len(rows))
    absent = sum(not r["metrics"] for r in rows if r["tags"].get("record_type")=="notebook_inventory"
                 and r["status"]!="FINISHED")
    print("IMPORT_OK",len(experiments),observed,absent,experiments[LEADERBOARD],summary,flush=True)

if __name__ == "__main__":
    main()
