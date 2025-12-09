
"""
Count-based pipeline with time binning (recent/history) and LightGBM/TabPFN classifiers.
"""
import argparse, os, sqlite3, pandas as pd, numpy as np, json
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier
from tabpfn import TabPFNClassifier
from src.eval.metrics import compute_metrics
from src.utils.io import ensure_dir, read_labels, attach_labels_table

TASK_MAP = {
    "los": "guo_los",
    "readmission": "readmission",
    "pancreatic_cancer": "pancreatic_cancer",
    "acute_mi": "acute_mi",
    "lab_anemia": "lab_anemia",
}

def fetch_events(con, labels_table, agg, days_recent=365):
    # Note: agg is effectively ignored here to include ALL labels per patient
    query = f"""
    WITH label_t AS (
        SELECT person_id, datetime(prediction_time) AS prediction_time, value AS label_value
        FROM {labels_table}
    ),
    ev AS (
        SELECT
            l.person_id, l.prediction_time, l.label_value,
            co.condition_concept_id AS concept_id, cc.concept_code, cc.vocabulary_id,
            co.condition_start_date AS event_date,
            'condition' AS event_type
        FROM label_t l
        LEFT JOIN condition_occurrence co ON co.person_id = l.person_id
        LEFT JOIN concept cc ON cc.concept_id = co.condition_concept_id
        WHERE co.condition_start_date <= l.prediction_time

        UNION ALL
        SELECT
            l.person_id, l.prediction_time, l.label_value,
            de.drug_concept_id AS concept_id, cc.concept_code, cc.vocabulary_id,
            de.drug_exposure_start_date AS event_date,
            'drug' AS event_type
        FROM label_t l
        LEFT JOIN drug_exposure de ON de.person_id = l.person_id
        LEFT JOIN concept cc ON cc.concept_id = de.drug_concept_id
        WHERE de.drug_exposure_start_date <= l.prediction_time
    )
    SELECT * FROM ev
    ORDER BY person_id, event_date;
    """
    df = pd.read_sql_query(query, con, parse_dates=["prediction_time", "event_date"])
    # compute recency
    df["days_before_pred"] = (pd.to_datetime(df["prediction_time"]) - pd.to_datetime(df["event_date"])).dt.days
    df["bin"] = np.where(df["days_before_pred"] <= days_recent, "recent", "history")
    return df

def map_condition_to_icd10(con, filter_ids=None):
    """Return a dict concept_id -> ICD10 category (3-char) when possible."""
    # Try to map SNOMED etc. to ICD10 via concept_relationship (to an ICD10 concept)
    
    where_clause = "WHERE c2.vocabulary_id LIKE 'ICD10%'"
    if filter_ids is not None and len(filter_ids) > 0:
        # Optimization: Filter to only relevant concepts
        ids_str = ",".join(map(str, filter_ids))
        where_clause += f" AND cr.concept_id_1 IN ({ids_str})"

    q = f"""
    SELECT cr.concept_id_1 AS src_id, c2.vocabulary_id AS vocab2, c2.concept_code AS code2
    FROM concept_relationship cr
    JOIN concept c2 ON c2.concept_id = cr.concept_id_2
    {where_clause}
    """
    try:
        df = pd.read_sql_query(q, con)
        df["icd10_cat"] = df["code2"].str.replace(".", "", regex=False).str.slice(0, 3)
        return dict(zip(df["src_id"], df["icd10_cat"]))
    except Exception:
        return {}

def map_drug_to_atc(con, level=2, filter_ids=None):
    """Return a dict concept_id -> ATC prefix (level 2 = 3 chars)."""
    
    where_clause = "WHERE c2.vocabulary_id LIKE 'ATC%'"
    if filter_ids is not None and len(filter_ids) > 0:
        ids_str = ",".join(map(str, filter_ids))
        where_clause += f" AND cr.concept_id_1 IN ({ids_str})"

    q = f"""
    SELECT cr.concept_id_1 AS src_id, c2.vocabulary_id AS vocab2, c2.concept_code AS code2
    FROM concept_relationship cr
    JOIN concept c2 ON c2.concept_id = cr.concept_id_2
    {where_clause}
    """
    try:
        df = pd.read_sql_query(q, con)
        n = 1 if level == 1 else (3 if level == 2 else 4)
        df["atc_prefix"] = df["code2"].str.slice(0, n)
        return dict(zip(df["src_id"], df["atc_prefix"]))
    except Exception:
        return {}

def build_features(df, con):
    # Get unique concept IDs to optimize mapping
    cond_ids = df[df["event_type"] == "condition"]["concept_id"].unique().tolist()
    drug_ids = df[df["event_type"] == "drug"]["concept_id"].unique().tolist()
    # Remove None/NaN if any
    cond_ids = [i for i in cond_ids if pd.notnull(i)]
    drug_ids = [i for i in drug_ids if pd.notnull(i)]

    # Build maps
    cond2icd = map_condition_to_icd10(con, filter_ids=cond_ids)
    drug2atc = map_drug_to_atc(con, level=2, filter_ids=drug_ids)

    # Apply rollups
    dfc = df.copy()
    dfc["cond_icd10"] = np.where(
        dfc["event_type"] == "condition",
        dfc["concept_id"].map(cond2icd).fillna(dfc["concept_code"].str.replace(".", "", regex=False).str.slice(0, 3)),
        None
    )
    dfc["drug_atc"] = np.where(
        dfc["event_type"] == "drug",
        dfc["concept_id"].map(drug2atc).fillna(dfc["concept_code"].astype(str).str.slice(0, 3)),
        None
    )
    # Construct group keys
    dfc["group"] = np.where(
        dfc["event_type"] == "condition",
        "ICD10_" + dfc["cond_icd10"].fillna("UNK"),
        "ATC_" + dfc["drug_atc"].fillna("UNK")
    )

    # Count matrix per (person_id, prediction_time) × (bin, group)
    dfc["one"] = 1
    piv = (dfc
           .groupby(["person_id", "prediction_time", "bin", "group"])["one"]
           .sum()
           .unstack(["bin", "group"])
           .fillna(0.0))

    # Flatten columns to strings
    piv.columns = [f"{b}__{g}" for b, g in piv.columns]
    piv = piv.reset_index()

    # Labels (one per (person, anchor))
    y = (dfc.drop_duplicates(["person_id", "prediction_time"])
            [["person_id", "prediction_time", "label_value"]]
            .set_index(["person_id", "prediction_time"]))
    Xy = piv.set_index(["person_id", "prediction_time"]).join(y, how="left").reset_index()
    return Xy

def split_by_assets(Xy, assets_root, task_folder):
    # Expect splits/person_id_map.csv with columns: person_id, split
    sp = pd.read_csv(os.path.join(assets_root, "splits", "person_id_map.csv"))
    sp = sp.rename(columns={col: col.lower() for col in sp.columns})
    assert "person_id" in sp.columns and "split" in sp.columns, "person_id_map.csv must have person_id, split"

    Xy = Xy.merge(sp[["person_id", "split"]], on="person_id", how="left")
    tr = Xy[Xy["split"] == "train"]
    va = Xy[Xy["split"] == "val"]
    te = Xy[Xy["split"] == "test"]
    return tr, va, te

def train_eval_models(tr, va, te, out_dir, models="both", seed=42):
    os.makedirs(out_dir, exist_ok=True)
    
    # Identify feature columns (exclude meta columns)
    feature_cols = [c for c in tr.columns if c not in ("person_id", "prediction_time", "label_value", "split")]
    
    # Prepare arrays
    ytr, yva, yte = tr["label_value"].values, va["label_value"].values, te["label_value"].values
    Xtr, Xva, Xte = tr[feature_cols].values, va[feature_cols].values, te[feature_cols].values

    # Determine if task is multiclass
    unique_labels = np.unique(ytr)
    is_multiclass = len(unique_labels) > 2
    num_classes = len(unique_labels) if is_multiclass else 2
    
    print(f"Task type: {'multiclass' if is_multiclass else 'binary'} ({num_classes} classes)")
    
    # We'll store test predictions here for saving
    # Initialize with metadata from test set
    df_preds = te[["person_id", "prediction_time", "label_value"]].copy().reset_index(drop=True)
    df_preds = df_preds.rename(columns={"label_value": "label_true"})

    results = {}

    if models in ("both","lightgbm"):
        print(f"Training LightGBM on {len(Xtr)} samples...")
        lgbm_params = {
            "metric": "auc_mu" if is_multiclass else "auc",
            "learning_rate": 0.03,
            "num_leaves": 64,
            "feature_fraction": 0.8,
            "lambda_l1": 0.01,
            "lambda_l2": 0.01,
            "random_state": seed,
            "n_estimators": 2000,
            "verbosity": -1
        }
        
        if is_multiclass:
            lgbm_params["objective"] = "multiclass"
            lgbm_params["num_class"] = num_classes
        else:
            lgbm_params["objective"] = "binary"

        clf_lgb = LGBMClassifier(**lgbm_params)
        clf_lgb.fit(Xtr, ytr)
        print("LightGBM training complete. Predicting...")
        
        if is_multiclass:
            prob = clf_lgb.predict_proba(Xte) # Returns (n_samples, n_classes)
            # For metrics, we pass full prob array
            results["lightgbm"] = compute_metrics(yte, prob, is_multiclass=True)
            # Save all class probabilities
            for i in range(num_classes):
                df_preds[f"prob_lightgbm_class_{i}"] = prob[:, i]
        else:
            prob = clf_lgb.predict_proba(Xte)[:,1]
            results["lightgbm"] = compute_metrics(yte, prob)
            df_preds["prob_lightgbm"] = prob

    if models in ("both","tabpfn"):
        print(f"Training TabPFN on {len(Xtr)} samples...")
        # TabPFN inherently supports multiclass
        # Subsample for TabPFN if dataset is huge, as it can be slow on large datasets
        # For anemia task with 184k rows, we might need to be careful.
        # However, TabPFN fits on small subsets anyway (N=1024 typically per forward pass), 
        # but the fit() method might take a while if Xtr is huge.
        # Given "lab_anemia" density, we might want to check size.
        
        MAX_TABPFN_TRAIN = 10000
        if len(Xtr) > MAX_TABPFN_TRAIN:
             print(f"Subsampling TabPFN training set from {len(Xtr)} to {MAX_TABPFN_TRAIN}")
             # Stratified subsample
             _, Xtr_sub, _, ytr_sub = train_test_split(Xtr, ytr, test_size=MAX_TABPFN_TRAIN, stratify=ytr, random_state=seed)
        else:
             Xtr_sub, ytr_sub = Xtr, ytr

        clf_pf = TabPFNClassifier(fit_mode='low_memory', memory_saving_mode=True, ignore_pretraining_limits=True)
        clf_pf.fit(Xtr_sub, ytr_sub)
        print("TabPFN training complete. Predicting...")
        
        prob = clf_pf.predict_proba(Xte)
        
        if is_multiclass:
             results["tabpfn"] = compute_metrics(yte, prob, is_multiclass=True)
             for i in range(num_classes):
                df_preds[f"prob_tabpfn_class_{i}"] = prob[:, i]
        else:
             prob = prob[:, 1]
             results["tabpfn"] = compute_metrics(yte, prob)
             df_preds["prob_tabpfn"] = prob

    # Save metrics
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # Save predictions
    pred_path = os.path.join(out_dir, "predictions.csv")
    df_preds.to_csv(pred_path, index=False)
    print(f"Predictions saved to: {pred_path}")
    print("Results:", results)


def main(args):
    print(f"Starting pipeline for task: {args.task}")
    task_folder = TASK_MAP[args.task]
    
    print("Reading labels...")
    labels = read_labels(args.assets_root, task_folder)
    
    print("Connecting to SQLite...")
    con = sqlite3.connect(args.sqlite_path)
    labels_table, agg = attach_labels_table(con, labels, task_folder, args.visit_anchor)
    
    print("Fetching events...")
    df = fetch_events(con, labels_table, agg, days_recent=args.days_recent)
    print(f"Events fetched: {len(df)} rows")
    
    print("Building features...")
    Xy = build_features(df, con)
    print(f"Features built. Shape: {Xy.shape}")
    
    print("Splitting by assets...")
    tr, va, te = split_by_assets(Xy, args.assets_root, task_folder)
    print(f"Split sizes - Train: {len(tr)}, Val: {len(va)}, Test: {len(te)}")
    
    print("Training models...")
    train_eval_models(tr, va, te, args.out_dir, models=args.models, seed=args.seed)
    print("Pipeline complete!")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sqlite_path", required=True)
    ap.add_argument("--assets_root", required=True)
    ap.add_argument("--task", choices=list(TASK_MAP.keys()), required=True)
    ap.add_argument("--visit_anchor", choices=["earliest","latest"], default="earliest")
    ap.add_argument("--days_recent", type=int, default=365)
    ap.add_argument("--models", choices=["lightgbm","tabpfn","both"], default="both")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(args)
