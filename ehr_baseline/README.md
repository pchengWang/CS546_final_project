 
TabFN baseline including:
1) **Database build** (from raw EHRSHOT OMOP CSVs)  
2) **Count-based** modeling (LightGBM & TabPFN)  
3) **CLMBR fallback** (bag-of-events embedding + LightGBM)  

> **Data not included.** Place your own EHRSHOT assets/OMOP tables under `data/` when running locally.

## Environment
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data layout (expected at runtime)
```
data/
  assets/
    splits/person_id_map.csv
    benchmark/<task>/labeled_patients.csv   # los | readmission | pancreatic_cancer | acute_mi | lab_anemia
  raw_omop/                                 # optional: CSVs to rebuild SQLite
```

### Build SQLite from OMOP CSVs
```bash
python -m src.data.build_ehrshot_db \
  --omop_csv_dir ./data/raw_omop \
  --out_sqlite   ./data/omop_db.sqlite3
```

## Pipelines
### Count-based baseline
```bash
python -m src.pipelines.count.run_count \
  --sqlite_path ./data/omop_db.sqlite3 \
  --assets_root ./data/assets \
  --task acute_mi \
  --visit_anchor earliest \
  --models both \
  --out_dir ./outputs/count/acute_mi_earliest
```

### CLMBR fallback (bag-of-events)
```bash
python -m src.pipelines.clmbr.run_clmbr \
  --sqlite_path ./data/omop_db.sqlite3 \
  --assets_root ./data/assets \
  --task acute_mi \
  --visit_anchor earliest \
  --backend fallback \
  --out_dir ./outputs/clmbr/acute_mi_earliest
```

## Convenience scripts
```bash
bash scripts/run_count.sh  acute_mi earliest
bash scripts/run_clmbr.sh  acute_mi earliest
bash scripts/reproduce_all.sh  acute_mi earliest
```
`reproduce_all.sh` now runs only the count and CLMBR pipelines.