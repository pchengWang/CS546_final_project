python -m src.pipelines.count.run_count \
  --sqlite_path ./data/omop_db.sqlite3 \
  --assets_root ./data/assets \
  --task los \
  --visit_anchor earliest \
  --models both \
  --out_dir ./outputs/count/los_test_all

python -m src.pipelines.count.run_count \
  --sqlite_path ./data/omop_db.sqlite3 \
  --assets_root ./data/assets \
  --task los \
  --visit_anchor latest \
  --models both \
  --out_dir ./outputs/count/los_test_late

python -m src.pipelines.count.run_count \
  --sqlite_path ./data/omop_db.sqlite3 \
  --assets_root ./data/assets \
  --task pancreatic_cancer \
  --visit_anchor earliest \
  --models both \
  --out_dir ./outputs/count/panc_cancer_test_all

python -m src.pipelines.count.run_count \
  --sqlite_path ./data/omop_db.sqlite3 \
  --assets_root ./data/assets \
  --task pancreatic_cancer \
  --visit_anchor latest \
  --models both \
  --out_dir ./outputs/count/panc_cancer_test_late


python -m src.pipelines.count.run_count \
  --sqlite_path ./data/omop_db.sqlite3 \
  --assets_root ./data/assets \
  --task lab_anemia \
  --visit_anchor earliest \
  --models both \
  --out_dir ./outputs/count/anemia_test