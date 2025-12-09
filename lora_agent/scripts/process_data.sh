# Prepare LOS prediction data
python src/utils/process_data.py --task "los"

# Prepare Pancreatic Cancer prediction data
python src/utils/process_data.py --task "pan_diag"

# Prepare Anemia prediction data
python src/utils/process_data.py --task "anemia"