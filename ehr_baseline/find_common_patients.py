import pandas as pd
import os
import random

# Configuration
ASSETS_ROOT = "./data/assets"
TASKS = ["guo_los", "pancreatic_cancer", "lab_anemia", "readmission"]
SPLIT_FILE = os.path.join(ASSETS_ROOT, "splits", "person_id_map.csv")

# Desired counts
N_TEST = 10
N_VAL = 10
N_TRAIN = 50

def main():
    print(f"Finding patients present in ALL {len(TASKS)} tasks: {TASKS}...")
    
    common_pids = None
    
    # 1. Find intersection of tasks
    for task in TASKS:
        path = os.path.join(ASSETS_ROOT, "benchmark", task, "labeled_patients.csv")
        if not os.path.exists(path):
            print(f"❌ Error: File not found: {path}")
            return
            
        print(f"Reading {task}...")
        df = pd.read_csv(path)
        pids = set(df['patient_id'].unique())
        print(f"  -> {len(pids)} patients")
        
        if common_pids is None:
            common_pids = pids
        else:
            common_pids = common_pids.intersection(pids)
    
    print("-" * 40)
    print(f"✅ Found {len(common_pids)} patients common to ALL tasks.")

    # 2. Check against original splits
    print(f"Reading original splits from {SPLIT_FILE}...")
    if not os.path.exists(SPLIT_FILE):
         print("❌ Error: Split file not found!")
         return

    df_split = pd.read_csv(SPLIT_FILE)
    # Ensure lowercase columns
    df_split.columns = [c.lower() for c in df_split.columns]
    
    # Filter split map to only include our common patients
    df_common_splits = df_split[df_split['person_id'].isin(common_pids)]
    
    train_candidates = df_common_splits[df_common_splits['split'] == 'train']['person_id'].tolist()
    val_candidates = df_common_splits[df_common_splits['split'] == 'val']['person_id'].tolist()
    test_candidates = df_common_splits[df_common_splits['split'] == 'test']['person_id'].tolist()
    
    print(f"Available common patients by split:")
    print(f"  Train: {len(train_candidates)} (Need {N_TRAIN})")
    print(f"  Val:   {len(val_candidates)} (Need {N_VAL})")
    print(f"  Test:  {len(test_candidates)} (Need {N_TEST})")
    
    # 3. Select random samples
    # We ONLY want Train and Val (user has their own Test set)
    selected_train = random.sample(train_candidates, min(len(train_candidates), N_TRAIN))
    selected_val = random.sample(val_candidates, min(len(val_candidates), N_VAL))
    

    full_list = selected_train + selected_val
    
    
    print(f"\nTotal selected: {len(full_list)} (Train + Val)")

if __name__ == "__main__":
    main()

