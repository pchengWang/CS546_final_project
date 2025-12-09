import argparse
import pandas as pd
import re
import os
import numpy as np
import json
from datetime import datetime

# Data file path
EVENT_DATA_PATH = "EHRSHOT_MEDS/data/data.parquet"
MEDICAL_CODE_PATH = "EHRSHOT_MEDS/metadata/codes.parquet"
NOTES_DATA_PATH = "note.csv"
CONCEPT_DATA_PATH = "concept.csv"
LOS_LABEL_PATH = "EHRSHOT_MEDS/labels/guo_los/labels.parquet"
PAN_LABEL_PATH = "EHRSHOT_MEDS/labels/lab_thrombocytopenia/labels.parquet"
ANEMIA_LABEL_PATH = "EHRSHOT_MEDS/labels/lab_anemia/labels.parquet"
CARE_SITE_DATA_PATH = "care_site.csv"
MEDS_OMOP_DATA_DIR = "meds_omop_ehrshot/data"

# defined helper
SPECIMEN_MAP = {
    "serum or plasma": "Serum/Plasma",
    "blood": "Blood",
    "urine": "Urine",
    "platelet poor plasma": "Platelet-poor Plasma",
}

TIME_BUCKET = {
    "0min" : 0,
    "5min" : np.timedelta64(5, 'm'),
    "1h" : np.timedelta64(1, 'h'),
    "6h" : np.timedelta64(6, 'h'),
    "12h" : np.timedelta64(12, 'h'),
    "1d" : np.timedelta64(1, 'D'),
    "3d" : np.timedelta64(3, 'D'),
    "7d" : np.timedelta64(7, 'D'),
    "14d" : np.timedelta64(14, 'D'),
    "30d" : np.timedelta64(30, 'D'),
    "90d" : np.timedelta64(90, 'D'),
    "180d" : np.timedelta64(180, 'D'),
    "365d+" : np.timedelta64(365, 'D'),
}

OUNCE_TO_KG = 0.0283495
F_TO_C = lambda x: (x-32) * (5/9)


# cohort construction for different tasks
def cohort_construction(events:pd.DataFrame, labels:pd.DataFrame):
    filtered_patients = labels['subject_id'].unique()

    # filtering Criteria
    minimal_criteria = {
        'min_events': 1000,
        'min_timeline_days': 20000,
        'min_event_type': 9,
        'must_have_labels': ['guo_los']
    }

    patient_stats = events.groupby('subject_id').agg(
        total_events=('code', 'count'),
        first_event=('time', 'min'),
        last_event=('time', 'max'),
        event_types=('omop_table', 'nunique')
    ).reset_index()

    patient_stats['timeline_days'] = (
        pd.to_datetime(patient_stats['last_event']) -
        pd.to_datetime(patient_stats['first_event'])
    ).dt.days

    # Filter
    mask = (
        (patient_stats['subject_id'].isin(filtered_patients)) &
        (patient_stats['total_events'] >= minimal_criteria['min_events']) &
        (patient_stats['timeline_days'] >= minimal_criteria['min_timeline_days']) &
        (patient_stats['event_types'] >= minimal_criteria['min_event_type'])
    )

    cohort_ids = patient_stats[mask]['subject_id'].values
    print(f"Cohort size: {len(cohort_ids)}")

    cohort_df = pd.DataFrame()
    # Extract same patients from OMOP_MEDS
    MEDS_OMOP_LABEL_COUNT = 100
    for i in range(MEDS_OMOP_LABEL_COUNT):
        shard = pd.read_parquet(f'{MEDS_OMOP_DATA_DIR}/data_{i}.parquet')
        cur_chunk = shard[shard['subject_id'].isin(cohort_ids)]
        if not cur_chunk.empty:
            cohort_df = pd.concat([cohort_df, cur_chunk])

    return cohort_df


def cohort_data_enrichment(cohort_df:pd.DataFrame, concept_df:pd.DataFrame, notes_df:pd.DataFrame):
    valid_mask = cohort_df['code'].apply(is_valid_code_format)
    cohort_df_valid = cohort_df[valid_mask]

    lookup_df = concept_df[['vocabulary_id', 'concept_code', 'concept_name', 'domain_id', 'concept_class_id']].copy()

    cohort_df_valid[['vocabulary_id', 'concept_code']] = cohort_df_valid['code'].str.split('/', expand=True)

    # merge concpet
    cohort_df_merge = cohort_df_valid.merge(
        lookup_df,
        on=['vocabulary_id', 'concept_code'],
        how='left'
    )

    note_lookup_df = notes_df[['note_id', 'note_title']].copy()
    note_lookup_df['note_id'] = note_lookup_df['note_id'].astype(str)

    # merge notes content
    cohort_df_merge = cohort_df_merge.merge(
        note_lookup_df,
        on=['note_id'],
        how='left'
    )

    # drop unnecessary columns info due to lack of details
    cohort_df_merge = cohort_df_merge.drop(['provider_id'], axis=1)
    cohort_df_merge = cohort_df_merge.drop(['clarity_table'], axis=1)

    # Load care site info
    care_site_df = pd.read_csv(CARE_SITE_DATA_PATH)
    care_site_lookup_df = care_site_df[['care_site_id', 'care_site_name']].copy()
    care_site_lookup_df['care_site_id'] = care_site_lookup_df['care_site_id'].astype(str)

    # merge care site location info
    cohort_df_merge = cohort_df_merge.merge(
        care_site_lookup_df,
        on=['care_site_id'],
        how='left'
    )

    # drop unnecessary ids
    cohort_df_merge = cohort_df_merge.drop(['vocabulary_id', 'concept_code'], axis=1)
    cohort_df_merge = cohort_df_merge.drop(['end'], axis=1)
    cohort_df_merge = cohort_df_merge[cohort_df_merge['code'] != "Domain/OMOP generated"]
    cohort_df_merge = cohort_df_merge.drop(['care_site_id', 'visit_id'], axis=1)

    return cohort_df_merge


def is_valid_code_format(code):
    parts = code.split('/')
    return len(parts) == 2

def _norm_specimen(raw):
    if not raw: return None
    s = raw.strip().lower()
    return SPECIMEN_MAP.get(s, raw.strip().title())

def clean_event_desc(desc: str, unit= None) -> str:
    """
    Make a short, training-friendly title from a medical code description, i.e. LOINC.
    Examples:
      - "ABO and Rh group (Blood)" -> "ABO and Rh Group (Blood)"
      - "Monocytes/100 leukocytes (Blood by Automated count)" -> "Monocytes (% of WBC, Blood)"
      - "INR (Platelet poor plasma by Coagulation assay)" -> "INR (Platelet-poor Plasma)"
      - "Epithelial cells.squamous (Urine sediment by Microscopy high power field)" -> "Squamous Epithelial Cells (Urine, HPF)"
      - "Alkaline phosphatase (Serum or Plasma)" -> "Alkaline Phosphatase (Serum/Plasma)"
    """
    if not isinstance(desc, str) or not desc.strip():
        return None
    s = desc.strip()

    # 1) Remove bracketed measurement hints like [Mass/volume]
    s = re.sub(r"\[[^\]]+\]", "", s).strip()

    # 2) Pull parenthetical tail (specimen/method) if present
    paren = None
    m_paren = re.search(r"\(([^)]+)\)\s*$", s)
    if m_paren:
        paren = m_paren.group(1).strip()
        s = s[:m_paren.start()].strip()

    # 3) If there is “in X” pattern, capture specimen; else use parentheses content (before any " by ")
    specimen = None
    m_in = re.search(r"\bin\s+([A-Za-z][A-Za-z\s/]+)$", s)
    if m_in:
        specimen = _norm_specimen(m_in.group(1))
        s = re.sub(r"\bin\s+[A-Za-z][A-Za-z\s/]+$", "", s).strip()
    elif paren:
        # split "(Specimen by Method)" or "(Specimen)" or complex phrases
        # handle urine microscopy HPF case
        p = paren
        # special: "Urine sediment by Microscopy high power field"
        if re.search(r"urine sediment", p, re.I):
            specimen = "Urine, HPF"
        else:
            # take left side before " by "
            specimen_pre = re.split(r"\s+by\s+", p, 1)[0].strip()
            specimen = _norm_specimen(specimen_pre)

    # 4) Drop method phrases remaining in s like "by Automated count"
    s = re.split(r"\s+by\s+", s, 1)[0].strip()

    # 5) Normalize analyte wording
    s = s.replace("Epithelial cells.squamous", "Squamous Epithelial Cells")
    s = s.replace("GFR (MDRD)", "GFR (MDRD)")  # placeholder for longer phrase mapping
    s = re.sub(r"\s{2,}", " ", s).strip()

    # 6) Capitalize nicely (keep existing acronyms)
    def smart_cap(w):
        if w.isupper() or w.upper() in {"ABO","INR","HPF","WBC"}:
            return w.upper()
        return w[:1].upper() + w[1:] if w else w

    tokens = re.split(r"(\s+|/)", s)  # keep separators like '/' for “Monocytes/100”
    s_cap = "".join(smart_cap(tok) if tok.strip() and tok not in {" ", "\t", "/"} else tok for tok in tokens)

    # 7) Special patterns
    # a) "/100 leukocytes" -> "(% of WBC, Specimen)"
    if re.search(r"/\s*100\s+leukocytes", s_cap, re.I):
        s_cap = re.sub(r"/\s*100\s+leukocytes", "", s_cap, flags=re.I).strip()
        # Build suffix later with specimen

        pct_of_wbc = True
    else:
        pct_of_wbc = False

    # 8) Specimen normalization tweaks
    if specimen:
        # Normalize "Serum or Plasma" etc already done
        pass

    # 9) Use unit hint to tag absolute # counts for diffs (optional)
    number_hint = unit and re.search(r"(?:^|/)(uL|µL)|K/uL|10\^3/uL", unit, re.I)

    # 10) Compose final name
    suffix = ""
    if pct_of_wbc:
        if specimen:
            suffix = f" (% of WBC, {specimen})"
        else:
            suffix = " (% of WBC)"
    elif number_hint and specimen:
        suffix = f" (#, {specimen})"
    elif specimen:
        suffix = f" ({specimen})"

    name = (s_cap + suffix).strip()
    # Minor cleanups
    name = name.replace("  ", " ")
    name = re.sub(r"\s+,", ",", name)
    return name


def process_events(patient_stream:pd.DataFrame, labels:pd.DataFrame, task:str="los"):
    demographis_df = patient_stream[patient_stream['table'] == "person"]
    patient_demo = {'subject_id':str(demographis_df['subject_id'].to_list()[0]), "birthdate":str(demographis_df['time'].to_list()[0])}

    if task == "los":
        cutoff_time = labels['prediction_time'].values
        label = labels['boolean_value'].values
        cutoff_time = [{"cutoff":str(cutoff_time[i]), "label":str(label[i])} for i in range(len(cutoff_time))]
    elif task == "pan_diag":
        cutoff_time = labels['prediction_time'].values
        label = labels['integer_value'].values
        cutoff_time = [{"cutoff":str(cutoff_time[i]), "label":str(label[i])} for i in range(len(cutoff_time))]
    elif task == "anemia":
        cutoff_time = labels['prediction_time'].values
        label = labels['integer_value'].values
        cutoff_time = [{"cutoff":str(cutoff_time[i]), "label":str(label[i])} for i in range(len(cutoff_time))]
    
    history = []

    for idx, row in demographis_df.iterrows():
        patient_demo[row['domain_id']] = row['concept_name']
    
    events_df = patient_stream[patient_stream['table'] != "person"]

    is_first = True
    prev_time = None

    for idx, row in events_df.iterrows():
        row_filtered = row.dropna().astype(str).to_dict().copy()
        row_filtered['TIME'] = str(row_filtered['time'])
        row_filtered['EVENT'] = row_filtered.pop('domain_id').lower()
        row_filtered['CODE'] = row_filtered['code'].replace("/", ":")

        # Deal with time delta
        if is_first:
            prev_time = datetime.strptime(row_filtered['TIME'], "%Y-%m-%d %H:%M:%S")
            prev_time = np.datetime64(prev_time)
            row_filtered['time_delta'] = '0min'
            is_first = False
        else:
            cur_time = datetime.strptime(row_filtered['TIME'], "%Y-%m-%d %H:%M:%S")
            cur_time = np.datetime64(cur_time)
            delta = cur_time - prev_time
            with_in_one_yr = False
            for key, val in TIME_BUCKET.items():
                if delta > val:
                    continue
                row_filtered['time_delta'] = key
                with_in_one_yr = True
                break
            if not with_in_one_yr:
                row_filtered['time_delta'] = '365d+'
            prev_time = cur_time

        # Deal with measurement, observation, lab tests, drugs discrapency
        if row_filtered['EVENT'] == "observation":
            row_filtered['DESC'] = row_filtered['concept_name'].replace("||", "")
            if row_filtered.get("unit") and row_filtered.get("numeric_value"):
                row_filtered['EVENT'] = "measurement"
                row_filtered['numeric_value'] = round(float(row_filtered['numeric_value']), 2)
        elif row_filtered['EVENT'] == "measurement":
            if "lab" in row_filtered['concept_class_id'].lower():
                row_filtered['EVENT'] = "lab"
                row_filtered['DESC'] = clean_event_desc(row_filtered['concept_name'].replace("||", ""))
            elif "observ" in row_filtered['concept_class_id'].lower():
                row_filtered['DESC'] = row_filtered['concept_name'].replace("||", "")
            else:
                row_filtered['DESC'] = row_filtered['concept_class_id'] + ": " + row_filtered['concept_name'].replace("||", "")
            
            if row_filtered.get("numeric_value"):
                row_filtered['numeric_value'] = round(float(row_filtered['numeric_value']), 2)
        # Deal with Drugs
        elif row_filtered['EVENT'] == "drug":
            row_filtered['DESC'] = row_filtered['concept_name'].replace("||", "")
        else:
            row_filtered['DESC'] = row_filtered['concept_name'].replace("||", "")
        

        # Remove unnecessary info
        if "measurement site" in row_filtered['DESC']:
            continue

        # Deal with note type and meas value mis-align
        if row_filtered['EVENT'] == "note":
            row_filtered.pop('note_id')
        elif row_filtered['EVENT'] == "meas value":
            row_filtered['EVENT'] = "note"
            row_filtered.pop('note_id')
        
        # Remove unnecessary info
        if row_filtered['EVENT'] == "observation":
            if row_filtered.get("text_value") and "OMOP" in row_filtered['text_value']:
                continue
            elif "smok" in row_filtered['DESC'].lower():
                continue
        
        # Unit Conversion, infilling, removing
        if "weight" in row_filtered['DESC']:
            if row_filtered.get("unit") and row_filtered['unit'] == "ounces":
                body_weight = float(row_filtered['numeric_value']) * OUNCE_TO_KG
                row_filtered['numeric_value'] = round(body_weight, 2)
                row_filtered['unit'] = "kg"
            elif row_filtered.get("numeric_value") and float(row_filtered['numeric_value']) > 1000:
                body_weight = float(row_filtered['numeric_value']) * OUNCE_TO_KG
                row_filtered['numeric_value'] = round(body_weight, 2)
                row_filtered['unit'] = "kg"
            else:
                continue
        elif "temp" in row_filtered['DESC']:
            if row_filtered.get("unit") and row_filtered['unit'] == "F":
                body_temp = F_TO_C(float(row_filtered['numeric_value']))
                row_filtered['numeric_value'] = round(body_temp, 1)
                row_filtered['unit'] = "C"
            elif row_filtered.get("numeric_value") and float(row_filtered['numeric_value']) > 50:
                body_temp = F_TO_C(float(row_filtered['numeric_value']))
                row_filtered['numeric_value'] = round(body_temp, 1)
                row_filtered['unit'] = "C"
            else:
                continue
        elif "surface" in row_filtered['DESC']:
            if row_filtered.get("numeric_value") and float(row_filtered['numeric_value']) > 0:
                if not row_filtered.get('unit'):
                    row_filtered['unit'] = "sq meters"
            else:
                continue

        row_filtered.pop('table')
        row_filtered.pop('concept_name')
        row_filtered.pop('concept_class_id')
        row_filtered.pop('subject_id')
        row_filtered.pop("code")
        row_filtered.pop("time")

        if "numeric_value" in row_filtered.keys():
            row_filtered["VAL"] = row_filtered["numeric_value"]
            row_filtered.pop("numeric_value")
            if "unit" in row_filtered.keys():
                row_filtered['UNIT'] = row_filtered["unit"]
                row_filtered.pop("unit")
        elif "text_value" in row_filtered.keys():
            row_filtered["VAL"] = row_filtered["text_value"]
            row_filtered.pop("text_value")
            if "unit" in row_filtered.keys():
                row_filtered['UNIT'] = row_filtered["unit"]
                row_filtered.pop("unit")
    
        desired_order = ["time_delta", "TIME", "EVENT", "CODE", "DESC", "VAL", "UNIT"]
        row_filtered = {key: row_filtered[key] for key in desired_order if key in row_filtered}

        history.append(row_filtered)

    return {"patient": patient_demo, "cutoff_time": cutoff_time, "history": history}


def main(task:str="los"):
    events = pd.read_parquet(EVENT_DATA_PATH)
    note_df = pd.read_parquet(NOTES_DATA_PATH)
    concept_df = pd.read_csv(CONCEPT_DATA_PATH)

    if task == "los":
        los_labels = pd.read_parquet(LOS_LABEL_PATH)
        cohort_df = cohort_construction(events, los_labels)
        cohort_df_merge = cohort_data_enrichment(cohort_df, concept_df, note_df)
    elif task == "pan_diag":
        pan_labels = pd.read_parquet(PAN_LABEL_PATH)
        cohort_df = cohort_construction(events, pan_labels)
        cohort_df_merge = cohort_data_enrichment(cohort_df, concept_df, note_df)
    elif task == "anemia":
        anemia_labels = pd.read_parquet(ANEMIA_LABEL_PATH)
        cohort_df = cohort_construction(events, anemia_labels)
        cohort_df_merge = cohort_data_enrichment(cohort_df, concept_df, note_df)

    for i in range(len(cohort_df_merge['subject_id'].unique())):
        cur_subject_id = cohort_df_merge['subject_id'].unique()[i]
        print(f"cur_patient: {cur_subject_id}")

        cur_patient_df = cohort_df_merge[cohort_df_merge['subject_id'] == cur_subject_id]
        cur_patient_label = los_labels[los_labels['subject_id'] == cur_subject_id]

        cur_patient = process_events(cur_patient_df, cur_patient_label, task=task)

        os.makedirs(f'patient_json_data/{task}', exist_ok=True)
        with open(f"patient_json_data/{task}/patient_{cur_subject_id}.json", "w+") as f:
            json.dump(cur_patient, f, indent=4)

# argparse
def get_parser():
    parser = argparse.ArgumentParser(description="Process Patient Data")
    parser.add_argument('--task', required=True, choices=['los', 'pan_diag', 'anemia'])
    
    return parser

if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    main(task=args.task)