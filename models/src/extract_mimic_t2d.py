import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Paths
BASE_DIR = Path(r"C:\Users\asus\Desktop\t2d_ML_Project\data100k")
OUT_DIR  = Path(r"C:\Users\asus\Desktop\t2d_ML_Project\data")
OUT_DIR.mkdir(exist_ok=True)

SEQ_LEN = 24   # First 24 hours of ICU stay

# ── Medical Domain Features ──────────────────────────────────────────────────
IMPORTANT_ITEMS = {
    # Vitals
    220045: "heart_rate", 220179: "sbp", 220180: "dbp", 220181: "mean_bp",
    220210: "resp_rate", 220277: "spo2", 223761: "temp_f", 220621: "glucose",
    220739: "gcs_eye", 223900: "gcs_verbal", 223901: "gcs_motor",
    # Bedside Labs
    220615: "creatinine", 220645: "sodium", 220641: "potassium", 
    225624: "bun", 220635: "magnesium", 220546: "hemoglobin",
    223835: "fio2", 223830: "ph", 227445: "lactate"
}

FEATURE_COLS = list(IMPORTANT_ITEMS.values())
VITAL_LAB_IDS = set(IMPORTANT_ITEMS.keys())

CLIP_RANGES = {
    "heart_rate": (20, 250), "sbp": (40, 250), "dbp": (20, 150), "mean_bp": (20, 150),
    "resp_rate": (4, 60), "spo2": (50, 100), "temp_f": (90, 110), "glucose": (20, 1000),
    "creatinine": (0.1, 15), "sodium": (110, 170), "potassium": (1.5, 9),
    "bun": (1, 150), "magnesium": (0.5, 8), "hemoglobin": (4, 20),
    "fio2": (21, 100), "ph": (6.8, 7.8), "lactate": (0.1, 25)
}

def main():
    # ── Step 1: Filter T2D Patients ──────────────────────────────────────────
    print("Step 1: Filtering T2D Patients...")
    diag_df = pd.read_csv(BASE_DIR / "diagnoses_icd.csv")
    codes = diag_df['icd_code'].astype(str)
    # Strict T2D definition (Exclude Type 1: endings 1, 3 in ICD-9 250.x)
    is_t2d_icd9 = codes.str.startswith('250') & codes.str.endswith(('0', '2'))
    is_t2d_icd10 = codes.str.startswith('E11')
    t2d_diag = diag_df[is_t2d_icd9 | is_t2d_icd10]
    t2d_hadm_ids = set(t2d_diag['hadm_id'].unique())
    print(f"  Total T2D Admissions: {len(t2d_hadm_ids)}")

    # Comorbidities
    comorb_map = {
        'chf': ['428', 'I50'], 'afib': ['4273', 'I48'], 
        'renal': ['585', 'N18'], 'liver': ['571', 'K7'], 'copd': ['49', 'J4']
    }
    comorb_sets = {k: set(diag_df[codes.str.startswith(tuple(v))]['hadm_id']) for k, v in comorb_map.items()}

    # ── Step 2: Load ICU Stays ───────────────────────────────────────────────
    print("Step 2: Loading ICU Stays...")
    icu = pd.read_csv(BASE_DIR / "icustays_100k.csv")
    t2d_icu = icu[icu['hadm_id'].isin(t2d_hadm_ids)].copy()
    t2d_icu['intime'] = pd.to_datetime(t2d_icu['intime'])
    t2d_icu['outtime'] = pd.to_datetime(t2d_icu['outtime'])
    # Length of stay must be >= 24h
    t2d_icu = t2d_icu[(t2d_icu['outtime'] - t2d_icu['intime']).dt.total_seconds() >= 24*3600]
    print(f"  T2D ICU Stays (>=24h): {len(t2d_icu)}")

    # Target (Mortality)
    adm = pd.read_csv(BASE_DIR / "admissions_100k.csv")
    target_dict = adm.set_index('hadm_id')['hospital_expire_flag'].to_dict()
    
    # Age
    pat = pd.read_csv(BASE_DIR / "patients_100k.csv")
    age_dict = pat.set_index('subject_id')['anchor_age'].to_dict()

    # ── Step 3: Load Data for these stays ────────────────────────────────────
    stay_ids = set(t2d_icu['stay_id'].unique())
    hadm_ids = set(t2d_icu['hadm_id'].unique())

    print("Step 3: Loading Chartevents (Medically relevant items)...")
    chunk_list = []
    for chunk in pd.read_csv(BASE_DIR / "chartevents_100k.csv", chunksize=5_000_000, 
                             usecols=['stay_id', 'itemid', 'charttime', 'valuenum']):
        chunk = chunk[chunk['stay_id'].isin(stay_ids)]
        chunk = chunk[chunk['itemid'].isin(VITAL_LAB_IDS)]
        chunk_list.append(chunk.dropna(subset=['valuenum']))
    chart_df = pd.concat(chunk_list)
    chart_df['feature'] = chart_df['itemid'].map(IMPORTANT_ITEMS)
    chart_df['charttime'] = pd.to_datetime(chart_df['charttime'])

    print("Step 4: Loading Urine...")
    urine_items = {226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227488, 227489}
    out_df = pd.read_csv(BASE_DIR / "outputevents_100k.csv", usecols=['stay_id', 'itemid', 'charttime', 'value'])
    out_df = out_df[out_df['stay_id'].isin(stay_ids) & out_df['itemid'].isin(urine_items)]
    out_df = out_df.rename(columns={'value': 'valuenum'})
    out_df['feature'] = 'urine_out'
    out_df['charttime'] = pd.to_datetime(out_df['charttime'])
    chart_df = pd.concat([chart_df, out_df[['stay_id', 'charttime', 'valuenum', 'feature']]])

    print("Step 5: Loading Infusions (Rates)...")
    inp_df = pd.read_csv(BASE_DIR / "inputevents_100k.csv", usecols=['stay_id', 'itemid', 'starttime', 'endtime', 'rate'])
    inp_df = inp_df[inp_df['stay_id'].isin(stay_ids)]
    vaso_ids = {221906, 221289, 221668, 221749, 222315}
    ins_ids  = {223258, 223262}
    
    infusion_rows = []
    for _, row in inp_df.iterrows():
        try:
            label = 'vaso_rate' if row['itemid'] in vaso_ids else ('insulin_rate' if row['itemid'] in ins_ids else None)
            if not label or np.isnan(row['rate']): continue
            start, end = pd.to_datetime(row['starttime']), pd.to_datetime(row['endtime'])
            for t in pd.date_range(start.floor('H'), end.ceil('H'), freq='1H'):
                infusion_rows.append({'stay_id': row['stay_id'], 'charttime': t, 'valuenum': row['rate'], 'feature': label})
        except: continue
    chart_df = pd.concat([chart_df, pd.DataFrame(infusion_rows)])

    # Final Features
    TIME_FEATURES = FEATURE_COLS + ['urine_out', 'insulin_rate', 'vaso_rate']
    
    # ── Step 6: Process each stay ────────────────────────────────────────────
    print("Step 6: Processing ICU Stays (First 24h)...")
    X, y = [], []
    for _, stay in t2d_icu.iterrows():
        sid, hid, pid = stay['stay_id'], stay['hadm_id'], stay['subject_id']
        start_time = stay['intime']
        
        # Get data for this stay in first 24h
        mask = (chart_df['stay_id'] == sid) & (chart_df['charttime'] >= start_time) & \
               (chart_df['charttime'] < start_time + pd.Timedelta(hours=24))
        stay_data = chart_df[mask].copy()
        if stay_data.empty: continue
        
        # Pivot
        pivoted = stay_data.pivot_table(index='charttime', columns='feature', values='valuenum', aggfunc='mean')
        pivoted = pivoted.reindex(pd.date_range(start_time, start_time + pd.Timedelta(hours=23), freq='1H'))
        
        # Fill missing
        for f in TIME_FEATURES:
            if f not in pivoted.columns: pivoted[f] = np.nan
        pivoted = pivoted[TIME_FEATURES]
        # Rates/Urine default to 0
        for f in ['urine_out', 'insulin_rate', 'vaso_rate']: pivoted[f] = pivoted[f].fillna(0)
        pivoted = pivoted.ffill().bfill().fillna(0) # Final fallback
        
        # Static Features
        age = (age_dict.get(pid, 65) - 18) / 82
        comorbs = [1.0 if hid in comorb_sets[k] else 0.0 for k in comorb_map.keys()]
        static = np.tile([age] + comorbs, (24, 1))
        
        full_seq = np.concatenate([pivoted.values, static], axis=1)
        if not np.isnan(full_seq).any():
            X.append(full_seq)
            y.append(target_dict.get(hid, 0))

    X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
    print(f"Final Dataset: {X.shape}, Mortality Rate: {y.mean():.4f}")

    # Split & Scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    scaler = StandardScaler()
    D = X_train.shape[2]
    X_train = scaler.fit_transform(X_train.reshape(-1, D)).reshape(X_train.shape)
    X_test = scaler.transform(X_test.reshape(-1, D)).reshape(X_test.shape)

    # Save
    print("Step 7: Saving...")
    np.save(OUT_DIR / "X_train.npy", X_train)
    np.save(OUT_DIR / "y_train.npy", y_train)
    np.save(OUT_DIR / "X_test.npy", X_test)
    np.save(OUT_DIR / "y_test.npy", y_test)
    
    # Subsampled for speed if needed
    np.save(OUT_DIR / "X_train_sub.npy", X_train[:250000]) 
    np.save(OUT_DIR / "y_train_sub.npy", y_train[:250000])

    print(f"DONE! Samples: {len(X)}")

if __name__ == "__main__":
    main()
