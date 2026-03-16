"""
data_loader.py
--------------
Loads, merges, and cleans all raw datasets into a single analysis-ready DataFrame.
Produces: data/processed/dengue_master.csv
"""

import pandas as pd
import numpy as np
import os

RAW = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
PROCESSED = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')

# State name normalization (handles NYC being folded into New York)
STATE_ALIASES = {
    'New York City': 'New York',
    'District of Columbia': 'District of Columbia',
}

def load_dengue():
    df = pd.read_csv(os.path.join(RAW, 'cdc_dengue_cases.csv'))
    df['state'] = df['state'].replace(STATE_ALIASES)
    # Sum NYC + NY into New York
    df = df.groupby(['year', 'state'], as_index=False)['dengue_cases'].sum()
    return df

def load_temperature():
    df = pd.read_csv(os.path.join(RAW, 'noaa_temperature.csv'))
    return df

def load_precipitation():
    df = pd.read_csv(os.path.join(RAW, 'noaa_precipitation.csv'))
    return df

def load_demographics():
    df = pd.read_csv(os.path.join(RAW, 'census_demographics.csv'))
    return df

def build_master():
    print("Loading datasets...")
    dengue = load_dengue()
    temp = load_temperature()
    precip = load_precipitation()
    demo = load_demographics()

    print(f"  Dengue: {dengue.shape}")
    print(f"  Temperature: {temp.shape}")
    print(f"  Precipitation: {precip.shape}")
    print(f"  Demographics: {demo.shape}")

    # Merge all on state + year
    df = dengue.merge(temp, on=['state', 'year'], how='left')
    df = df.merge(precip, on=['state', 'year'], how='left')
    df = df.merge(demo, on=['state', 'year'], how='left')

    # Feature engineering
    df['cases_per_100k'] = (df['dengue_cases'] / df['population']) * 100_000
    df['cases_per_100k'] = df['cases_per_100k'].round(4)

    # Binary outbreak label: top quartile of cases_per_100k OR >= 5 absolute cases
    threshold = df['cases_per_100k'].quantile(0.75)
    df['outbreak'] = ((df['cases_per_100k'] >= threshold) | (df['dengue_cases'] >= 5)).astype(int)

    # Log-transform income (reduces skew)
    df['log_income'] = np.log(df['median_household_income'])

    # Handle missing values
    df = df.fillna(0)

    print(f"\nMaster dataset shape: {df.shape}")
    print(f"Outbreak prevalence: {df['outbreak'].mean():.1%}")
    print(f"\nSample:\n{df.head()}")

    os.makedirs(PROCESSED, exist_ok=True)
    df.to_csv(os.path.join(PROCESSED, 'dengue_master.csv'), index=False)
    print(f"\nSaved to data/processed/dengue_master.csv")
    return df

if __name__ == '__main__':
    df = build_master()
