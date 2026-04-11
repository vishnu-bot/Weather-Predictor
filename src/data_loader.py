import pandas as pd
import os

TARGET_COLUMN = 'BASEL_temp_mean'

def load_data(filepath='data/weather_prediction_dataset.csv'):
    """
    Loads the weather prediction dataset.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    
    return df

def clean_data(df):
    """
    Cleans the data:
    - Drops 'DATE' and 'MONTH' (non-feature columns).
    - Drops all BASEL columns EXCEPT the target (BASEL_temp_mean)
      to prevent target leakage from Basel's own weather readings.
    - Drops duplicates and rows with missing values.
    """
    # Drop date columns
    for col in ['DATE', 'MONTH']:
        if col in df.columns:
            df = df.drop(columns=[col])
    
    # Drop all BASEL columns except the target to prevent leakage
    basel_cols_to_drop = [c for c in df.columns 
                         if c.startswith('BASEL_') and c != TARGET_COLUMN]
    df = df.drop(columns=basel_cols_to_drop)
    
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Drop rows with NaN values
    df = df.dropna()
    
    if len(df) > 1000:
        df = df.tail(1000)
        
    return df
