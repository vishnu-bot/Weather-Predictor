import pandas as pd
import os

TARGET_COLUMN = 'soil_moisture_0_to_7cm_mean'

def load_data(filepath='data/2000_2025_Monthly_with_Soil_moisture.csv'):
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
    # Drop date/seasonal columns
    cols_to_drop = ['DATE', 'MONTH', 'Cotton_Yield', 'Maize_Yield', 'Rice_Yield', 'Sugarcane_Yield']
    for col in cols_to_drop:
        if col in df.columns:
            df = df.drop(columns=[col])
    
    # Drop all BASEL columns except the target to prevent leakage
    basel_cols_to_drop = [c for c in df.columns 
                         if c.startswith('BASEL_') and c != TARGET_COLUMN]
    df = df.drop(columns=basel_cols_to_drop)

    # Encode categorical spatial boundaries natively before scaling
    if 'city' in df.columns or 'season' in df.columns:
        df = pd.get_dummies(df, columns=[c for c in ['city', 'season'] if c in df.columns], drop_first=True)
        
    # Convert booleans to float for PyTorch
    for col in df.columns:
        if df[col].dtype == 'bool':
            df[col] = df[col].astype(float)
    
    # Drop duplicates
    df = df.drop_duplicates()
    
    # Drop rows with NaN values
    df = df.dropna()
    
    # Limit to exactly 500 data points globally per user request
    if len(df) > 500:
        df = df.tail(500)
    
    return df
