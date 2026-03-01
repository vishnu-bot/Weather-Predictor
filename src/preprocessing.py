from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def get_preprocessor():
    """
    Returns a sklearn Pipeline for preprocessing weather features.
    All features are numerical, so we just impute missing values and scale.
    """
    preprocessor = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    return preprocessor
