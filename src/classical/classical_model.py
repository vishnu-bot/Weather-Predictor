from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

def build_model(preprocessor):
    """
    Builds the model pipeline with Gradient Boosting Regressor
    for weather temperature prediction.
    """
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42))
    ])
    
    return model
