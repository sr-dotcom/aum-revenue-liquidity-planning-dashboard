"""
forecasting.py
--------------
Revenue forecasting class for Aurora Utensils Manufacturing.

This module provides:
- AuroraRevenueForecaster: Main forecasting class with fit/predict interface
- Helper functions for loading/saving trained models
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import joblib

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =============================================================================
# AURORA REVENUE FORECASTER CLASS
# =============================================================================

class AuroraRevenueForecaster:
    """
    Revenue forecasting model for Aurora Utensils Manufacturing.
    
    This class provides a complete pipeline for:
    - Building forecasting features from monthly sales data
    - Training ML models (Gradient Boosting or Random Forest)
    - Generating multi-step forecasts
    
    Parameters
    ----------
    config : Dict[str, Any]
        Configuration dictionary with model settings.
    model_type : str, optional
        Type of model to use: 'gradient_boosting' or 'random_forest'.
        Default: 'gradient_boosting'
    horizon : int, optional
        Default forecast horizon in months. Default: 12
    
    Attributes
    ----------
    model : sklearn estimator
        Fitted model object.
    feature_cols : List[str]
        List of feature column names used by the model.
    is_fitted : bool
        Whether the model has been fitted.
    
    Example
    -------
    >>> from data.load_data import load_config
    >>> config = load_config()
    >>> forecaster = AuroraRevenueForecaster(config)
    >>> forecaster.fit(df_monthly, df_ip, df_msi)
    >>> forecast = forecaster.predict(12)
    """
    
    def __init__(self, config: Dict[str, Any], 
                 model_type: str = 'gradient_boosting',
                 horizon: int = 12):
        self.config = config
        self.model_type = model_type
        self.horizon = horizon
        self.model = None
        self.feature_cols = None
        self.is_fitted = False
        self._history = None
        self._df_ip = None
        self._df_msi = None
        self._validation_metrics = None
        
    def _create_model(self):
        """Create the underlying ML model."""
        if self.model_type == 'gradient_boosting':
            return GradientBoostingRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                min_samples_split=3,
                min_samples_leaf=2,
                random_state=42
            )
        elif self.model_type == 'random_forest':
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=3,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
    
    def _fit_model(self, df: pd.DataFrame):
        """
        Fit a model on growth: revenue divided by revenue of the same month last year.
        
        Trees cannot forecast above the highest value they have learned from,
        and revenue grows every year, while growth stays in the same range.
        Needs revenue above zero in every month.
        """
        return self._create_model().fit(df[self.feature_cols], df['revenue'] / df['revenue_lag_12'])
    
    def _predict_revenue(self, model, df: pd.DataFrame) -> pd.Series:
        """Forecast growth and turn it back into revenue."""
        return model.predict(df[self.feature_cols]) * df['revenue_lag_12']
    
    def _build_features(self, df_monthly: pd.DataFrame, 
                        df_ip: pd.DataFrame = None,
                        df_msi: pd.DataFrame = None) -> pd.DataFrame:
        """Build forecasting features from monthly data."""
        # Import here to avoid circular imports
        from data.make_features import build_forecasting_features
        return build_forecasting_features(df_monthly, df_ip, df_msi)
    
    def fit(self, df_monthly: pd.DataFrame, 
            df_ip: pd.DataFrame = None, 
            df_msi: pd.DataFrame = None,
            valid_start_date: str = '2019-01-01') -> 'AuroraRevenueForecaster':
        """
        Fit the forecaster on monthly sales data.
        
        The validation metrics come from a model that has not seen the months
        from valid_start_date on. The forecast model then learns from every month.
        
        Parameters
        ----------
        df_monthly : pd.DataFrame
            Monthly sales data with columns [year_month, total_revenue, total_quantity].
        df_ip : pd.DataFrame, optional
            Industrial Production Index data.
        df_msi : pd.DataFrame, optional
            Manufacturers' Shipments data.
        valid_start_date : str, optional
            First month of the validation period. Default: '2019-01-01'
        
        Returns
        -------
        self
            Fitted forecaster instance.
        """
        # Store references for prediction
        self._df_ip = df_ip
        self._df_msi = df_msi
        
        # Build features
        df_features = self._build_features(df_monthly, df_ip, df_msi)
        
        # Drop NaN rows (from lag features)
        df_clean = df_features.dropna().copy()
        
        # Store history for future predictions
        self._history = df_features.copy()
        
        # Split train/validation
        from data.make_features import split_time_series
        train_df, valid_df = split_time_series(df_clean, valid_start_date)
        
        # Define features
        self.feature_cols = [c for c in df_clean.columns if c not in ['month', 'revenue']]
        
        # Calculate validation metrics, if there are months to train and to validate on
        self._validation_metrics = None
        if len(train_df) > 0 and len(valid_df) > 0:
            y_valid = valid_df['revenue']
            y_pred = self._predict_revenue(self._fit_model(train_df), valid_df)
            self._validation_metrics = {
                'MAE': mean_absolute_error(y_valid, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_valid, y_pred)),
                'MAPE': np.mean(np.abs((y_valid - y_pred) / y_valid.replace(0, np.nan))) * 100
            }
        
        # The forecast model learns from every month
        self.model = self._fit_model(df_clean)
        
        self.is_fitted = True
        return self
    
    def predict(self, n_months: int = None,
                df_ip_future: pd.DataFrame = None,
                df_msi_future: pd.DataFrame = None) -> pd.DataFrame:
        """
        Generate n-month ahead revenue forecast.
        
        Parameters
        ----------
        n_months : int, optional
            Number of months to forecast. Default: self.horizon (12)
        df_ip_future : pd.DataFrame, optional
            Future Industrial Production data (if available).
        df_msi_future : pd.DataFrame, optional
            Future Manufacturers' Shipments data (if available).
        
        Returns
        -------
        pd.DataFrame
            Forecast DataFrame with columns [month, revenue_forecast].
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        if n_months is None:
            n_months = self.horizon
        
        # Macro values after the last sales month are unknown unless the caller supplies them
        last_month = self._history['month'].max()

        def known(df, df_future):
            return None if df is None else pd.concat([df[df['date'] <= last_month], df_future])

        df_ip = known(self._df_ip, df_ip_future)
        df_msi = known(self._df_msi, df_msi_future)

        # Revenue is units x one assumed price, so forecast units follow from forecast revenue
        has_quantity = 'quantity_lag_1' in self.feature_cols
        if has_quantity:
            units_per_rupee = self._history['quantity_lag_1'].sum() / self._history['revenue_lag_1'].sum()

        # Future rows are built by the same function as the training rows.
        # Each forecast joins the history before the next month is built.
        months = [last_month + pd.DateOffset(months=i + 1) for i in range(n_months)]
        rows = pd.concat([self._history[['month', 'revenue']], pd.DataFrame({'month': months})],
                         ignore_index=True)
        for i in rows.index[len(self._history):]:
            if has_quantity:
                rows['total_quantity'] = rows['revenue'] * units_per_rupee
            features = self._build_features(rows, df_ip, df_msi)
            rows.loc[i, 'revenue'] = self._predict_revenue(self.model, features.loc[[i]]).iloc[0]

        forecast = rows.loc[len(self._history):, ['month', 'revenue']].reset_index(drop=True)
        return forecast.rename(columns={'revenue': 'revenue_forecast'})

    def get_validation_metrics(self) -> Dict[str, float]:
        """Get validation metrics from training."""
        if self._validation_metrics is None:
            raise RuntimeError("No validation metrics: call fit() with months before and after valid_start_date.")
        return self._validation_metrics
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from the trained model."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        
        return pd.DataFrame({
            'feature': self.feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
    
    def save(self, filepath: str):
        """Save the trained forecaster to a file."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Cannot save.")
        
        save_data = {
            'model': self.model,
            'feature_cols': self.feature_cols,
            'model_type': self.model_type,
            'horizon': self.horizon,
            'validation_metrics': self._validation_metrics,
            'history': self._history,
            'config': self.config,
            'df_ip': self._df_ip,
            'df_msi': self._df_msi
        }
        joblib.dump(save_data, filepath)
    
    @classmethod
    def load(cls, filepath: str) -> 'AuroraRevenueForecaster':
        """Load a trained forecaster from a file."""
        save_data = joblib.load(filepath)
        
        forecaster = cls(
            config=save_data['config'],
            model_type=save_data['model_type'],
            horizon=save_data['horizon']
        )
        forecaster.model = save_data['model']
        forecaster.feature_cols = save_data['feature_cols']
        forecaster._validation_metrics = save_data['validation_metrics']
        forecaster._history = save_data['history']
        forecaster._df_ip = save_data.get('df_ip')
        forecaster._df_msi = save_data.get('df_msi')
        forecaster.is_fitted = True
        
        return forecaster


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def load_trained_forecaster(config: Dict[str, Any]) -> AuroraRevenueForecaster:
    """
    Load a trained forecaster from the default model path.
    
    Parameters
    ----------
    config : Dict[str, Any]
        Configuration dictionary (used to find model path).
    
    Returns
    -------
    AuroraRevenueForecaster
        Loaded forecaster instance.
    """
    # Find project root
    from data.load_data import get_project_root
    project_root = get_project_root()
    model_path = project_root / 'models' / 'revenue_forecaster.pkl'
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    return AuroraRevenueForecaster.load(str(model_path))


def calculate_forecast_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate forecasting metrics.
    
    Parameters
    ----------
    y_true : pd.Series
        Actual values.
    y_pred : np.ndarray
        Predicted values.
    
    Returns
    -------
    Dict[str, float]
        Dictionary with MAE, RMSE, and MAPE.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true.replace(0, np.nan))) * 100
    
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}
