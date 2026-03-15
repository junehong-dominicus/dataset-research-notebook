"""Data cleaning and preprocessing utilities."""

import pandas as pd
import numpy as np
from typing import Union, List, Optional, Dict, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
import logging

logger = logging.getLogger(__name__)


class DataCleaner:
    """A comprehensive data cleaning and preprocessing toolkit."""

    def __init__(self):
        """Initialize the DataCleaner."""
        self.scalers = {}
        self.encoders = {}

    def handle_missing_values(self, df: pd.DataFrame,
                            strategy: str = 'auto',
                            columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Handle missing values in the dataset.

        Args:
            df: Input dataframe
            strategy: Strategy for handling missing values
                     ('mean', 'median', 'mode', 'drop', 'knn', 'auto')
            columns: Specific columns to process (None for all)

        Returns:
            pandas.DataFrame: DataFrame with missing values handled
        """
        df_clean = df.copy()
        target_cols = columns or df_clean.columns

        logger.info(f"Handling missing values with strategy: {strategy}")

        for col in target_cols:
            if df_clean[col].isnull().sum() == 0:
                continue

            if strategy == 'auto':
                # Auto-select strategy based on data type
                if df_clean[col].dtype in ['int64', 'float64']:
                    if df_clean[col].isnull().sum() / len(df_clean) < 0.1:
                        # Less than 10% missing, use mean/median
                        strategy_col = 'mean' if self._is_normal_distribution(df_clean[col]) else 'median'
                    else:
                        strategy_col = 'knn'
                else:
                    strategy_col = 'mode'
            else:
                strategy_col = strategy

            if strategy_col == 'drop':
                df_clean = df_clean.dropna(subset=[col])
                logger.info(f"Dropped rows with missing values in {col}")
            elif strategy_col in ['mean', 'median', 'mode']:
                imputer = SimpleImputer(strategy=strategy_col)
                df_clean[col] = imputer.fit_transform(df_clean[[col]]).ravel()
                logger.info(f"Imputed missing values in {col} using {strategy_col}")
            elif strategy_col == 'knn':
                if df_clean[col].dtype in ['int64', 'float64']:
                    imputer = KNNImputer(n_neighbors=5)
                    df_clean[col] = imputer.fit_transform(df_clean[[col]]).ravel()
                    logger.info(f"Imputed missing values in {col} using KNN")
                else:
                    # Fallback to mode for categorical
                    mode_val = df_clean[col].mode()[0]
                    df_clean[col].fillna(mode_val, inplace=True)
                    logger.info(f"Imputed missing values in {col} using mode (fallback)")

        return df_clean

    def remove_duplicates(self, df: pd.DataFrame,
                         subset: Optional[List[str]] = None,
                         keep: str = 'first') -> pd.DataFrame:
        """Remove duplicate rows from the dataset.

        Args:
            df: Input dataframe
            subset: Columns to consider for duplicates (None for all columns)
            keep: Which duplicate to keep ('first', 'last', False)

        Returns:
            pandas.DataFrame: DataFrame with duplicates removed
        """
        initial_rows = len(df)
        df_clean = df.drop_duplicates(subset=subset, keep=keep)
        removed_rows = initial_rows - len(df_clean)

        logger.info(f"Removed {removed_rows} duplicate rows")
        return df_clean

    def handle_outliers(self, df: pd.DataFrame,
                       method: str = 'iqr',
                       threshold: float = 1.5,
                       columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Handle outliers in numerical columns.

        Args:
            df: Input dataframe
            method: Method for outlier detection ('iqr', 'zscore')
            threshold: Threshold for outlier detection
            columns: Specific columns to process (None for numerical columns)

        Returns:
            pandas.DataFrame: DataFrame with outliers handled
        """
        df_clean = df.copy()
        target_cols = columns or df_clean.select_dtypes(include=[np.number]).columns

        logger.info(f"Handling outliers using {method} method")

        for col in target_cols:
            if method == 'iqr':
                outliers = self._detect_outliers_iqr(df_clean[col], threshold)
            elif method == 'zscore':
                outliers = self._detect_outliers_zscore(df_clean[col], threshold)
            else:
                continue

            if outliers.sum() > 0:
                # Cap outliers to upper/lower bounds
                if method == 'iqr':
                    Q1 = df_clean[col].quantile(0.25)
                    Q3 = df_clean[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                else:  # zscore
                    mean_val = df_clean[col].mean()
                    std_val = df_clean[col].std()
                    lower_bound = mean_val - threshold * std_val
                    upper_bound = mean_val + threshold * std_val

                df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
                logger.info(f"Capped {outliers.sum()} outliers in {col}")

        return df_clean

    def encode_categorical(self, df: pd.DataFrame,
                          method: str = 'label',
                          columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Encode categorical variables.

        Args:
            df: Input dataframe
            method: Encoding method ('label', 'onehot', 'ordinal')
            columns: Specific columns to encode (None for object columns)

        Returns:
            pandas.DataFrame: DataFrame with encoded categorical variables
        """
        df_encoded = df.copy()
        target_cols = columns or df_encoded.select_dtypes(include=['object', 'category']).columns

        logger.info(f"Encoding categorical variables using {method} method")

        for col in target_cols:
            if method == 'label':
                encoder = LabelEncoder()
                df_encoded[col] = encoder.fit_transform(df_encoded[col].astype(str))
                self.encoders[col] = encoder
            elif method == 'onehot':
                dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
                df_encoded = pd.concat([df_encoded.drop(col, axis=1), dummies], axis=1)
            elif method == 'ordinal':
                # For ordinal encoding, assume order based on sorted unique values
                unique_vals = sorted(df_encoded[col].unique())
                mapping = {val: i for i, val in enumerate(unique_vals)}
                df_encoded[col] = df_encoded[col].map(mapping)

            logger.info(f"Encoded {col} using {method} encoding")

        return df_encoded

    def scale_features(self, df: pd.DataFrame,
                      method: str = 'standard',
                      columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Scale numerical features.

        Args:
            df: Input dataframe
            method: Scaling method ('standard', 'minmax', 'robust')
            columns: Specific columns to scale (None for numerical columns)

        Returns:
            pandas.DataFrame: DataFrame with scaled features
        """
        df_scaled = df.copy()
        target_cols = columns or df_scaled.select_dtypes(include=[np.number]).columns

        logger.info(f"Scaling features using {method} method")

        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")

        df_scaled[target_cols] = scaler.fit_transform(df_scaled[target_cols])
        self.scalers['features'] = scaler

        logger.info(f"Scaled {len(target_cols)} features")
        return df_scaled

    def clean_text_data(self, df: pd.DataFrame,
                       text_columns: List[str],
                       lowercase: bool = True,
                       remove_punct: bool = True,
                       remove_stopwords: bool = False) -> pd.DataFrame:
        """Clean text data in specified columns.

        Args:
            df: Input dataframe
            text_columns: List of text columns to clean
            lowercase: Convert to lowercase
            remove_punct: Remove punctuation
            remove_stopwords: Remove common stopwords

        Returns:
            pandas.DataFrame: DataFrame with cleaned text
        """
        df_clean = df.copy()
        import re

        logger.info("Cleaning text data")

        for col in text_columns:
            if col not in df_clean.columns:
                continue

            # Convert to string
            df_clean[col] = df_clean[col].astype(str)

            if lowercase:
                df_clean[col] = df_clean[col].str.lower()

            if remove_punct:
                df_clean[col] = df_clean[col].apply(lambda x: re.sub(r'[^\w\s]', '', x))

            if remove_stopwords:
                try:
                    from nltk.corpus import stopwords
                    from nltk.tokenize import word_tokenize
                    stop_words = set(stopwords.words('english'))

                    def remove_stopwords_func(text):
                        words = word_tokenize(text)
                        filtered_words = [word for word in words if word not in stop_words]
                        return ' '.join(filtered_words)

                    df_clean[col] = df_clean[col].apply(remove_stopwords_func)
                except ImportError:
                    logger.warning("NLTK not available for stopword removal")

        logger.info(f"Cleaned text in {len(text_columns)} columns")
        return df_clean

    def _detect_outliers_iqr(self, series: pd.Series, threshold: float = 1.5) -> pd.Series:
        """Detect outliers using IQR method."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        return (series < lower_bound) | (series > upper_bound)

    def _detect_outliers_zscore(self, series: pd.Series, threshold: float = 3.0) -> pd.Series:
        """Detect outliers using Z-score method."""
        z_scores = np.abs((series - series.mean()) / series.std())
        return z_scores > threshold

    def _is_normal_distribution(self, series: pd.Series) -> bool:
        """Check if series follows normal distribution using Shapiro-Wilk test."""
        from scipy.stats import shapiro
        try:
            stat, p_value = shapiro(series.dropna().sample(min(5000, len(series.dropna()))))
            return p_value > 0.05
        except:
            return False

    def get_cleaning_report(self, df_original: pd.DataFrame, df_cleaned: pd.DataFrame) -> Dict[str, Any]:
        """Generate a report of the cleaning operations performed.

        Args:
            df_original: Original dataframe
            df_cleaned: Cleaned dataframe

        Returns:
            dict: Cleaning report
        """
        report = {
            'original_shape': df_original.shape,
            'cleaned_shape': df_cleaned.shape,
            'rows_removed': df_original.shape[0] - df_cleaned.shape[0],
            'columns_added': df_cleaned.shape[1] - df_original.shape[1],
            'missing_values_original': df_original.isnull().sum().sum(),
            'missing_values_cleaned': df_cleaned.isnull().sum().sum(),
            'duplicates_original': df_original.duplicated().sum(),
            'duplicates_cleaned': df_cleaned.duplicated().sum(),
        }

        return report