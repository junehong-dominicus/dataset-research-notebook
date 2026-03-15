"""Statistical analysis and machine learning utilities."""

import pandas as pd
import numpy as np
from typing import Union, List, Optional, Dict, Any, Tuple
from scipy import stats
import statsmodels.api as sm
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                           mean_squared_error, r2_score, classification_report)
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)


class Analyzer:
    """A comprehensive analyzer for statistical and machine learning analysis."""

    def __init__(self):
        """Initialize the Analyzer."""
        self.models = {}
        self.scalers = {}

    def descriptive_statistics(self, df: pd.DataFrame,
                             include: Optional[List[str]] = None) -> pd.DataFrame:
        """Generate comprehensive descriptive statistics.

        Args:
            df: Input dataframe
            include: Types of columns to include ('all', 'number', 'object')

        Returns:
            pandas.DataFrame: Descriptive statistics
        """
        if include is None:
            include = ['number']

        desc = df.describe(include=include)

        # Add additional statistics
        if 'number' in include or include == ['all']:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                additional_stats = pd.DataFrame(index=['skewness', 'kurtosis', 'missing_pct'])
                for col in numeric_cols:
                    additional_stats[col] = [
                        stats.skew(df[col].dropna()),
                        stats.kurtosis(df[col].dropna()),
                        df[col].isnull().sum() / len(df) * 100
                    ]
                desc = pd.concat([desc, additional_stats])

        return desc.round(4)

    def correlation_analysis(self, df: pd.DataFrame,
                           method: str = 'pearson',
                           threshold: Optional[float] = None) -> pd.DataFrame:
        """Perform correlation analysis on numerical columns.

        Args:
            df: Input dataframe
            method: Correlation method ('pearson', 'spearman', 'kendall')
            threshold: Minimum correlation threshold to show

        Returns:
            pandas.DataFrame: Correlation matrix
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) < 2:
            logger.warning("Need at least 2 numerical columns for correlation analysis")
            return pd.DataFrame()

        corr_matrix = df[numeric_cols].corr(method=method)

        if threshold is not None:
            # Filter correlations above threshold
            corr_matrix = corr_matrix.where(abs(corr_matrix) >= threshold, np.nan)

        logger.info(f"Computed {method} correlation matrix for {len(numeric_cols)} variables")
        return corr_matrix.round(4)

    def hypothesis_testing(self, df: pd.DataFrame,
                          group_col: str,
                          value_col: str,
                          test_type: str = 't-test') -> Dict[str, Any]:
        """Perform hypothesis testing between groups.

        Args:
            df: Input dataframe
            group_col: Column containing group labels
            value_col: Column containing values to compare
            test_type: Type of test ('t-test', 'anova', 'mann-whitney')

        Returns:
            dict: Test results
        """
        groups = df.groupby(group_col)[value_col]

        if len(groups) < 2:
            raise ValueError("Need at least 2 groups for hypothesis testing")

        result = {
            'test_type': test_type,
            'groups': list(groups.groups.keys()),
            'group_sizes': [len(group) for name, group in groups],
            'group_means': [group.mean() for name, group in groups],
            'group_stds': [group.std() for name, group in groups]
        }

        if test_type == 't-test' and len(groups) == 2:
            group1, group2 = [group for name, group in groups]
            t_stat, p_value = stats.ttest_ind(group1, group2)
            result.update({
                't_statistic': t_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            })

        elif test_type == 'mann-whitney' and len(groups) == 2:
            group1, group2 = [group for name, group in groups]
            u_stat, p_value = stats.mannwhitneyu(group1, group2)
            result.update({
                'u_statistic': u_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            })

        elif test_type == 'anova':
            samples = [group for name, group in groups]
            f_stat, p_value = stats.f_oneway(*samples)
            result.update({
                'f_statistic': f_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            })

        logger.info(f"Performed {test_type} between {len(groups)} groups")
        return result

    def normality_tests(self, df: pd.DataFrame,
                       columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Test for normality in numerical columns.

        Args:
            df: Input dataframe
            columns: Specific columns to test (None for all numerical)

        Returns:
            pandas.DataFrame: Normality test results
        """
        target_cols = columns or df.select_dtypes(include=[np.number]).columns
        results = []

        for col in target_cols:
            data = df[col].dropna()
            if len(data) < 3:
                continue

            # Shapiro-Wilk test
            try:
                shapiro_stat, shapiro_p = stats.shapiro(data)
            except:
                shapiro_stat, shapiro_p = np.nan, np.nan

            # Kolmogorov-Smirnov test
            try:
                ks_stat, ks_p = stats.kstest(data, 'norm', args=(data.mean(), data.std()))
            except:
                ks_stat, ks_p = np.nan, np.nan

            results.append({
                'column': col,
                'shapiro_statistic': shapiro_stat,
                'shapiro_p_value': shapiro_p,
                'shapiro_normal': shapiro_p > 0.05 if not np.isnan(shapiro_p) else False,
                'ks_statistic': ks_stat,
                'ks_p_value': ks_p,
                'ks_normal': ks_p > 0.05 if not np.isnan(ks_p) else False
            })

        return pd.DataFrame(results)

    def regression_analysis(self, df: pd.DataFrame,
                           target_col: str,
                           feature_cols: List[str],
                           test_size: float = 0.2) -> Dict[str, Any]:
        """Perform linear regression analysis.

        Args:
            df: Input dataframe
            target_col: Target variable column
            feature_cols: Feature columns
            test_size: Proportion of data for testing

        Returns:
            dict: Regression analysis results
        """
        # Prepare data
        X = df[feature_cols]
        y = df[target_col]

        # Handle missing values
        X = X.fillna(X.mean())
        y = y.fillna(y.mean())

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train model
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)

        # Metrics
        results = {
            'model_type': 'Linear Regression',
            'n_features': len(feature_cols),
            'train_r2': r2_score(y_train, y_pred_train),
            'test_r2': r2_score(y_test, y_pred_test),
            'train_mse': mean_squared_error(y_train, y_pred_train),
            'test_mse': mean_squared_error(y_test, y_pred_test),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'coefficients': dict(zip(feature_cols, model.coef_)),
            'intercept': model.intercept_
        }

        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
        results['cv_r2_mean'] = cv_scores.mean()
        results['cv_r2_std'] = cv_scores.std()

        self.models['regression'] = model
        self.scalers['regression'] = scaler

        logger.info(f"Completed regression analysis with R² = {results['test_r2']:.4f}")
        return results

    def classification_analysis(self, df: pd.DataFrame,
                               target_col: str,
                               feature_cols: List[str],
                               test_size: float = 0.2) -> Dict[str, Any]:
        """Perform classification analysis.

        Args:
            df: Input dataframe
            target_col: Target variable column
            feature_cols: Feature columns
            test_size: Proportion of data for testing

        Returns:
            dict: Classification analysis results
        """
        # Prepare data
        X = df[feature_cols]
        y = df[target_col]

        # Handle missing values
        X = X.fillna(X.mean())
        y = y.fillna(y.mode()[0])

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                           random_state=42, stratify=y)

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train model
        model = RandomForestClassifier(random_state=42, n_estimators=100)
        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)

        # Metrics
        results = {
            'model_type': 'Random Forest Classifier',
            'n_features': len(feature_cols),
            'n_classes': len(np.unique(y)),
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'train_precision': precision_score(y_train, y_pred_train, average='weighted'),
            'test_precision': precision_score(y_test, y_pred_test, average='weighted'),
            'train_recall': recall_score(y_train, y_pred_train, average='weighted'),
            'test_recall': recall_score(y_test, y_pred_test, average='weighted'),
            'train_f1': f1_score(y_train, y_pred_train, average='weighted'),
            'test_f1': f1_score(y_test, y_pred_test, average='weighted'),
            'feature_importance': dict(zip(feature_cols, model.feature_importances_))
        }

        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        results['cv_accuracy_mean'] = cv_scores.mean()
        results['cv_accuracy_std'] = cv_scores.std()

        # Classification report
        results['classification_report'] = classification_report(y_test, y_pred_test, output_dict=True)

        self.models['classification'] = model
        self.scalers['classification'] = scaler

        logger.info(f"Completed classification analysis with accuracy = {results['test_accuracy']:.4f}")
        return results

    def feature_importance_analysis(self, df: pd.DataFrame,
                                   target_col: str,
                                   feature_cols: List[str],
                                   method: str = 'correlation') -> pd.DataFrame:
        """Analyze feature importance.

        Args:
            df: Input dataframe
            target_col: Target variable column
            feature_cols: Feature columns
            method: Importance method ('correlation', 'mutual_info', 'rf')

        Returns:
            pandas.DataFrame: Feature importance rankings
        """
        if method == 'correlation':
            correlations = df[feature_cols + [target_col]].corr()[target_col].abs()
            importance = correlations.drop(target_col).sort_values(ascending=False)

        elif method == 'mutual_info':
            from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
            X = df[feature_cols].fillna(df[feature_cols].mean())
            y = df[target_col].fillna(df[target_col].mean())

            if df[target_col].dtype in ['int64', 'float64']:
                scores = mutual_info_regression(X, y)
            else:
                scores = mutual_info_classif(X, y)

            importance = pd.Series(scores, index=feature_cols).sort_values(ascending=False)

        elif method == 'rf':
            # Quick random forest for importance
            from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
            X = df[feature_cols].fillna(df[feature_cols].mean())
            y = df[target_col].fillna(df[target_col].mean())

            if df[target_col].dtype in ['int64', 'float64']:
                rf = RandomForestRegressor(n_estimators=50, random_state=42)
            else:
                rf = RandomForestClassifier(n_estimators=50, random_state=42)

            rf.fit(X, y)
            importance = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

        else:
            raise ValueError(f"Unknown importance method: {method}")

        return pd.DataFrame({
            'feature': importance.index,
            'importance': importance.values,
            'rank': range(1, len(importance) + 1)
        })

    def outlier_analysis(self, df: pd.DataFrame,
                        columns: Optional[List[str]] = None,
                        method: str = 'iqr') -> pd.DataFrame:
        """Analyze outliers in numerical columns.

        Args:
            df: Input dataframe
            columns: Specific columns to analyze
            method: Outlier detection method ('iqr', 'zscore', 'isolation_forest')

        Returns:
            pandas.DataFrame: Outlier analysis results
        """
        target_cols = columns or df.select_dtypes(include=[np.number]).columns
        results = []

        for col in target_cols:
            data = df[col].dropna()

            if method == 'iqr':
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = ((data < lower_bound) | (data > upper_bound)).sum()

            elif method == 'zscore':
                z_scores = np.abs((data - data.mean()) / data.std())
                outliers = (z_scores > 3).sum()

            elif method == 'isolation_forest':
                from sklearn.ensemble import IsolationForest
                iso_forest = IsolationForest(random_state=42, contamination=0.1)
                outliers_data = data.values.reshape(-1, 1)
                outlier_labels = iso_forest.fit_predict(outliers_data)
                outliers = (outlier_labels == -1).sum()

            results.append({
                'column': col,
                'outliers_count': outliers,
                'outliers_percentage': outliers / len(data) * 100,
                'method': method
            })

        return pd.DataFrame(results)