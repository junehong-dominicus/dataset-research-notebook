"""Data loading utilities for various sources and formats."""

import pandas as pd
import numpy as np
import requests
from io import StringIO
from pathlib import Path
from typing import Union, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """A comprehensive data loader for various sources and formats."""

    def __init__(self, data_dir: Optional[str] = None):
        """Initialize the DataLoader.

        Args:
            data_dir: Default directory for data files
        """
        self.data_dir = Path(data_dir) if data_dir else Path("data")
        self.data_dir.mkdir(exist_ok=True)

    def load_csv(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load data from a CSV file.

        Args:
            file_path: Path to the CSV file
            **kwargs: Additional arguments for pd.read_csv

        Returns:
            pandas.DataFrame: Loaded data
        """
        path = self._resolve_path(file_path)
        logger.info(f"Loading CSV from {path}")

        try:
            df = pd.read_csv(path, **kwargs)
            logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
            return df
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise

    def load_excel(self, file_path: Union[str, Path], sheet_name: Union[str, int] = 0, **kwargs) -> pd.DataFrame:
        """Load data from an Excel file.

        Args:
            file_path: Path to the Excel file
            sheet_name: Name or index of the sheet to load
            **kwargs: Additional arguments for pd.read_excel

        Returns:
            pandas.DataFrame: Loaded data
        """
        path = self._resolve_path(file_path)
        logger.info(f"Loading Excel from {path}, sheet: {sheet_name}")

        try:
            df = pd.read_excel(path, sheet_name=sheet_name, **kwargs)
            logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
            return df
        except Exception as e:
            logger.error(f"Error loading Excel: {e}")
            raise

    def load_json(self, file_path: Union[str, Path], **kwargs) -> Union[pd.DataFrame, Dict]:
        """Load data from a JSON file.

        Args:
            file_path: Path to the JSON file
            **kwargs: Additional arguments for pd.read_json

        Returns:
            pandas.DataFrame or dict: Loaded data
        """
        path = self._resolve_path(file_path)
        logger.info(f"Loading JSON from {path}")

        try:
            df = pd.read_json(path, **kwargs)
            logger.info(f"Loaded JSON data")
            return df
        except Exception as e:
            logger.error(f"Error loading JSON: {e}")
            raise

    def load_from_url(self, url: str, format_type: str = 'csv', **kwargs) -> pd.DataFrame:
        """Load data from a URL.

        Args:
            url: URL to load data from
            format_type: Format of the data ('csv', 'json', 'excel')
            **kwargs: Additional arguments for the respective read function

        Returns:
            pandas.DataFrame: Loaded data
        """
        logger.info(f"Loading data from URL: {url}")

        try:
            response = requests.get(url)
            response.raise_for_status()

            if format_type == 'csv':
                df = pd.read_csv(StringIO(response.text), **kwargs)
            elif format_type == 'json':
                df = pd.read_json(StringIO(response.text), **kwargs)
            elif format_type == 'excel':
                # For Excel, we need to save temporarily
                import tempfile
                import openpyxl
                with tempfile.NamedTemporaryFile(suffix='.xlsx', delete=False) as tmp:
                    tmp.write(response.content)
                    tmp.flush()
                    df = pd.read_excel(tmp.name, **kwargs)
                Path(tmp.name).unlink()  # Clean up
            else:
                raise ValueError(f"Unsupported format: {format_type}")

            logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns from URL")
            return df

        except Exception as e:
            logger.error(f"Error loading from URL: {e}")
            raise

    def load_sample_dataset(self, name: str) -> pd.DataFrame:
        """Load a sample dataset from sklearn.

        Args:
            name: Name of the dataset ('iris', 'boston', 'wine', 'digits', 'breast_cancer')

        Returns:
            pandas.DataFrame: Sample dataset
        """
        logger.info(f"Loading sample dataset: {name}")

        try:
            if name == 'iris':
                from sklearn.datasets import load_iris
                data = load_iris()
                df = pd.DataFrame(data.data, columns=data.feature_names)
                df['target'] = data.target
            elif name == 'boston':
                from sklearn.datasets import load_boston
                data = load_boston()
                df = pd.DataFrame(data.data, columns=data.feature_names)
                df['target'] = data.target
            elif name == 'wine':
                from sklearn.datasets import load_wine
                data = load_wine()
                df = pd.DataFrame(data.data, columns=data.feature_names)
                df['target'] = data.target
            elif name == 'digits':
                from sklearn.datasets import load_digits
                data = load_digits()
                df = pd.DataFrame(data.data, columns=[f'pixel_{i}' for i in range(data.data.shape[1])])
                df['target'] = data.target
            elif name == 'breast_cancer':
                from sklearn.datasets import load_breast_cancer
                data = load_breast_cancer()
                df = pd.DataFrame(data.data, columns=data.feature_names)
                df['target'] = data.target
            else:
                raise ValueError(f"Unknown dataset: {name}")

            logger.info(f"Loaded sample dataset {name}: {df.shape}")
            return df

        except Exception as e:
            logger.error(f"Error loading sample dataset {name}: {e}")
            raise

    def _resolve_path(self, file_path: Union[str, Path]) -> Path:
        """Resolve the file path relative to data_dir if not absolute."""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.data_dir / path
        return path

    def list_available_datasets(self) -> list:
        """List available datasets in the data directory."""
        datasets = []
        for file_path in self.data_dir.glob("*"):
            if file_path.is_file() and file_path.suffix in ['.csv', '.xlsx', '.xls', '.json']:
                datasets.append(file_path.name)
        return datasets

    def get_dataset_info(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Get basic information about a dataset without loading it fully."""
        path = self._resolve_path(file_path)

        if path.suffix == '.csv':
            # Read just the header and first few rows
            df_sample = pd.read_csv(path, nrows=5)
            return {
                'file_path': str(path),
                'format': 'csv',
                'columns': list(df_sample.columns),
                'sample_rows': len(df_sample),
                'estimated_rows': self._estimate_csv_rows(path)
            }
        elif path.suffix in ['.xlsx', '.xls']:
            df_sample = pd.read_excel(path, nrows=5)
            return {
                'file_path': str(path),
                'format': 'excel',
                'columns': list(df_sample.columns),
                'sample_rows': len(df_sample)
            }
        else:
            return {
                'file_path': str(path),
                'format': 'unknown'
            }

    def _estimate_csv_rows(self, file_path: Path) -> int:
        """Estimate the number of rows in a CSV file."""
        try:
            with open(file_path, 'r') as f:
                # Count lines (rough estimate)
                lines = sum(1 for _ in f)
            return lines - 1  # Subtract header
        except:
            return 0