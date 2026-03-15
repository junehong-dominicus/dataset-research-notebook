"""Dataset Research Lab - A comprehensive toolkit for dataset analysis and research.

This package provides utilities for:
- Loading datasets from various sources
- Data cleaning and preprocessing
- Exploratory data analysis
- Statistical analysis and visualization
- Machine learning model development
"""

__version__ = "0.1.0"
__author__ = "Dataset Research Lab"
__email__ = "research@example.com"

from .data_loader import DataLoader
from .data_cleaner import DataCleaner
from .analyzer import Analyzer
from .visualizer import Visualizer

__all__ = [
    "DataLoader",
    "DataCleaner",
    "Analyzer",
    "Visualizer",
]