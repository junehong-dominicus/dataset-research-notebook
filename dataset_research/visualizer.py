"""Data visualization utilities using matplotlib, seaborn, and plotly."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Union, List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class Visualizer:
    """A comprehensive visualization toolkit for data analysis."""

    def __init__(self, style: str = 'seaborn-v0_8'):
        """Initialize the Visualizer.

        Args:
            style: Matplotlib style to use
        """
        plt.style.use(style)
        sns.set_palette('husl')
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10

    def plot_distributions(self, df: pd.DataFrame,
                          columns: Optional[List[str]] = None,
                          plot_type: str = 'histogram',
                          nrows: Optional[int] = None,
                          ncols: Optional[int] = None) -> plt.Figure:
        """Plot distributions of numerical columns.

        Args:
            df: Input dataframe
            columns: Specific columns to plot (None for all numerical)
            plot_type: Type of plot ('histogram', 'boxplot', 'violin')
            nrows, ncols: Subplot grid dimensions

        Returns:
            matplotlib.figure.Figure: The figure object
        """
        target_cols = columns or df.select_dtypes(include=[np.number]).columns

        if len(target_cols) == 0:
            logger.warning("No numerical columns found for distribution plotting")
            return plt.figure()

        if nrows is None or ncols is None:
            n_plots = len(target_cols)
            ncols = min(3, n_plots)
            nrows = (n_plots + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*5, nrows*4))
        if nrows == 1 and ncols == 1:
            axes = [axes]
        elif nrows == 1 or ncols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()

        for i, col in enumerate(target_cols):
            if i >= len(axes):
                break

            ax = axes[i]
            data = df[col].dropna()

            if plot_type == 'histogram':
                ax.hist(data, bins=30, alpha=0.7, edgecolor='black')
                ax.set_title(f'Distribution of {col}')
                ax.set_xlabel(col)
                ax.set_ylabel('Frequency')
            elif plot_type == 'boxplot':
                ax.boxplot(data)
                ax.set_title(f'Box Plot of {col}')
                ax.set_ylabel(col)
            elif plot_type == 'violin':
                ax.violinplot(data, showmeans=True)
                ax.set_title(f'Violin Plot of {col}')
                ax.set_ylabel(col)

        plt.tight_layout()
        logger.info(f"Created {plot_type} plots for {len(target_cols)} columns")
        return fig

    def plot_correlation_matrix(self, df: pd.DataFrame,
                               method: str = 'pearson',
                               figsize: tuple = (10, 8)) -> plt.Figure:
        """Plot correlation matrix heatmap.

        Args:
            df: Input dataframe
            method: Correlation method ('pearson', 'spearman', 'kendall')
            figsize: Figure size

        Returns:
            matplotlib.figure.Figure: The figure object
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) < 2:
            logger.warning("Need at least 2 numerical columns for correlation matrix")
            return plt.figure()

        corr_matrix = df[numeric_cols].corr(method=method)

        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, ax=ax, fmt='.2f')
        ax.set_title(f'{method.title()} Correlation Matrix')
        plt.tight_layout()

        logger.info(f"Created correlation matrix for {len(numeric_cols)} variables")
        return fig

    def plot_scatter_matrix(self, df: pd.DataFrame,
                           columns: Optional[List[str]] = None,
                           hue: Optional[str] = None) -> plt.Figure:
        """Plot scatter plot matrix.

        Args:
            df: Input dataframe
            columns: Specific columns to plot
            hue: Column for color coding

        Returns:
            matplotlib.figure.Figure: The figure object
        """
        target_cols = columns or df.select_dtypes(include=[np.number]).columns[:5]  # Limit to 5

        if len(target_cols) < 2:
            logger.warning("Need at least 2 columns for scatter matrix")
            return plt.figure()

        fig = sns.pairplot(df[target_cols + ([hue] if hue else [])],
                          hue=hue, diag_kind='kde', height=2.5)
        fig.fig.suptitle('Scatter Plot Matrix', y=1.02)

        logger.info(f"Created scatter matrix for {len(target_cols)} variables")
        return fig.fig

    def plot_categorical_analysis(self, df: pd.DataFrame,
                                 categorical_col: str,
                                 numerical_col: Optional[str] = None,
                                 plot_type: str = 'count') -> plt.Figure:
        """Plot analysis for categorical variables.

        Args:
            df: Input dataframe
            categorical_col: Categorical column to analyze
            numerical_col: Numerical column for comparison (optional)
            plot_type: Type of plot ('count', 'bar', 'box', 'violin')

        Returns:
            matplotlib.figure.Figure: The figure object
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        if plot_type == 'count':
            sns.countplot(data=df, x=categorical_col, ax=ax)
            ax.set_title(f'Count of {categorical_col}')
            ax.tick_params(axis='x', rotation=45)

        elif plot_type == 'bar' and numerical_col:
            means = df.groupby(categorical_col)[numerical_col].mean()
            means.plot(kind='bar', ax=ax)
            ax.set_title(f'Mean {numerical_col} by {categorical_col}')
            ax.tick_params(axis='x', rotation=45)

        elif plot_type == 'box' and numerical_col:
            sns.boxplot(data=df, x=categorical_col, y=numerical_col, ax=ax)
            ax.set_title(f'{numerical_col} Distribution by {categorical_col}')
            ax.tick_params(axis='x', rotation=45)

        elif plot_type == 'violin' and numerical_col:
            sns.violinplot(data=df, x=categorical_col, y=numerical_col, ax=ax)
            ax.set_title(f'{numerical_col} Distribution by {categorical_col}')
            ax.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        logger.info(f"Created {plot_type} plot for {categorical_col}")
        return fig

    def create_interactive_correlation_plotly(self, df: pd.DataFrame,
                                             method: str = 'pearson') -> go.Figure:
        """Create interactive correlation heatmap with Plotly.

        Args:
            df: Input dataframe
            method: Correlation method

        Returns:
            plotly.graph_objects.Figure: Interactive figure
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) < 2:
            logger.warning("Need at least 2 numerical columns")
            return go.Figure()

        corr_matrix = df[numeric_cols].corr(method=method)

        fig = px.imshow(corr_matrix,
                       text_auto=True,
                       aspect="auto",
                       color_continuous_scale='RdBu_r',
                       title=f"Interactive {method.title()} Correlation Matrix")

        logger.info("Created interactive correlation heatmap")
        return fig

    def create_3d_scatter_plotly(self, df: pd.DataFrame,
                                x: str, y: str, z: str,
                                color: Optional[str] = None) -> go.Figure:
        """Create 3D scatter plot with Plotly.

        Args:
            df: Input dataframe
            x, y, z: Column names for axes
            color: Column for color coding

        Returns:
            plotly.graph_objects.Figure: Interactive 3D figure
        """
        fig = px.scatter_3d(df, x=x, y=y, z=z, color=color,
                           title=f"3D Scatter Plot: {x} vs {y} vs {z}")

        logger.info("Created 3D scatter plot")
        return fig

    def create_dashboard_plotly(self, df: pd.DataFrame,
                               analysis_results: Optional[Dict[str, Any]] = None) -> go.Figure:
        """Create a comprehensive dashboard with multiple plots.

        Args:
            df: Input dataframe
            analysis_results: Optional analysis results to include

        Returns:
            plotly.graph_objects.Figure: Dashboard figure
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Distribution Overview', 'Correlation Heatmap',
                          'Categorical Analysis', 'Analysis Summary'),
            specs=[[{'type': 'histogram'}, {'type': 'heatmap'}],
                   [{'type': 'bar'}, {'type': 'table'}]]
        )

        # Distribution histogram
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            fig.add_trace(
                go.Histogram(x=df[numeric_cols[0]], name=numeric_cols[0]),
                row=1, col=1
            )

        # Correlation heatmap
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols[:5]].corr()  # Limit to 5 columns
            fig.add_trace(
                go.Heatmap(z=corr_matrix.values,
                          x=corr_matrix.columns,
                          y=corr_matrix.columns,
                          colorscale='RdBu_r'),
                row=1, col=2
            )

        # Categorical bar chart
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        if len(cat_cols) > 0:
            value_counts = df[cat_cols[0]].value_counts()
            fig.add_trace(
                go.Bar(x=value_counts.index, y=value_counts.values, name=cat_cols[0]),
                row=2, col=1
            )

        # Summary table
        summary_data = [
            ['Total Rows', len(df)],
            ['Total Columns', len(df.columns)],
            ['Numerical Columns', len(numeric_cols)],
            ['Categorical Columns', len(cat_cols)],
            ['Missing Values', df.isnull().sum().sum()]
        ]

        if analysis_results:
            if 'test_accuracy' in analysis_results:
                summary_data.append(['Model Accuracy', f"{analysis_results['test_accuracy']:.4f}"])
            elif 'test_r2' in analysis_results:
                summary_data.append(['Model R²', f"{analysis_results['test_r2']:.4f}"])

        fig.add_trace(
            go.Table(
                header=dict(values=['Metric', 'Value']),
                cells=dict(values=[list(row) for row in zip(*summary_data)])
            ),
            row=2, col=2
        )

        fig.update_layout(height=800, title_text="Data Analysis Dashboard")
        logger.info("Created comprehensive dashboard")
        return fig

    def plot_time_series(self, df: pd.DataFrame,
                        time_col: str,
                        value_cols: List[str],
                        plot_type: str = 'line') -> plt.Figure:
        """Plot time series data.

        Args:
            df: Input dataframe
            time_col: Time column
            value_cols: Value columns to plot
            plot_type: Type of plot ('line', 'area')

        Returns:
            matplotlib.figure.Figure: The figure object
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        df_sorted = df.sort_values(time_col)

        for col in value_cols:
            if plot_type == 'line':
                ax.plot(df_sorted[time_col], df_sorted[col], label=col, marker='o')
            elif plot_type == 'area':
                ax.fill_between(df_sorted[time_col], df_sorted[col], alpha=0.3, label=col)

        ax.set_title('Time Series Analysis')
        ax.set_xlabel(time_col)
        ax.set_ylabel('Values')
        ax.legend()
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()

        logger.info(f"Created time series plot for {len(value_cols)} variables")
        return fig

    def plot_feature_importance(self, importance_dict: Dict[str, float],
                               top_n: int = 20) -> plt.Figure:
        """Plot feature importance.

        Args:
            importance_dict: Dictionary of feature importance scores
            top_n: Number of top features to show

        Returns:
            matplotlib.figure.Figure: The figure object
        """
        # Sort and get top features
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]

        features, scores = zip(*top_features)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(len(features)), scores)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features)
        ax.set_xlabel('Importance Score')
        ax.set_title(f'Top {len(features)} Feature Importance')
        ax.invert_yaxis()  # Highest at top

        plt.tight_layout()
        logger.info(f"Created feature importance plot for top {len(features)} features")
        return fig

    def save_plot(self, fig: Union[plt.Figure, go.Figure],
                 filename: str,
                 format: str = 'png',
                 dpi: int = 300) -> None:
        """Save plot to file.

        Args:
            fig: Figure object (matplotlib or plotly)
            filename: Output filename
            format: File format ('png', 'pdf', 'svg', 'html' for plotly)
            dpi: Resolution for raster formats
        """
        if isinstance(fig, go.Figure):
            # Plotly figure
            if format == 'html':
                fig.write_html(filename)
            else:
                fig.write_image(filename, format=format)
        else:
            # Matplotlib figure
            fig.savefig(filename, format=format, dpi=dpi, bbox_inches='tight')

        logger.info(f"Saved plot to {filename}")

    def show_plot(self, fig: Union[plt.Figure, go.Figure]) -> None:
        """Display the plot.

        Args:
            fig: Figure object to display
        """
        if isinstance(fig, go.Figure):
            fig.show()
        else:
            plt.show()