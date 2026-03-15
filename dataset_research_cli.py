#!/usr/bin/env python3
"""Command-line interface for the Dataset Research Lab."""

import argparse
import sys
from pathlib import Path

# Add the package to path
sys.path.insert(0, str(Path(__file__).parent))

from dataset_research import DataLoader, DataCleaner, Analyzer, Visualizer


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description="Dataset Research Lab CLI")
    parser.add_argument('command', choices=['load', 'clean', 'analyze', 'visualize'],
                       help='Command to execute')
    parser.add_argument('--file', '-f', help='Input file path')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--config', '-c', help='Configuration file')

    args = parser.parse_args()

    if args.command == 'load':
        if not args.file:
            print("Error: --file required for load command")
            sys.exit(1)

        loader = DataLoader()
        df = loader.load_csv(args.file)
        print(f"Loaded dataset with shape: {df.shape}")

        if args.output:
            df.to_csv(args.output, index=False)
            print(f"Saved to {args.output}")

    elif args.command == 'clean':
        if not args.file:
            print("Error: --file required for clean command")
            sys.exit(1)

        loader = DataLoader()
        cleaner = DataCleaner()

        df = loader.load_csv(args.file)
        df_cleaned = cleaner.handle_missing_values(df)
        df_cleaned = cleaner.remove_duplicates(df_cleaned)

        print(f"Cleaned dataset shape: {df_cleaned.shape}")

        if args.output:
            df_cleaned.to_csv(args.output, index=False)
            print(f"Saved cleaned data to {args.output}")

    elif args.command == 'analyze':
        if not args.file:
            print("Error: --file required for analyze command")
            sys.exit(1)

        loader = DataLoader()
        analyzer = Analyzer()

        df = loader.load_csv(args.file)

        # Basic analysis
        desc_stats = analyzer.descriptive_statistics(df)
        print("Descriptive Statistics:")
        print(desc_stats)

        # Correlation if applicable
        numeric_cols = df.select_dtypes(include=[float, int]).columns
        if len(numeric_cols) > 1:
            corr = analyzer.correlation_analysis(df)
            print("\nTop Correlations:")
            print(corr.unstack().sort_values(ascending=False).head(10))

    elif args.command == 'visualize':
        if not args.file:
            print("Error: --file required for visualize command")
            sys.exit(1)

        loader = DataLoader()
        visualizer = Visualizer()

        df = loader.load_csv(args.file)

        # Create distribution plots
        fig = visualizer.plot_distributions(df)
        if args.output:
            visualizer.save_plot(fig, args.output)
            print(f"Saved visualization to {args.output}")
        else:
            visualizer.show_plot(fig)


if __name__ == '__main__':
    main()