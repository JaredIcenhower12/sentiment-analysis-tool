#!/usr/bin/env python3
"""
Sentiment Analysis Tool
Analyzes customer reviews and social media posts for sentiment (positive/negative/neutral)
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline
from datetime import datetime
import sys

# Load the sentiment analysis pipeline
print("Loading sentiment analysis model...")
sentiment_pipeline = pipeline("sentiment-analysis")
print("Model loaded successfully!\n")

def analyze_sentiment(text):
    """
    Analyzes the sentiment of a given text.
    
    Args:
        text (str): The text to analyze
        
    Returns:
        dict: Dictionary containing sentiment label and score
    """
    if not text or not isinstance(text, str):
        return {'label': 'UNKNOWN', 'score': 0.0}
    
    try:
        result = sentiment_pipeline(text[:512])  # Limit to 512 characters for model
        return result[0]
    except Exception as e:
        print(f"Error analyzing text: {e}")
        return {'label': 'ERROR', 'score': 0.0}

def batch_analyze_sentiment(filepath, text_column):
    """
    Analyzes sentiment for each text entry in a CSV file.
    
    Args:
        filepath (str): Path to the CSV file
        text_column (str): Name of the column containing text
        
    Returns:
        pd.DataFrame: DataFrame with sentiment analysis results
    """
    try:
        df = pd.read_csv(filepath)
        
        if text_column not in df.columns:
            print(f"Error: Column '{text_column}' not found in CSV file.")
            print(f"Available columns: {', '.join(df.columns)}")
            sys.exit(1)
        
        print(f"Analyzing {len(df)} entries...")
        
        # Apply sentiment analysis
        sentiments = df[text_column].apply(analyze_sentiment)
        df['sentiment'] = sentiments.apply(lambda x: x['label'])
        df['sentiment_score'] = sentiments.apply(lambda x: x['score'])
        df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        return df
    
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error processing file: {e}")
        sys.exit(1)

def plot_sentiment_distribution(df, output_file='sentiment_distribution.png'):
    """
    Plots the distribution of sentiments.
    
    Args:
        df (pd.DataFrame): DataFrame containing sentiment results
        output_file (str): Path to save the chart
    """
    sentiment_counts = df['sentiment'].value_counts()
    
    plt.figure(figsize=(10, 6))
    sentiment_counts.plot(kind='bar', color=['green', 'red', 'gray'])
    plt.title('Sentiment Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Sentiment', fontsize=12)
    plt.ylabel('Number of Reviews', fontsize=12)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    print(f"\nSentiment distribution chart saved to {output_file}")

def print_summary_statistics(df):
    """
    Prints summary statistics of the sentiment analysis.
    
    Args:
        df (pd.DataFrame): DataFrame containing sentiment results
    """
    total = len(df)
    sentiment_counts = df['sentiment'].value_counts()
    
    print("\n" + "="*50)
    print("SENTIMENT ANALYSIS SUMMARY")
    print("="*50)
    print(f"Total entries analyzed: {total}")
    print("\nSentiment Breakdown:")
    
    for sentiment, count in sentiment_counts.items():
        percentage = (count / total) * 100
        print(f"  {sentiment}: {count} ({percentage:.1f}%)")
    
    print("\nAverage Confidence Scores:")
    for sentiment in sentiment_counts.index:
        avg_score = df[df['sentiment'] == sentiment]['sentiment_score'].mean()
        print(f"  {sentiment}: {avg_score:.4f}")
    print("="*50 + "\n")

def main():
    parser = argparse.ArgumentParser(
        description="Sentiment Analysis Tool - Analyze customer reviews and social media posts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a single text
  python sentiment_analyzer.py --text "I love this product!"
  
  # Analyze a CSV file
  python sentiment_analyzer.py --file reviews.csv --text_column review_text
  
  # Analyze with custom output file
  python sentiment_analyzer.py --file reviews.csv --output results.csv
        """
    )
    
    parser.add_argument("--text", type=str, help="A single text to analyze.")
    parser.add_argument("--file", type=str, help="Path to a CSV file to analyze.")
    parser.add_argument("--text_column", type=str, default="review_text", 
                       help="The name of the column containing text in the CSV file (default: review_text).")
    parser.add_argument("--output", type=str, default="sentiment_results.csv",
                       help="Output CSV file name (default: sentiment_results.csv).")
    parser.add_argument("--no-viz", action="store_true",
                       help="Skip generating visualization chart.")
    
    args = parser.parse_args()

    if args.text:
        # Single text analysis
        sentiment = analyze_sentiment(args.text)
        print(f"Text: {args.text}")
        print(f"Sentiment: {sentiment['label']}")
        print(f"Confidence Score: {sentiment['score']:.4f}")
        
    elif args.file:
        # Batch analysis from CSV
        results_df = batch_analyze_sentiment(args.file, args.text_column)
        
        # Print summary statistics
        print_summary_statistics(results_df)
        
        # Save results
        results_df.to_csv(args.output, index=False)
        print(f"Detailed results saved to {args.output}")
        
        # Generate visualization
        if not args.no_viz:
            plot_sentiment_distribution(results_df)
    else:
        parser.print_help()
        print("\nError: Please provide either --text or --file argument.")
        sys.exit(1)

if __name__ == "__main__":
    main()