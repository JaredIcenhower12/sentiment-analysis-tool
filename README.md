# Sentiment Analysis Tool

A Python-based sentiment analysis tool that analyzes customer reviews and social media posts to determine sentiment (positive, negative, neutral) with confidence scores.

## Features

- **Single Text Analysis**: Analyze individual texts from the command line
- **Batch Processing**: Process multiple reviews from CSV files
- **Confidence Scoring**: Get confidence scores for each sentiment prediction
- **Visualization**: Automatic generation of sentiment distribution charts
- **Export Results**: Save analysis results to CSV format
- **Summary Statistics**: View detailed breakdown of sentiment distribution

## Installation

### Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

### Setup Instructions

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\Activate.ps1
   ```

2. **Install required dependencies**:
   ```bash
   pip install transformers pandas torch matplotlib
   ```

   Note: The first time you run the tool, it will download the pre-trained model (~250MB).

## Usage

### Analyze a Single Text

```bash
python sentiment_analyzer.py --text "I love this product! It's amazing."
```

**Output:**
```
Text: I love this product! It's amazing.
Sentiment: POSITIVE
Confidence Score: 0.9998
```

### Analyze a CSV File

```bash
python sentiment_analyzer.py --file data/reviews.csv --text_column review_text
```

This will:
- Analyze all reviews in the CSV file
- Display summary statistics
- Save detailed results to `sentiment_results.csv`
- Generate a visualization chart `sentiment_distribution.png`

### Custom Output File

```bash
python sentiment_analyzer.py --file reviews.csv --output my_results.csv
```

### Skip Visualization

```bash
python sentiment_analyzer.py --file reviews.csv --no-viz
```

## CSV File Format

Your CSV file should have at least one column containing the text to analyze. Example:

```csv
id,review_text
1,"This is a fantastic product!"
2,"I'm very disappointed with the quality."
3,"It's okay, not great but not terrible."
```

If your text column has a different name, specify it with `--text_column`:

```bash
python sentiment_analyzer.py --file data.csv --text_column comment
```

## Output Format

The tool generates a CSV file with the following columns:

| Column | Description |
|--------|-------------|
| Original columns | All columns from the input CSV |
| sentiment | The predicted sentiment (POSITIVE/NEGATIVE) |
| sentiment_score | Confidence score (0-1) |
| timestamp | When the analysis was performed |

## Understanding the Results

### Sentiment Labels

- **POSITIVE**: The text expresses positive sentiment
- **NEGATIVE**: The text expresses negative sentiment

### Confidence Scores

- Ranges from 0 to 1
- Higher scores indicate greater confidence in the prediction
- Scores above 0.9 are typically very reliable

## Example Output

```
==================================================
SENTIMENT ANALYSIS SUMMARY
==================================================
Total entries analyzed: 10

Sentiment Breakdown:
  POSITIVE: 6 (60.0%)
  NEGATIVE: 4 (40.0%)

Average Confidence Scores:
  POSITIVE: 0.9987
  NEGATIVE: 0.9991
==================================================
```

## Advanced Usage

### Using Different Models

The tool uses `distilbert-base-uncased-finetuned-sst-2-english` by default. To use a different model, modify the `sentiment_pipeline` initialization in the script:

```python
sentiment_pipeline = pipeline("sentiment-analysis", model="your-model-name")
```

### Processing Large Files

For very large CSV files (10,000+ rows), consider processing in batches to manage memory usage.

## Troubleshooting

### Model Download Issues

If the model fails to download, ensure you have a stable internet connection and sufficient disk space (~250MB).

### Memory Errors

If you encounter memory errors with large files, try:
- Processing smaller batches
- Using a machine with more RAM
- Reducing the text length in the `analyze_sentiment` function

### Column Not Found Error

Ensure your CSV file has the correct column name. Use `--text_column` to specify the correct column name.

## Technical Details

- **Model**: DistilBERT fine-tuned on SST-2 (Stanford Sentiment Treebank)
- **Framework**: Hugging Face Transformers
- **Maximum Text Length**: 512 characters (automatically truncated)

## License

This tool is provided as-is for educational and commercial use.

## Support

For issues or questions, please refer to the step-by-step guide included in this project.