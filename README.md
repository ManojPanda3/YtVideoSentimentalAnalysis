# YouTube Comment Sentiment Analysis

This project analyzes the sentiment of comments from a YouTube video. It fetches the top N most popular comments, calculates a sentiment score for each using NLTK's VADER sentiment analyzer, and then computes an overall weighted sentiment score for the video.

The final score is **weighted by the number of "votes" (likes)** each comment has. This gives more popular or highly-voted comments a greater impact on the video's overall sentiment score.

## Features

- Fetches the N most popular comments from any YouTube video URL.
- Analyzes sentiment for each comment, providing `positive`, `negative`, `neutral`, and `compound` scores.
- Calculates a single, overall sentiment score for the video, weighted by comment votes.
- Includes a parser to correctly handle vote counts in string formats (e.g., '1.1K', '2.5M').

## Project Structure

```
.
├── README.md
├── requirements.txt
└── src
    └── YtSentimentalAnalysis
        ├── __init__.py
        └── main.py
```

## Requirements

The project dependencies are listed in `requirements.txt`.

- `nltk`: For sentiment analysis (VADER).
- `youtube-comment-downloader`: To fetch YouTube comments.
- `pydantic`: For data validation and settings management.
- `numpy`: For numerical operations on sentiment scores.

## Installation

1. **Clone the repository** (if it's in a git repo):

    ```bash
    git clone <your-repository-url>
    cd <repository-directory>
    ```

2. **Create and activate a virtual environment:**

    ```bash
    python -m venv venv
    source venv/bin/activate
    ```

3. **Install the dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

4. **NLTK Data:** The script will automatically attempt to download the `vader_lexicon` on its first run.

## Usage

The script is designed to be run directly. It is currently hardcoded to analyze the top 20 comments from a specific YouTube video.

To run the analysis:

```bash
python src/YtSentimentalAnalysis/main.py
```

### Output

The script will print the final weighted "Overall Score" to the console.

```
Overall Score: 0.123456789
```

### Customizing the Analysis

To analyze a different video or change the number of comments, modify the `if __name__ == "__main__":` block at the bottom of `src/YtSentimentalAnalysis/main.py`:

```python
if __name__ == "__main__":
    agent = Agent()
    responses = analyze_comment(
        agent=agent,
        url="YOUR_NEW_YOUTUBE_URL_HERE",  # <-- Change this
        number_of_comment=50,                # <-- Change this
    )

    # ... rest of the calculation logic

    print("Overall Score:", overall_score)
```
