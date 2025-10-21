import nltk
from itertools import islice
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from pydantic import BaseModel
from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR
import numpy as np


class SentimentalResult(BaseModel):
    neg: int
    neu: int
    pos: int
    compound: int


class Agent:
    def __init__(self) -> None:
        nltk.download("vader_lexicon")
        self.sid = SentimentIntensityAnalyzer()

    def analyze(self, text: str) -> SentimentalResult:
        if len(text) == 0:
            return SentimentalResult(neg=0, neu=0, pos=0, compound=0)
        scores: SentimentalResult = self.sid.polarity_scores(text)
        return scores


def analyze_comment(agent: Agent, url: str, number_of_comment: int):
    ans = []
    ytd = YoutubeCommentDownloader()
    comments = ytd.get_comments_from_url(url, sort_by=SORT_BY_POPULAR)
    for comment in islice(comments, number_of_comment):
        analyzed_response = agent.analyze(comment["text"])
        ans.append(
            {
                "comment": comment["text"],
                "sentiment": analyzed_response,
                "author": comment["author"],
                "votes": comment["votes"],
                "published_at": comment["time"],
            }
        )

    return ans


def parse_votes(vote_str: str) -> int:
    """Convert vote strings like '1.1K', '2.5M' to integers"""
    if not vote_str or vote_str == "0":
        return 0

    vote_str = vote_str.strip().upper()

    if vote_str.isdigit():
        return int(vote_str)

    if vote_str.endswith("K"):
        try:
            return int(float(vote_str[:-1]) * 1000)
        except ValueError:
            return 0

    if vote_str.endswith("M"):
        try:
            return int(float(vote_str[:-1]) * 1000000)
        except ValueError:
            return 0

    if vote_str.endswith("B"):
        try:
            return int(float(vote_str[:-1]) * 1000000000)
        except ValueError:
            return 0

    try:
        return int(vote_str)
    except ValueError:
        return 0


if __name__ == "__main__":
    agent = Agent()
    responses = analyze_comment(
        agent=agent,
        url="https://youtu.be/YbJOTdZBX1g?si=mOUd8cKRvK94UNWF",
        number_of_comment=20,
    )
    total_votes = sum(
        [
            parse_votes(res.get("votes", "0"))
            for res in responses
            if res.get("sentiment").get("compound") != 0.0
        ]
    )
    responses_sentiments = np.array(
        [
            res.get("sentiment", {}).get("compound", 0.0)
            * float(parse_votes(res.get("votes", "0")))
            for res in responses
            if res.get("sentiment").get("compound") != 0.0
        ]
    )
    overall_score = sum(responses_sentiments) / total_votes if total_votes != 0 else 0.0
    print("Overall Score:", overall_score)
