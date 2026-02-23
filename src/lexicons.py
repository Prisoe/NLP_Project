from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

_ANALYZER = SentimentIntensityAnalyzer()

def vader_score(text: str) -> float:
    return _ANALYZER.polarity_scores(text)["compound"]

def vader_label(compound: float) -> str:
    # standard VADER thresholds
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"

def textblob_score(text: str) -> float:
    return float(TextBlob(text).sentiment.polarity)

def textblob_label(polarity: float) -> str:
    if polarity >= 0.05:
        return "positive"
    if polarity <= -0.05:
        return "negative"
    return "neutral"
