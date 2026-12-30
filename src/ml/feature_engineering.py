"""Feature engineering for the multilingual fraud classifier."""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def extract_text_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create reviewable descriptive features alongside raw text."""
    features = dataframe.copy()
    features["character_count"] = features["text"].str.len()
    features["word_count"] = features["text"].str.split().str.len()
    features["digit_count"] = features["text"].str.count(r"\d")
    features["url_indicator"] = features["text"].str.contains(
        r"https?://|bit\.ly|tinyurl",
        case=False,
        regex=True,
    ).astype(int)
    features["uppercase_ratio"] = (
        features["text"].apply(
            lambda text: sum(character.isupper() for character in text)
            / max(len(text), 1)
        )
    )
    return features


def build_tfidf_features() -> FeatureUnion:
    """Build word and character TF-IDF features.

    Word features capture phrases such as 'share OTP'. Character features help
    with spelling variations and multilingual scripts.
    """
    word_features = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=5_000,
    )
    character_features = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        sublinear_tf=True,
        max_features=5_000,
    )
    return FeatureUnion(
        [
            ("word_tfidf", word_features),
            ("character_tfidf", character_features),
        ]
    )
