"""The news model. Training uses scikit-learn, but the saved model needs only NumPy."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .text import stems, words

MODEL_FILE = Path(__file__).resolve().parents[1] / "models" / "news_model.npz"
# Below this probability a person should check the article.
SURE_LIMIT = 0.6


@dataclass
class Result:
    category: str
    probabilities: dict[str, float]  # highest first
    sure: bool
    words: list[tuple[int, int, float]]  # start, end and effect of each known word


class NewsModel:
    """TF-IDF and logistic regression: score = sum of weight x value of each word + intercept."""

    def __init__(self, categories, vocabulary, idf, weights, intercepts):
        self.categories = [str(name) for name in categories]
        self.columns = {str(name): i for i, name in enumerate(vocabulary)}
        self.idf, self.weights, self.intercepts = idf, weights, intercepts

    def values(self, text: str) -> dict[str, float]:
        """TF-IDF value of each known stem. Frequent in this article and rare in others gives a high value."""
        counts = Counter(name for name in stems(text) if name in self.columns)
        values = {name: (1 + np.log(count)) * self.idf[self.columns[name]] for name, count in counts.items()}
        length = np.sqrt(sum(value**2 for value in values.values()))
        return {name: value / length for name, value in values.items()}

    def probabilities(self, values: dict[str, float]) -> np.ndarray:
        scores = self.intercepts.astype(float)
        for name, value in values.items():
            scores = scores + self.weights[:, self.columns[name]] * value
        powers = np.exp(scores - scores.max())
        return powers / powers.sum()

    def classify(self, text: str) -> Result | None:
        """Nothing is returned if the model knows no word of the text."""
        values = self.values(text)
        if not values:
            return None
        probabilities = self.probabilities(values)
        best = int(probabilities.argmax())

        places = defaultdict(list)
        for start, end, name in words(text):
            if name in values:
                places[name].append((start, end))
        marked = []
        for name, positions in places.items():
            effect = float(self.weights[best, self.columns[name]] * values[name])
            marked += [(start, end, effect / len(positions)) for start, end in positions]
        return Result(
            category=self.categories[best],
            probabilities={self.categories[i]: float(probabilities[i]) for i in probabilities.argsort()[::-1]},
            sure=bool(probabilities[best] >= SURE_LIMIT),
            words=sorted(marked),
        )

    @classmethod
    def from_training(cls, vectorizer, classifier) -> "NewsModel":
        return cls(classifier.classes_, vectorizer.get_feature_names_out(), vectorizer.idf_.astype(np.float32),
                   classifier.coef_.astype(np.float32), classifier.intercept_)

    def save(self, path: Path = MODEL_FILE) -> None:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, categories=self.categories, vocabulary=list(self.columns), idf=self.idf,
                            weights=self.weights, intercepts=self.intercepts)

    @classmethod
    def load(cls, path: Path = MODEL_FILE) -> "NewsModel":
        with np.load(path) as data:
            return cls(**data)
