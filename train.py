"""Clean the data, compare the models, save the results and the model of the app."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from news.data import download, load_ttc3600, load_ttc4900, remove_shared
from news.model import NewsModel
from news.text import WORD, lower, stems

MODELS = Path(__file__).resolve().parent / "models"
SEED = 42
FOLDS = StratifiedKFold(5, shuffle=True, random_state=SEED)


def whole_words(text: str) -> list[str]:
    return WORD.findall(lower(text))


def tfidf(analyzer=stems) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer=analyzer, sublinear_tf=True, min_df=2)


def logistic() -> LogisticRegression:
    return LogisticRegression(C=20, max_iter=3000)


def main() -> None:
    download()
    everything = load_ttc3600(copies=True)
    articles = load_ttc3600()
    train, test = train_test_split(articles, test_size=0.2, random_state=SEED, stratify=articles["category"])
    other = remove_shared(load_ttc4900(), articles)
    print(f"TTC-3600: {len(everything)} articles, {len(articles)} without copies and empty texts")
    print(f"{len(train)} for training, {len(test)} for the test, {len(other)} from TTC-4900")

    rows = []
    for name, vectorizer, classifier in (
        ("Logistic Regression", tfidf(), logistic()),
        ("Linear SVM", tfidf(), LinearSVC(C=0.5)),
        ("Logistic Regression, whole words", tfidf(whole_words), logistic()),
        ("Naive Bayes", tfidf(), MultinomialNB(alpha=0.1)),
        ("Random Forest", tfidf(), RandomForestClassifier(300, random_state=SEED, n_jobs=-1)),
    ):
        pipeline = make_pipeline(vectorizer, classifier)
        cv = cross_val_score(pipeline, train["text"], train["category"], cv=FOLDS).mean()
        pipeline.fit(train["text"], train["category"])
        rows.append({
            "model": name, "features": len(vectorizer.vocabulary_), "cv_accuracy": cv,
            "accuracy": pipeline.score(test["text"], test["category"]),
            "other_source_accuracy": pipeline.score(other["text"], other["category"]),
        })
    results = pd.DataFrame(rows)
    print(results.round(4).to_string(index=False))

    vectorizer, classifier = tfidf(), logistic()
    classifier.fit(vectorizer.fit_transform(train["text"]), train["category"])
    model = NewsModel.from_training(vectorizer, classifier)
    model.save()

    # How sure must the model be? This is decided with cross-validation and not with the test articles.
    cv = cross_val_predict(make_pipeline(tfidf(), logistic()), train["text"], train["category"], cv=FOLDS, method="predict_proba")
    sources = {"Cross-validation": (train, cv)}
    for name, table in (("TTC-3600 test", test), ("TTC-4900", other)):
        sources[name] = table, classifier.predict_proba(vectorizer.transform(table["text"]))
    rows = []
    for name, (table, probabilities) in sources.items():
        right, highest = classifier.classes_[probabilities.argmax(axis=1)] == table["category"], probabilities.max(axis=1)
        for limit in (0.0, 0.5, 0.6, 0.7, 0.8):
            rows.append({"source": name, "limit": limit, "share": np.mean(highest >= limit), "accuracy": right[highest >= limit].mean()})
    limits = pd.DataFrame(rows)
    print(limits.round(3).to_string(index=False))

    matrices = []
    for name in ("TTC-3600 test", "TTC-4900"):
        table, probabilities = sources[name]
        matrix = confusion_matrix(table["category"], classifier.classes_[probabilities.argmax(axis=1)])
        matrices.append(pd.DataFrame(matrix, columns=classifier.classes_).assign(source=name, category=classifier.classes_))
        print(pd.DataFrame(matrix, classifier.classes_, classifier.classes_).to_string())

    curve = []
    for size in (50, 100, 250, 500, 1000, 2000):
        scores = []
        for seed in range(5):
            part, _ = train_test_split(train, train_size=size, random_state=seed, stratify=train["category"])
            scores.append(make_pipeline(tfidf(), logistic()).fit(part["text"], part["category"]).score(test["text"], test["category"]))
        curve.append({"articles": size, "accuracy": np.mean(scores)})
    curve.append({"articles": len(train), "accuracy": results["accuracy"][0]})
    print(pd.DataFrame(curve).round(4).to_string(index=False))

    for name, table in (("results", results), ("limits", limits), ("learning_curve", pd.DataFrame(curve)), ("confusion", pd.concat(matrices))):
        table.to_csv(MODELS / f"{name}.csv", index=False, float_format="%.4f")
    saved = np.array([NewsModel.load().classify(text).category for text in test["text"]])
    print(f"Accuracy of the saved model: {accuracy_score(test['category'], saved):.4f}")


if __name__ == "__main__":
    main()
