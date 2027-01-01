import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from app import app, model
from news.data import clean, remove_copies, remove_shared
from news.model import NewsModel
from news.text import lower, stems, words

client = TestClient(app)
CATEGORIES = {"ekonomi", "kultursanat", "saglik", "siyaset", "spor", "teknoloji"}


def test_turkish_letters():
    assert lower("IŞIK İZMİR") == "ışık izmir"


def test_endings_get_the_same_stem():
    assert set(stems("Ekonomi ekonomide EKONOMİNİN")) == {"ekonom"}
    assert stems("2015 a 3. gün") == ["gün"]


def test_word_positions():
    text = "Maç 2-1 bitti."
    assert [(text[start:end], name) for start, end, name in words(text)] == [("Maç", "maç"), ("bitti", "bitti")]


def test_clean():
    assert clean("  A&amp;B \n\t takımı\x92nın ") == "A&B takımı’nın"


def test_copies_and_empty_articles_are_removed():
    article = "merkez bankası faiz kararını bugün öğle saatlerinde yapılan toplantının ardından açıkladı"
    other = "ev sahibi takım son dakikada gelen golle maçı kazandı ve ligde üçüncü sıraya yükseldi"
    articles = pd.DataFrame({
        "text": [article, article + " ve duyurdu", other, "DEVAMI İÇİN TIKLAYIN"],
        "category": ["ekonomi", "ekonomi", "spor", "spor"],
    })
    assert remove_copies(articles)["text"].tolist() == [article, other]
    assert remove_shared(articles[2:3], articles[:1])["text"].tolist() == [other]
    assert remove_shared(articles[:1], articles[:1]).empty


def test_articles_with_two_categories_are_removed():
    text = "aynı haber iki farklı kategoride yer alıyor ve hangisinin doğru olduğu belli değil"
    assert remove_copies(pd.DataFrame({"text": [text, text], "category": ["spor", "ekonomi"]})).empty


def test_numpy_model_equals_scikit_learn(tmp_path):
    texts = ["maç gol takım takım", "faiz dolar banka", "gol maç lig", "banka faiz borsa", "film sergi konser", "konser film"]
    vectorizer = TfidfVectorizer(analyzer=stems, sublinear_tf=True)
    classifier = LogisticRegression(C=20).fit(vectorizer.fit_transform(texts), ["spor", "ekonomi", "spor", "ekonomi", "kultursanat", "kultursanat"])
    NewsModel.from_training(vectorizer, classifier).save(tmp_path / "model.npz")
    saved = NewsModel.load(tmp_path / "model.npz")
    for text in ("takım banka gol", "dolar dolar lig"):
        expected = classifier.predict_proba(vectorizer.transform([text]))[0]
        result = saved.classify(text).probabilities
        assert [result[name] for name in classifier.classes_] == pytest.approx(expected, abs=1e-5)


def test_word_effects_add_up_to_the_score():
    text = "Takım maçı kazandı. Takım ligde üçüncü oldu."
    result = model.classify(text)
    values = model.values(text)
    weights = model.weights[model.categories.index(result.category)]
    score = sum(weights[model.columns[name]] * value for name, value in values.items())
    assert sum(effect for _, _, effect in result.words) == pytest.approx(score, abs=1e-5)


def test_examples():
    with open("web/examples.json", encoding="utf-8") as file:
        examples = json.load(file)
    answers = client.post("/api/classify", json={"texts": examples}).json()
    assert [answer["category"] for answer in answers[:6]] == ["ekonomi", "spor", "saglik", "siyaset", "teknoloji", "kultursanat"]
    assert all(answer["sure"] for answer in answers[:6])
    assert not answers[-1]["sure"]
    assert all(set(answer["probabilities"]) == CATEGORIES for answer in answers)


def test_unknown_text():
    answer = client.post("/api/classify", json={"texts": ["xqzt 123 qqqwx"]}).json()[0]
    assert answer["category"] is None
    assert not answer["sure"]


@pytest.mark.parametrize("texts", [[], [""], ["a" * 20_001], ["haber"] * 51, "haber"])
def test_wrong_requests_are_refused(texts):
    assert client.post("/api/classify", json={"texts": texts}).status_code == 422


def test_saved_results_are_complete():
    confusion = pd.read_csv("models/confusion.csv").query("source == 'TTC-3600 test'").set_index("category")[sorted(CATEGORIES)].to_numpy()
    accuracy = pd.read_csv("models/results.csv")["accuracy"][0]
    assert np.trace(confusion) / confusion.sum() == pytest.approx(accuracy, abs=1e-4)
