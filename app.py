"""Web app. Start it with: python -m uvicorn app:app"""

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from news.model import NewsModel

app = FastAPI(title="Turkish News Classification")
model = NewsModel.load()


Text = Annotated[str, Field(min_length=1, max_length=20_000)]


class Articles(BaseModel):
    """Up to 50 articles in one request. FastAPI answers with an error if a text is empty or too long."""

    texts: list[Text] = Field(min_length=1, max_length=50)


@app.post("/api/classify")
def classify(articles: Articles) -> list[dict]:
    """Category, probabilities and the effect of each word for every article."""
    answers = []
    for text in articles.texts:
        result = model.classify(text)
        if result is None:
            answers.append({"category": None, "sure": False, "probabilities": {}, "words": []})
            continue
        answers.append({
            "category": result.category, "sure": result.sure,
            "probabilities": {name: round(value, 4) for name, value in result.probabilities.items()},
            "words": [{"start": start, "end": end, "effect": round(effect, 4)} for start, end, effect in result.words],
        })
    return answers


# The web page. This line must stay last, because it answers every other address.
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent / "web", html=True))
