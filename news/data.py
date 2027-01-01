"""Download and clean the two Turkish news collections. The articles are not stored in the repository."""

import html
import re
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import lower

DATA = Path(__file__).resolve().parents[1] / "data"
TTC3600 = "https://raw.githubusercontent.com/denopas/TTC-3600/e72a02dc79403a754b2964f81ca1ab43bfbd36e6/TTC-3600_Orj.rar"
TTC4900 = "https://raw.githubusercontent.com/savasy/TurkishTextClassification/c4134d12686da86f520eed618fd012dda8e59251/7allV03.csv"
SAME_ARTICLE = 0.8  # similarity of two articles that are counted as copies
SHORTEST = 10  # shorter texts are often only "click here for the photos"


def download() -> None:
    DATA.mkdir(exist_ok=True)
    for name, url in (("ttc3600.rar", TTC3600), ("ttc4900.csv", TTC4900)):
        if not (DATA / name).exists():
            with urlopen(url, timeout=120) as response:
                (DATA / name).write_bytes(response.read())
    if not (DATA / "TTC-3600_Orj").exists():
        # The tar command of Windows can open rar files. On Linux this needs the package libarchive-tools.
        program = shutil.which("bsdtar") or "tar"
        subprocess.run([program, "-xf", "ttc3600.rar"], cwd=DATA, check=True)


def clean(text: str) -> str:
    text = html.unescape(text)
    for wrong, right in (("\x91", "‘"), ("\x92", "’"), ("\x93", "“"), ("\x94", "”")):
        text = text.replace(wrong, right)
    return re.sub(r"\s+", " ", text).strip()


def remove_copies(articles: pd.DataFrame) -> pd.DataFrame:
    """Keep one article of each group of copies. News sites often publish the same agency text with small changes."""
    articles = articles[articles["text"].str.split().str.len() >= SHORTEST].reset_index(drop=True)
    vectors = TfidfVectorizer(preprocessor=lower, sublinear_tf=True).fit_transform(articles["text"])
    similarity = vectors @ vectors.T
    similarity.data[similarity.data < SAME_ARTICLE] = 0
    similarity.eliminate_zeros()
    group = pd.Series(connected_components(similarity, directed=False)[1])
    one_category = articles.groupby(group)["category"].transform("nunique") == 1
    return articles[one_category & ~group.duplicated()].reset_index(drop=True)


def load_ttc3600(copies: bool = False) -> pd.DataFrame:
    """Articles of six Turkish news sites."""
    rows = [
        (path.parent.name, clean(path.read_text(encoding="utf-8-sig")))
        for path in sorted((DATA / "TTC-3600_Orj").glob("*/*.txt"))
    ]
    articles = pd.DataFrame(rows, columns=["category", "text"])
    return articles if copies else remove_copies(articles)


def load_ttc4900() -> pd.DataFrame:
    """A second collection for the test. World news has no matching category and is left out."""
    articles = pd.read_csv(DATA / "ttc4900.csv")
    articles["category"] = articles["category"].str.strip().replace("kultur", "kultursanat")
    articles = articles[articles["category"] != "dunya"]
    return remove_copies(articles.assign(text=articles["text"].str.replace("_", " ").map(clean)))


def remove_shared(articles: pd.DataFrame, known: pd.DataFrame) -> pd.DataFrame:
    """Remove articles that are also in the other collection."""
    vectorizer = TfidfVectorizer(preprocessor=lower, sublinear_tf=True).fit(known["text"])
    similarity = vectorizer.transform(articles["text"]) @ vectorizer.transform(known["text"]).T
    return articles[similarity.max(axis=1).toarray().ravel() < SAME_ARTICLE].reset_index(drop=True)
