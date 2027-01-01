# Turkish News Classification

[![CI](https://github.com/sedanurpeker/turkish-news-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/sedanurpeker/turkish-news-classification/actions/workflows/ci.yml)

Sorts Turkish news articles into six categories: economy, culture and arts, health, politics, sport and technology. Articles that the model is not sure about go to a separate list for a person.

![The news desk with ten articles in six categories and two articles to check](docs/app.png)

## Results

The models were trained on 2,560 articles of the TTC-3600 collection. TTC-4900 is a second collection that was not used for training or for any decision.

| Model | 5-fold cross-validation | TTC-3600 test (641 articles) | TTC-4900 (2,572 articles) |
|---|---|---|---|
| Linear SVM | 94.1% | 93.9% | 91.0% |
| Logistic Regression, whole words | 93.8% | 93.1% | 90.9% |
| **Logistic Regression** | **93.7%** | **93.8%** | **90.7%** |
| Naive Bayes | 93.2% | 92.0% | 90.9% |
| Random Forest | 90.3% | 90.5% | 87.2% |

The first three models are very close. The app uses Logistic Regression on word stems because it gives a probability, its score can be split exactly over the words, and it needs half as many features as whole words (17,292 instead of 33,973).

## Sure and not sure

The app gives a category only when the model is at least 60% sure. The limit was chosen with cross-validation.

| Test articles | Articles that get a category | Accuracy of these articles | Accuracy of all articles |
|---|---|---|---|
| TTC-3600 | 88% | 97.2% | 93.8% |
| TTC-4900 | 84% | 96.0% | 90.7% |

![Accuracy of each model, the effect of the limit and the number of training articles](docs/results.png)

## Problems in the data

| Problem | Solution |
|---|---|
| 399 of 3,600 articles are copies, have almost no text or have two categories | One copy of each article is kept |
| 1,051 articles of TTC-4900 are also in TTC-3600 | They are not used in the second test |
| Python changes the letter `I` to `i`, but in Turkish it is `ı` | The text is changed to small letters with Turkish rules |
| Turkish adds endings: *ekonomi, ekonomide, ekonominin* | Only the first six letters of each word are used |

News sites publish the same agency text with small changes. The copies were therefore found with text similarity and not only with exact matches.

## How it works

1. **Words:** the text is split into words and each word is cut to its first six letters.
2. **TF-IDF:** a word that is frequent in the article and rare in others gets a high value.
3. **Logistic Regression:** each word has one weight for each category. The score is the sum of weight x value.
4. **Explanation:** the effect of a word is its part of this sum.

Training uses scikit-learn. The saved model is a small file with the weights, and the app calculates the result with NumPy only.

## Web app

Paste one or more articles and the app puts each one into its category. The interface is in Turkish.

- A click on an article shows the deciding words and the probability of every category.
- The user can change the category of an article.
- The results can be downloaded as a CSV file for Excel.

| Details of an article | Dark mode |
|---|---|
| ![Marked words and probabilities of one article](docs/details.png) | ![The news desk in dark mode](docs/dark.png) |

| File | Content |
|---|---|
| `app.py` | FastAPI with one address: `/api/classify` |
| `news/` | Turkish text preparation, cleaning and the model |
| `web/` | The page: one HTML, one CSS and one JavaScript file |
| `train.py` | Compares the models and saves the model of the app |

## Run locally

Requires Python 3.11 or later. The commands are for Windows Command Prompt.

```bash
git clone https://github.com/sedanurpeker/turkish-news-classification.git
cd turkish-news-classification
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m uvicorn app:app
```

Open http://127.0.0.1:8000 in the browser. The API documentation is at http://127.0.0.1:8000/docs.

To train the model again and run the tests:

```bash
python -m pip install -r requirements-dev.txt
python train.py
python -m pytest
```

## Limitations

- The articles are several years old, so new topics and names are harder for the model.
- An article about two topics, such as the finances of a football club, has only one category in the data.
- Economy, politics and technology are mixed up most often.
- Language models such as BERTurk were not tested.

## Data

- [TTC-3600](https://archive.ics.uci.edu/dataset/407/ttc+3600+benchmark+dataset+for+turkish+text+categorization): D. Kılınç et al., *TTC-3600: A new benchmark dataset for Turkish text categorization*, Journal of Information Science, 2017.
- [TTC-4900](https://github.com/savasy/TurkishTextClassification): S. Yıldırım and T. Yıldız, *A comparative analysis of text classification for Turkish language*, Pamukkale University Journal of Engineering Sciences, 2018.

The rights to the articles belong to the news sites, so the articles are not stored in this repository. `train.py` downloads them from their sources. The example articles in the app were written for this project.

## AI assistance

AI tools were used for the interface design and for parts of the code.

## License

The code is licensed under [MIT](LICENSE).
