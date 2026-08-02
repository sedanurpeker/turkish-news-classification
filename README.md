# 📰 Text Classification with Machine Learning

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Processing-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A machine learning project that automatically classifies news articles into categories using the **BBC Full Text Document Classification** dataset.
Text data is cleaned, tokenized, and transformed into features via TF-IDF, then classified using four different machine learning algorithms.

## 📑 Table of Contents

- [Purpose](#-purpose)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Results](#-results)
- [Getting Started](#-getting-started)
- [References](#-references)
- [Author](#-author)

## 🎯 Purpose

- Automatically classify short English news articles into categories: Sport, Business, Entertainment, Politics, and Tech
- Compare the performance of different classification algorithms
- Build a scalable text classification system with high accuracy

## 📊 Dataset

- **Source:** [BBC Full Text Document Classification – Kaggle](https://www.kaggle.com/)
- **Total samples:** 2,225 short news articles
- **Categories:** Business, Entertainment, Politics, Sport, Tech

**Why this dataset works well:**
- Short, single-topic articles → cleaner classification signal
- 5 distinct classes enable a meaningful multi-class comparison
- English-language text, compatible with standard NLP libraries

## 🧪 Methodology

### 1. Data Preprocessing
- Lowercasing
- Removing punctuation and numbers
- Stopword removal
- Cleaning whitespace and line characters

### 2. Feature Extraction
- **TF-IDF** (Term Frequency – Inverse Document Frequency)
- Converts text into numerical vectors suitable for model input

### 3. Algorithms Used
- Multinomial Naive Bayes (MNB)
- Logistic Regression (LR)
- Support Vector Machine (SVM)
- Random Forest (RF)

## 📈 Results

| Model | Accuracy (%) |
|---|---|
| **Support Vector Machine** | **97.30** |
| Logistic Regression | 96.63 |
| Random Forest | 96.40 |
| Multinomial Naive Bayes | 96.18 |

SVM achieved the highest accuracy, while Logistic Regression stood out for its well-balanced performance.

## 🚀 Getting Started

1. Install the required libraries:

```bash
pip install pandas numpy scikit-learn
```

2. Download the dataset and place it in the project folder.

3. Run the model:

```bash
python main.py
```

## 📚 References

- BBC Full Text Document Classification Dataset – Kaggle
- Géron, A. — *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*
- Jurafsky, D., Martin, J. H. — *Speech and Language Processing*

## 👤 Author

**Sedanur Peker**
📧 sedanurpeker05@gmail.com
