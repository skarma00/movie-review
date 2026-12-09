# 🎬 CineSense — Movie Review Sentiment Analysis Using Naive Bayes

**CineSense** is an end-to-end Machine Learning & NLP web application built with **Python**, **Streamlit**, and **Scikit-learn**. It classifies movie reviews as **Positive** or **Negative** using **TF-IDF feature extraction** and **Multinomial Naive Bayes**, trained on the 50,000-review Stanford IMDB dataset.

---

## Key Features

- **🏠 Home Dashboard:** High-level project KPIs, end-to-end ML pipeline overview, and quick-launch navigation cards.
- **✍️ Single Review Analysis:** Real-time sentiment classification with input validation, one-click sample presets (Positive, Negative, Negation), calibrated probability bars, and explainable top contributing n-grams.
- **📁 Batch Review Analysis:** Upload any CSV file, choose the review column, score hundreds of reviews at once, inspect sentiment & confidence charts, and download the enriched CSV.
- **📊 Model Performance Dashboard:** Genuine test-set evaluation metrics, annotated Confusion Matrix heatmap, ROC-AUC curve, Classification Report, top predictive n-grams, and IMDB dataset/split distributions.
- **📘 About the Model:** Clear explanation of Bayes' Theorem, TF-IDF bigrams, negation-preserving preprocessing, and live hyperparameters.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Web UI & Charts** | Streamlit, Plotly |
| **Machine Learning** | Scikit-learn (`TfidfVectorizer`, `MultinomialNB`, `Pipeline`) |
| **NLP & Data** | NLTK (English stopwords), Pandas, NumPy |
| **Serialization** | Joblib |
| **Testing** | Python `unittest`, Streamlit `AppTest` |

---

## Machine Learning Workflow

```mermaid
flowchart LR
    A["Raw IMDB 50k Reviews"] --> B["Deduplication & Cleaning<br/>(49,582 Clean Reviews)"]
    B --> C["Stratified 80/20 Split<br/>(39,665 Train / 9,917 Test)"]
    C --> D["TF-IDF Vectorizer<br/>(50,000 Unigrams + Bigrams)"]
    D --> E["Multinomial Naive Bayes<br/>(alpha = 1.0)"]
    E --> F["Joblib Pipeline & Metrics<br/>(88.31% Accuracy, 0.9507 AUC)"]
```

### 1. Dataset & Negation-Aware Preprocessing (`src/data_loader.py`, `src/preprocessing.py`)
- **Source:** Official Stanford IMDB 50,000 Movie Reviews dataset (`stanfordnlp/imdb`, 25,000 train + 25,000 test).
- **Deduplication:** Removed `418` exact duplicate reviews, yielding **`49,582` clean reviews** (`24,884` Positive / `50.19%`, `24,698` Negative / `49.81%`).
- **Text Normalization:**
  - Unescapes HTML entities and strips HTML tags (`<br />`) and URLs.
  - Lowercases text and expands common contractions (`didn't` → `did not`, `won't` → `will not`).
  - Removes punctuation/digits and filters NLTK English stopwords **while preserving critical negation words** (`not`, `no`, `never`, `nor`, `neither`, `cannot`, `without`, etc.) so phrases like `"not good"` keep their negative polarity.
  - Reduces average review length from **231.35 raw words** to **121.18 cleaned words**.

### 2. Feature Extraction & Model Training (`src/model.py`)
- **Stratified Split:** `80%` training (`39,665` reviews) / `20%` held-out test (`9,917` reviews) with `stratify=y` and `random_state=42`.
- **TF-IDF (`TfidfVectorizer`):** `ngram_range=(1, 2)`, `max_features=50000`, `min_df=2`, `sublinear_tf=True`. Captures both single words (`masterpiece`) and two-word sentiment phrases (`waste time`, `not good`, `excellent film`).
- **Classifier (`MultinomialNB`):** Laplace smoothing `alpha=1.0`, packaged inside a Scikit-learn `Pipeline` to prevent data leakage and exported with `joblib.dump(..., compress=3)`.

---

## How Multinomial Naive Bayes Works

Multinomial Naive Bayes applies **Bayes' Theorem** to estimate the posterior probability of a sentiment class $c \in \{\text{Negative}, \text{Positive}\}$ given a document $d$ represented by TF-IDF weighted terms $w_1, w_2, \dots, w_n$:

$$P(c \mid d) \propto P(c) \prod_{i=1}^{n} P(w_i \mid c)$$

1. **Class Prior $P(c)$:** Baseline probability of Positive vs. Negative reviews in the training set (~50%).
2. **Feature Likelihood $P(w_i \mid c)$:** How strongly each word or bigram $w_i$ is associated with class $c$, smoothed with Laplace smoothing ($\alpha = 1.0$) so unseen words never cause zero probabilities.
3. **Conditional Independence ("Naive" Assumption):** Treats words as conditionally independent given the sentiment class—making training and inference remarkably fast while delivering strong accuracy on high-dimensional text.

---

## Actual Model Performance (Held-Out Stratified Test Set)

Evaluated on **`9,917`** unseen IMDB reviews:

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **88.31%** |
| **Precision (Positive)** | **87.46%** |
| **Recall (Positive)** | **89.55%** |
| **F1-Score (Positive)** | **88.49%** |
| **ROC-AUC** | **0.9507** |

**Confusion Matrix** (`rows = Actual [Neg, Pos]`, `cols = Predicted [Neg, Pos]`):

| | Predicted Negative | Predicted Positive |
| :--- | :---: | :---: |
| **Actual Negative (4,940)** | **4,301** (True Neg) | 639 (False Pos) |
| **Actual Positive (4,977)** | 520 (False Neg) | **4,457** (True Pos) |

---

## Project Structure

```text
movie-review/
├── .streamlit/
│   └── config.toml                 # Dark cinematic theme & server settings
├── data/
│   ├── raw/                        # Raw IMDB dataset files (gitignored)
│   └── processed/                  # Cleaned CSV & EDA summary JSON (gitignored)
├── models/                         # Saved Joblib pipeline & metrics JSON (gitignored)
├── src/
│   ├── __init__.py
│   ├── config.py                   # Centralized paths & app version
│   ├── data_loader.py              # IMDB dataset download & raw inspection
│   ├── preprocessing.py            # Text cleaning & negation-safe stopword filtering
│   ├── eda.py                      # Exploratory data analysis summary generator
│   ├── model.py                    # Stratified split, TF-IDF + MultinomialNB, evaluation
│   ├── predictor.py                # Single & batch prediction + input validation
│   └── ui/
│       ├── __init__.py
│       ├── theme.py                # Midnight-black/charcoal/red/gold CSS & Plotly theme
│       ├── components.py           # Reusable hero, KPI, and info card components
│       ├── data_cache.py           # Shared Streamlit data & resource caches
│       └── pages/
│           ├── __init__.py
│           ├── home.py             # Home Dashboard
│           ├── single_review.py    # Single Review Analysis
│           ├── batch_review.py     # Batch CSV Analysis & Export
│           ├── performance.py      # Model Evaluation Dashboard
│           └── about.py            # About the Model & Algorithm Guide
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py       # Preprocessing & cleaning unit tests
│   ├── test_model_and_predictor.py # Model & prediction integration tests
│   └── test_ui_e2e.py              # Streamlit AppTest end-to-end UI tests
├── .gitignore
├── app.py                          # Streamlit multi-page router entry point
├── README.md
└── requirements.txt
```

---

## Installation & Execution (Windows PowerShell)

### 1. Clone the Repository & Install Dependencies
```powershell
git clone https://github.com/skarma00/movie-review.git
cd movie-review
python -m pip install -r requirements.txt
```

*(If multiple Python versions are installed on Windows, replace `python` with your Python 3.13 path, e.g. `& "C:\Users\dhark\AppData\Local\Programs\Python\Python313\python.exe"`.)*

### 2. Prepare the Dataset, Run EDA & Train the Model
Run these three commands once to download the 50k IMDB dataset + NLTK stopwords, clean the reviews, compute EDA statistics, and train/save the Joblib Naive Bayes pipeline:

```powershell
python -m src.data_loader
python -m src.preprocessing
python -m src.eda
python -m src.model
```

### 3. Run the Automated Test Suite
```powershell
python -m unittest discover -s tests -v
```

### 4. Launch the CineSense Web Application
```powershell
python -m streamlit run app.py
```

Open **`http://localhost:8501`** in your browser to use CineSense.

---

## Adding UI Screenshots (Optional for Portfolio / Project Report)

Once the app is running locally at `http://localhost:8501`, you can capture screenshots of the **Home Dashboard**, **Single Review Analysis**, **Batch Review Analysis**, and **Model Performance** pages (e.g. using Windows Snipping Tool `Win + Shift + S`), save them inside `docs/screenshots/`, and embed them in Markdown like:

```markdown
![Home Dashboard](docs/screenshots/home_dashboard.png)
```
