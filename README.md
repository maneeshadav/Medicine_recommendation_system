# Medicine Recommendation System Using OCR and Machine Learning

**Educational prototype only. Not medical advice. Similar is not interchangeable.**

## Problem and objectives
Read a prescription image, extract a medicine name, let the user confirm it, and list computationally
similar records from a structured dataset.

## Features
OCR with confidence scores, manual correction, spelling-tolerant matching, TF-IDF + cosine similarity,
K-Means clustering, SQLite storage, Streamlit interface, tests.

## Technologies
Python, Pandas, NumPy, scikit-learn, OpenCV, Tesseract, SQLite, Streamlit, Matplotlib, Seaborn, Joblib.

## Architecture and workflow
CSV -> cleaning -> SQLite -> TF-IDF features -> K-Means
Image -> OpenCV -> Tesseract -> name match -> **user confirms** -> cosine ranking -> display

Search covers all records (about 11.8k is small), so clusters are used for exploration, not filtering.
Similarity = 0.7 x ingredient cosine + 0.3 x uses cosine (chosen weights). Brand names are not features.
A candidate must share at least one ingredient. Strength is not in the score; it is shown as a flag.

## Dataset
[11000 Medicine Details](https://www.kaggle.com/datasets/singhnavjot2062001/11000-medicine-details),
labelled CC0, scraped from 1mg. The CC0 label does not prove the original site gave permission.
The data is not included in this repository.

## Structure
| Path | Purpose |
|---|---|
| src/config.py | paths and settings |
| src/inspect_dataset.py | first look at the data |
| src/data_preprocessing.py | cleaning |
| src/eda.py | charts |
| src/database.py, database/ | schema, SQL queries, access |
| src/image_preprocessing.py, src/ocr_extraction.py | OpenCV and Tesseract |
| src/feature_extraction.py, src/similarity.py | TF-IDF and cosine |
| src/clustering.py | K-Means and choice of k |
| src/recommendation.py | matching and ranking |
| src/evaluation.py | metrics |
| src/main.py | command line |
| app/streamlit_app.py | web interface |
| tests/ | pytest tests |

## Setup (Mac)
    brew install tesseract
    python3 -m venv .venv && source .venv/bin/activate
    python -m pip install -r requirements.txt
Windows: `py -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, install Tesseract, and set `TESSERACT_CMD`
to the full path of tesseract.exe. Linux: `sudo apt install tesseract-ocr`.

Put `Medicine_Details.csv` in `data/raw/`.

## Run
    python src/main.py all        # preprocess, charts, database, features, K-Means, evaluation
    python -m streamlit run app/streamlit_app.py
    python src/main.py recommend augmentin 625
    python -m pytest

Retrain (`all`) after adding medicines: new terms are not in the saved vocabulary. This also clears history.

## Evaluation
Silhouette and Davies-Bouldin measure cluster shape. Precision@5 and Recall@5 use shared listed use as a
proxy for relevance, ranking by ingredients only. For OCR: `python src/main.py ocr-eval image.png truth.txt`.

**Results:** copy the numbers from reports/evaluation_report.md after your run.

## Screenshots
Add your own, using a made-up prescription only.

## Limitations
Tesseract reads handwriting poorly. No therapeutic category. Static dataset. No clinical validation.
Proxy relevance labels.

## Future improvements
Pharmacist-labelled relevance set, therapeutic categories joined on exact name and composition,
a handwriting OCR model, Hierarchical Clustering and DBSCAN experiments.

## Medical disclaimer
Always verify with a qualified doctor or pharmacist. Never change a prescription based on this tool.

## Author
Maneesha Varma
