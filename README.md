# Medicine Recommendation System Using OCR and Machine Learning

**Educational prototype only. Not medical advice. Similar medicines are not necessarily interchangeable.**

## Problem and Objectives
A Python-based system that extracts medicine names from prescription images using OCR, allows users to verify the extracted text, and recommends computationally similar medicine records from a structured dataset.

## Features
- Prescription image OCR with confidence scores.
- Manual correction of extracted medicine names.
- Spelling-tolerant medicine matching.
- TF-IDF and cosine similarity recommendations.
- K-Means clustering.
- SQLite database integration.
- Streamlit web interface.
- Automated testing using pytest.

## Technologies
Python, Pandas, NumPy, Scikit-learn, OpenCV, Tesseract, Pytesseract, SQLite, Streamlit, Matplotlib, Seaborn, Joblib, Pytest.

## Architecture and Workflow

**Recommendation pipeline:**
```text
CSV → Cleaning → SQLite → TF-IDF → K-Means
    → Similarity Ranking → Recommendations
```

**OCR pipeline:**
```text
Prescription Image → OpenCV → Tesseract
→ Medicine Name Matching → User Confirmation
→ Recommendation Engine
```

## Recommendation Methodology
The recommendation score combines two types of similarity:

**Score = 0.7 × Ingredient Similarity + 0.3 × Uses Similarity**

- Ingredient similarity: 70%.
- Uses similarity: 30%.
- Brand names are excluded from similarity features.
- Candidates must share at least one ingredient.
- Strength is excluded from the score and displayed separately as a warning flag.
- All records are searched (approximately 11.8k records); K-Means is used for exploration rather than filtering recommendations.

Similarity does not establish medical interchangeability.

## Dataset
[11000 Medicine Details – Kaggle](https://www.kaggle.com/datasets/singhnavjot2062001/11000-medicine-details)

The dataset contains medicine names, compositions, manufacturers, uses and other attributes. It is attributed to scraped information from 1mg. Although Kaggle lists a CC0 licence, this does not independently establish permission from the original website.

The dataset is not included in this repository. Place `Medicine_Details.csv` inside `data/raw/`.

## Project Structure

| Path | Purpose |
|---|---|
| src/config.py | Paths and settings |
| src/inspect_dataset.py | Dataset inspection |
| src/data_preprocessing.py | Data cleaning |
| src/eda.py | Exploratory data analysis |
| src/database.py | SQLite operations |
| src/image_preprocessing.py | Image processing |
| src/ocr_extraction.py | OCR text extraction |
| src/feature_extraction.py | TF-IDF features |
| src/similarity.py | Cosine similarity |
| src/clustering.py | K-Means |
| src/recommendation.py | Recommendation engine |
| src/evaluation.py | Evaluation metrics |
| src/main.py | Command-line execution |
| app/streamlit_app.py | Web interface |
| tests/ | Automated tests |

## Installation and Setup

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**OCR setup (optional):**

The Python package Pytesseract requires the Tesseract OCR executable separately.

Homebrew installation was skipped on macOS 13 because it attempted to build numerous dependencies from source. MacPorts is an alternative:

```bash
sudo port install tesseract
```

Verify:

```bash
tesseract --version
```

The core recommendation engine can run independently of OCR.

### Windows
Create a virtual environment, install `requirements.txt`, and install Tesseract separately. Configure `TESSERACT_CMD` with the path to `tesseract.exe` if necessary.

### Linux
Install Tesseract using `sudo apt install tesseract-ocr`, then install the Python dependencies.

## Running the Project

Place `Medicine_Details.csv` in `data/raw/`.

```bash
# Run complete pipeline
python src/main.py all

# Launch Streamlit
python -m streamlit run app/streamlit_app.py

# Recommend medicines
python src/main.py recommend augmentin 625

# Run tests
python -m pytest -v
```

Rerun the complete pipeline after modifying the dataset because saved features and vocabulary may need rebuilding. The pipeline also clears recommendation history.

## Evaluation
- **Silhouette Score:** Measures clustering quality.
- **Davies-Bouldin Index:** Measures cluster separation.
- **Precision@5:** Measures relevant results among the top five recommendations.
- **Recall@5:** Measures retrieval of relevant records among the top five.

Shared listed medicine uses are used as a proxy for recommendation relevance, not clinical validation.

For OCR evaluation:

```bash
python src/main.py ocr-eval image.png truth.txt
```

See `reports/evaluation_report.md` for results from the latest run.

## Screenshots
Add screenshots of the Streamlit interface, OCR extraction and recommendation results. Use synthetic prescription images only.

## Limitations
- Tesseract has limited accuracy with handwritten prescriptions.
- The dataset is static.
- No clinically validated therapeutic classification.
- Recommendation relevance uses proxy labels.
- No clinical validation.

## Future Improvements
- Pharmacist-labelled relevance dataset.
- Therapeutic classification using exact medicine name and composition.
- Handwriting-specific OCR.
- Experiments with Hierarchical Clustering and DBSCAN.

## Medical Disclaimer
Always consult a qualified doctor or pharmacist before making medication-related decisions. Never change a prescription based on this system.

## Author
**Maneesha Varma**  
Electronics and Communication Engineering Undergraduate | 2027
