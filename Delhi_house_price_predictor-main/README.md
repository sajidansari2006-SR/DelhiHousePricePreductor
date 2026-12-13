# Delhi House Price Predictor

Full-stack machine learning web application built with **FastAPI**, **Scikit-Learn**, **Pandas**, **NumPy**, **Joblib**, and **React (Vite + Tailwind CSS + Axios)** using the Kaggle [Delhi House Price Prediction (`MagicBricks.csv`)](https://www.kaggle.com/datasets/neelkamal692/delhi-house-price-prediction) dataset.

## Project Structure

```text
delhi-house-price-predictor/
├── backend/
│   ├── data/                  # Place MagicBricks.csv here
│   ├── main.py                # FastAPI server (/metadata, /predict, /health)
│   ├── train.py               # Data cleaning, Pipeline training, model & metadata export
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx            # Responsive React + Tailwind UI
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   ├── postcss.config.js
│   ├── tailwind.config.js
│   └── vite.config.js
└── README.md
```

## 1. Create Project Directories & Virtual Environment

```bash
mkdir -p delhi-house-price-predictor/backend/data delhi-house-price-predictor/frontend
cd delhi-house-price-predictor/backend

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Download & Prepare the Dataset

Option A — Using Kaggle CLI (requires `~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d neelkamal692/delhi-house-price-prediction -p data --unzip
```

Option B — Manual download:
Download `MagicBricks.csv` from [Kaggle](https://www.kaggle.com/datasets/neelkamal692/delhi-house-price-prediction) and place it at `delhi-house-price-predictor/backend/data/MagicBricks.csv`.

## 3. Train the Model

From `delhi-house-price-predictor/backend` (with `.venv` activated):

```bash
python train.py
```

This cleans `Locality` names, groups rare localities (`< 5` listings) into `"Other"`, drops `Per_Sqft` to prevent data leakage, trains a `RandomForestRegressor` inside a `ColumnTransformer` + `Pipeline` on `np.log1p(Price)`, evaluates `R²` and `MAE` in INR, and writes `model.joblib` and `metadata.json`.

## 4. Install Frontend Dependencies & Run Both Servers

In terminal 1 (Backend):

```bash
cd delhi-house-price-predictor/backend
source .venv/bin/activate
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

In terminal 2 (Frontend):

```bash
cd delhi-house-price-predictor/frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.
