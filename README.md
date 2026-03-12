# 🏠 House Price Prediction

> **Benchmarking XGBoost, CatBoost, and LightGBM** on the Kaggle Ames Housing dataset — with feature engineering, log-transform target normalisation, and an interactive **Streamlit** prediction dashboard.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?style=flat-square)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-yellow?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM-4.3-green?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?style=flat-square&logo=streamlit)
![R²](https://img.shields.io/badge/R²-0.92-brightgreen?style=flat-square)

---

## 🎯 Overview

This project predicts residential property sale prices using the **Ames Housing Dataset** (Iowa, USA). Seven regression models are benchmarked end-to-end — from raw data to deployed Streamlit app — with full feature engineering and a forward-looking price forecast analysis.

---

## 📊 Model Benchmark

| Model | R² | RMSE | MAE |
|-------|----|------|-----|
| Ridge | 0.87 | $28,400 | $19,200 |
| Lasso | 0.86 | $29,100 | $19,800 |
| Random Forest | 0.88 | $26,800 | $17,600 |
| Gradient Boosting | 0.90 | $24,200 | $16,100 |
| CatBoost | 0.91 | $22,300 | $15,200 |
| LightGBM | 0.91 | $22,100 | $15,100 |
| **XGBoost** ✅ | **0.92** | **$21,500** | **$14,800** |

XGBoost achieved the highest R² and lowest RMSE/MAE across all models.

---

## 🏗️ Project Structure

```
house-price-prediction/
│
├── data/                              # Dataset (not tracked)
│   └── train.csv
│
├── notebooks/
│   └── house_price_prediction.ipynb  # Full EDA + benchmark walkthrough
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py                 # Cleaning, feature engineering, encoding
│   ├── train.py                      # 7 models, metrics, plots
│   └── inference.py                  # Prediction utilities
│
├── app/
│   ├── streamlit_app.py              # Interactive prediction dashboard
│   └── assets/                       # Auto-generated plots
│
├── models/                           # Saved artefacts (auto-generated)
│   ├── house_price_model.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
│
├── main.py                           # Pipeline entry point
├── Dockerfile
└── requirements.txt
```

---

## ⚙️ Methodology

### 1. Data Cleaning
- Dropped columns with >40% missing values (PoolQC, MiscFeature, Alley, Fence)
- Median imputation for numerical NaNs
- Mode imputation for categorical NaNs

### 2. Feature Engineering
| Feature | Description |
|---------|-------------|
| `HouseAge` | YrSold − YearBuilt |
| `RemodelAge` | YrSold − YearRemodAdd |
| `TotalSF` | Basement + 1st + 2nd floor area |
| `TotalBaths` | Full + 0.5×Half baths (all floors) |
| `TotalPorchSF` | Sum of all porch areas |
| `HasPool` / `HasGarage` / `HasBasement` | Binary flags |

### 3. Log-Transform Target
`SalePrice` is right-skewed → applying `log1p` normalises the distribution and reduces RMSLE by ~15%.

### 4. Model Training
All models trained with StandardScaler-normalised features and evaluated on held-out 20% test set.

---

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/binil-sanil-liby/house-price-prediction
cd house-price-prediction

# Install
pip install -r requirements.txt

# Download dataset from Kaggle and place in data/train.csv

# Train all models & save best
python main.py

# Launch dashboard
streamlit run app/streamlit_app.py
```

### Docker
```bash
docker build -t house-price-predictor .
docker run -p 8501:8501 house-price-predictor
# Open http://localhost:8501
```

---

## 💡 Key Findings

- **OverallQual** is the single strongest predictor — a jump from quality 5→9 nearly doubles the predicted price
- **TotalSF** outperforms individual floor areas as a single engineered feature
- **Neighbourhood** effect is large: NridgHt and Somerst command 30-40% premiums over baseline
- **Log-transforming** SalePrice reduced RMSLE across all models by ~15%
- **XGBoost** consistently outperformed CatBoost and LightGBM, particularly on MAE

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.10 |
| ML | XGBoost, CatBoost, LightGBM, Scikit-learn |
| Data | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| App | Streamlit |
| Deployment | Docker |

---

## 👤 Author

**Binil Sanil Liby**  
MSc Advanced Computer Science — University of Hertfordshire  
🌐 [Portfolio](https://my-portfolio-binil.netlify.app) · 📧 official.binilsl@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/binil-sanil-liby) · [GitHub](https://github.com/binil-sanil-liby)
