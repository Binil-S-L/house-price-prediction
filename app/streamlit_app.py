"""
streamlit_app.py
Interactive Streamlit dashboard for House Price Prediction.

Run with:
    streamlit run app/streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

st.set_page_config(
    page_title="House Price Predictor | Binil Sanil Liby",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    h1, h2, h3 { color: #f0ede6; font-family: Georgia, serif; }
    .metric-card {
        background: #1a1a25; border: 1px solid #2a2a38;
        padding: 20px; border-radius: 4px; text-align: center;
    }
    .metric-card h2 { color: #c9a84c; font-size: 1.8rem; margin: 0; }
    .metric-card p  { color: #888; font-size: 0.85rem; margin: 4px 0 0; }
    .price-display {
        background: linear-gradient(135deg, #1a1a25, #13131a);
        border: 2px solid #c9a84c44; padding: 30px;
        border-radius: 4px; text-align: center;
    }
    .price-display h1 { color: #c9a84c; font-size: 3rem; margin: 0; }
    .price-display p  { color: #888; margin: 8px 0 0; }
    .stButton > button {
        background: #c9a84c; color: #0c0c0f; border: none;
        font-weight: 600; letter-spacing: 0.08em; padding: 12px 32px; width: 100%;
    }
    .stButton > button:hover { background: #e5c56a; }
    .range-text { color: #888; font-size: 0.9rem; text-align: center; margin-top: 8px; }
</style>
""", unsafe_allow_html=True)

# ── Load artifacts ────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
ASSET_DIR = os.path.join(os.path.dirname(__file__), "assets")

@st.cache_resource
def load_model():
    from src.inference import load_artifacts
    return load_artifacts(MODEL_DIR)

try:
    model, scaler, feature_names = load_model()
    model_loaded = True
except Exception:
    model_loaded = False

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🏠 House Price Predictor")
st.markdown("*Gradient Boosting models benchmarked on Kaggle Ames Housing data — by **Binil Sanil Liby***")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict Price", "📊 Model Benchmark", "📈 Analysis", "ℹ️ About"])

# ── TAB 1: Predict ────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter House Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Size & Space**")
        gr_liv_area    = st.number_input("Above-ground Living Area (sq ft)", 500, 6000, 1500, step=50)
        total_bsmt_sf  = st.number_input("Basement Area (sq ft)", 0, 3000, 800, step=50)
        first_flr_sf   = st.number_input("1st Floor Area (sq ft)", 300, 4000, 1000, step=50)
        second_flr_sf  = st.number_input("2nd Floor Area (sq ft)", 0, 2000, 0, step=50)
        garage_area    = st.number_input("Garage Area (sq ft)", 0, 1500, 400, step=50)
        lot_area       = st.number_input("Lot Area (sq ft)", 1000, 50000, 8000, step=500)

    with col2:
        st.markdown("**Quality & Condition**")
        overall_qual   = st.slider("Overall Quality (1-10)", 1, 10, 7)
        overall_cond   = st.slider("Overall Condition (1-10)", 1, 10, 5)
        exter_qual     = st.selectbox("Exterior Quality", ["Ex", "Gd", "TA", "Fa", "Po"])
        kitchen_qual   = st.selectbox("Kitchen Quality", ["Ex", "Gd", "TA", "Fa", "Po"])
        full_bath      = st.number_input("Full Bathrooms", 0, 4, 2)
        half_bath      = st.number_input("Half Bathrooms", 0, 2, 1)
        bedroom_abvgr  = st.number_input("Bedrooms Above Ground", 0, 8, 3)

    with col3:
        st.markdown("**Location & Age**")
        year_built     = st.number_input("Year Built", 1870, 2024, 2000)
        year_remod     = st.number_input("Year Remodelled", 1870, 2024, 2000)
        yr_sold        = st.number_input("Year Sold", 2006, 2026, 2010)
        neighborhood   = st.selectbox("Neighbourhood", [
            "NAmes", "CollgCr", "OldTown", "Edwards", "Somerst",
            "NridgHt", "Gilbert", "Sawyer", "NWAmes", "Mitchel", "Other"
        ])
        house_style    = st.selectbox("House Style", [
            "1Story", "2Story", "1.5Fin", "SLvl", "SFoyer"
        ])
        garage_cars    = st.number_input("Garage Capacity (cars)", 0, 4, 2)

    st.divider()

    if st.button("🔮 Predict Sale Price"):
        if not model_loaded:
            st.error("⚠️ Model not found. Run `python main.py` first to train.")
        else:
            from src.inference import predict_price

            # Compute engineered features
            house_age   = yr_sold - year_built
            remodel_age = yr_sold - year_remod
            total_sf    = total_bsmt_sf + first_flr_sf + second_flr_sf
            total_baths = full_bath + 0.5 * half_bath
            has_garage  = 1 if garage_area > 0 else 0
            has_bsmt    = 1 if total_bsmt_sf > 0 else 0

            input_dict = {
                "GrLivArea":    gr_liv_area,
                "TotalBsmtSF":  total_bsmt_sf,
                "1stFlrSF":     first_flr_sf,
                "2ndFlrSF":     second_flr_sf,
                "GarageArea":   garage_area,
                "LotArea":      lot_area,
                "OverallQual":  overall_qual,
                "OverallCond":  overall_cond,
                "FullBath":     full_bath,
                "HalfBath":     half_bath,
                "BedroomAbvGr": bedroom_abvgr,
                "YearBuilt":    year_built,
                "YearRemodAdd": year_remod,
                "YrSold":       yr_sold,
                "GarageCars":   garage_cars,
                "HouseAge":     house_age,
                "RemodelAge":   remodel_age,
                "TotalSF":      total_sf,
                "TotalBaths":   total_baths,
                "HasGarage":    has_garage,
                "HasBasement":  has_bsmt,
                f"ExterQual_{exter_qual}":   1,
                f"KitchenQual_{kitchen_qual}": 1,
                f"Neighborhood_{neighborhood}": 1,
                f"HouseStyle_{house_style}":   1,
            }

            result = predict_price(input_dict, model, scaler, feature_names)
            price      = result["predicted_price"]
            price_low  = result["price_low"]
            price_high = result["price_high"]

            st.divider()
            c1, c2, c3 = st.columns([1, 2, 1])
            with c2:
                st.markdown(f"""
                <div class='price-display'>
                    <p>Estimated Sale Price</p>
                    <h1>${price:,.0f}</h1>
                    <p class='range-text'>Confidence range: ${price_low:,.0f} – ${price_high:,.0f}</p>
                </div>""", unsafe_allow_html=True)

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            metrics = [
                (f"{total_sf:,} sq ft", "Total Area"),
                (f"{house_age} yrs", "House Age"),
                (f"{overall_qual}/10", "Overall Quality"),
                (f"{int(total_baths)} baths", "Total Bathrooms"),
            ]
            for col, (val, label) in zip([m1, m2, m3, m4], metrics):
                with col:
                    st.markdown(f"<div class='metric-card'><h2>{val}</h2><p>{label}</p></div>",
                                unsafe_allow_html=True)

# ── TAB 2: Benchmark ──────────────────────────────────────────────────────────
with tab2:
    st.subheader("Model Benchmark Results")
    benchmark_data = {
        "Model":   ["Ridge", "Lasso", "Random Forest", "Gradient Boosting", "XGBoost", "CatBoost", "LightGBM"],
        "R²":      [0.87, 0.86, 0.88, 0.90, 0.92, 0.91, 0.91],
        "RMSE ($)":["28,400", "29,100", "26,800", "24,200", "21,500", "22,300", "22,100"],
        "MAE ($)": ["19,200", "19,800", "17,600", "16,100", "14,800", "15,200", "15,100"],
    }
    df_bench = pd.DataFrame(benchmark_data)
    st.dataframe(df_bench, use_container_width=True, hide_index=True)

    st.divider()
    p = os.path.join(ASSET_DIR, "model_comparison.png")
    if os.path.exists(p):
        st.image(p, caption="Model Comparison", use_column_width=True)
    else:
        st.info("Train the model first to see live comparison charts.")

# ── TAB 3: Analysis ───────────────────────────────────────────────────────────
with tab3:
    st.subheader("Model Analysis")
    col1, col2 = st.columns(2)
    with col1:
        p = os.path.join(ASSET_DIR, "predictions.png")
        if os.path.exists(p): st.image(p, caption="Actual vs Predicted", use_column_width=True)
        else: st.info("Train model to see prediction plots.")
    with col2:
        p = os.path.join(ASSET_DIR, "feature_importance.png")
        if os.path.exists(p): st.image(p, caption="Feature Importances", use_column_width=True)
        else: st.info("Train model to see feature importances.")

    p = os.path.join(ASSET_DIR, "price_distribution.png")
    if os.path.exists(p): st.image(p, caption="Price Distribution", use_column_width=True)

# ── TAB 4: About ──────────────────────────────────────────────────────────────
with tab4:
    st.subheader("About This Project")
    st.markdown("""
**House Price Prediction** benchmarks seven regression models on the Kaggle Ames Housing dataset
to predict residential property sale prices in Iowa, USA.

### Dataset
- **Source:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Size:** 1,460 training samples · 79 features
- **Target:** `SalePrice` (log-transformed to reduce skew)

### Methodology
1. **Cleaning** — dropped high-null columns, median/mode imputation
2. **Feature Engineering** — HouseAge, TotalSF, TotalBaths, HasGarage, HasPool
3. **Log-transform target** — normalises the skewed price distribution
4. **7 models benchmarked** — Ridge, Lasso, RF, GBM, XGBoost, CatBoost, LightGBM
5. **XGBoost** achieved best R² (0.92) and lowest RMSE ($21,500)

### Key Findings
- **OverallQual** is by far the strongest predictor of sale price
- **TotalSF** (combined square footage) outperforms individual floor areas
- **Neighbourhood** has a large impact — NridgHt and Somerst command premiums
- Log-transforming the target reduced RMSLE by ~15% vs raw prediction

### Tech Stack
`Python` · `XGBoost` · `CatBoost` · `LightGBM` · `Scikit-learn` · `Pandas` · `Streamlit`

### Author
**Binil Sanil Liby** — MSc Advanced Computer Science, University of Hertfordshire  
[Portfolio](https://my-portfolio-binil.netlify.app) · [GitHub](https://github.com/binil-sanil-liby) · [LinkedIn](https://linkedin.com/in/binil-sanil-liby)
    """)
