"""
main.py
Run the full house price prediction pipeline end-to-end.

Usage:
    python main.py --data data/train.csv
"""

import argparse
from src.preprocess import load_data, clean_data, engineer_features, encode_features, split_and_scale
from src.train import (
    get_models, train_and_evaluate, get_best_model, save_artifacts,
    plot_model_comparison, plot_predictions, plot_feature_importance, plot_price_distribution
)


def main(data_path: str):
    print("=" * 60)
    print("  HOUSE PRICE PREDICTION — TRAINING PIPELINE")
    print("=" * 60)

    # 1. Load & preprocess
    df = load_data(data_path)
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)

    # 2. Split & scale
    X_train, X_test, y_train, y_test, feature_names, scaler = split_and_scale(df)

    # 3. Plot price distribution
    plot_price_distribution(y_train)

    # 4. Train & benchmark all models
    models = get_models()
    results_df, trained_models = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    # 5. Select best
    best_name, best_model = get_best_model(trained_models, results_df)

    # 6. Save
    save_artifacts(best_model, scaler, feature_names)

    # 7. Plots
    plot_model_comparison(results_df)
    plot_predictions(best_model, X_test, y_test)
    plot_feature_importance(best_model, feature_names)

    print("\n[DONE] Pipeline complete!")
    print("       streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv", help="Path to training CSV")
    args = parser.parse_args()
    main(args.data)
