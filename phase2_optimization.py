"""
Giai đoạn 2: Tối ưu hóa và Hoàn thiện dự án Machine Learning
Bài toán: Dự đoán điểm thi (Exam_Score) - Hồi quy (Regression)
"""

import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
TARGET = "Exam_Score"
DATA_PATH = "data/StudentPerformanceFactors.csv"
BASELINE_PATH = "baseline_results.csv"

Path("figures").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)


def save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(f"figures/{name}", dpi=150)
    plt.close()


def clip_iqr(s: pd.Series) -> pd.Series:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return s.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)


def main() -> None:
    # 1. Đọc và làm sạch cơ bản (đồng bộ với Giai đoạn 1)
    df = pd.read_csv(DATA_PATH).drop_duplicates().copy()
    df["Hours_Studied"] = clip_iqr(df["Hours_Studied"])
    df[TARGET] = df[TARGET].clip(upper=100)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    # Chia Train/Test trước khi fit preprocessor để tránh data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # 2. Xây dựng Pipeline tiền xử lý với ColumnTransformer
    num_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ]
    )

    # 3. Định nghĩa các mô hình nâng cao và không gian siêu tham số cho GridSearchCV
    models_config = {
        "KNN": {
            "estimator": KNeighborsRegressor(),
            "param_grid": {
                "model__n_neighbors": [5, 7, 11, 15],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        },
        "Decision Tree": {
            "estimator": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "param_grid": {
                "model__max_depth": [5, 8, 10, 15, None],
                "model__min_samples_split": [2, 5, 10, 20],
                "model__min_samples_leaf": [1, 2, 5],
            },
        },
        "Random Forest": {
            "estimator": RandomForestRegressor(
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [10, 15, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2],
            },
        },
    }

    results = []
    best_pipelines = {}

    print("=== BẮT ĐẦU TỐI ƯU HÓA SIÊU THAM SỐ (GridSearchCV, cv=5) ===")
    for name, cfg in models_config.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", cfg["estimator"]),
            ]
        )
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=cfg["param_grid"],
            cv=5,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
            verbose=0,
        )
        grid.fit(X_train, y_train)

        best_pipe = grid.best_estimator_
        best_pipelines[name] = best_pipe

        y_pred_train = best_pipe.predict(X_train)
        y_pred_test = best_pipe.predict(X_test)

        mse = mean_squared_error(y_test, y_pred_test)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred_test)
        r2_test = r2_score(y_test, y_pred_test)
        r2_train = r2_score(y_train, y_pred_train)
        cv_rmse = np.sqrt(-grid.best_score_)

        print(f"\n[{name}]")
        print(f"  Best params : {grid.best_params_}")
        print(f"  CV RMSE     : {cv_rmse:.4f}")
        print(f"  Test MSE    : {mse:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")
        print(f"  R2_test     : {r2_test:.4f} | R2_train: {r2_train:.4f}")

        results.append(
            {
                "Model": f"{name} (Tuned)",
                "MSE": round(mse, 4),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "R2_test": round(r2_test, 4),
                "R2_train": round(r2_train, 4),
                "Best_Params": str(grid.best_params_),
            }
        )

    # 4. So sánh với mô hình cơ sở ở Giai đoạn 1
    results_df = pd.DataFrame(results)
    if os.path.exists(BASELINE_PATH):
        baseline_df = pd.read_csv(BASELINE_PATH)
        baseline_df["Best_Params"] = "Default"
        comparison_df = pd.concat([baseline_df, results_df], ignore_index=True)
    else:
        comparison_df = results_df

    comparison_df.to_csv("phase2_results.csv", index=False)
    print("\n=== BẢNG SO SÁNH KẾT QUẢ ===")
    print(comparison_df[["Model", "MSE", "RMSE", "MAE", "R2_test", "R2_train"]].to_string(index=False))

    # 5. Trực quan hóa so sánh các mô hình
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    models_lbl = comparison_df["Model"]
    colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b3"][: len(models_lbl)]

    axes[0].bar(models_lbl, comparison_df["R2_test"], color=colors)
    axes[0].set_title("So sánh R² trên tập Test (Cao hơn là tốt hơn)")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(models_lbl, comparison_df["RMSE"], color=colors)
    axes[1].set_title("So sánh RMSE trên tập Test (Thấp hơn là tốt hơn)")
    axes[1].tick_params(axis="x", rotation=15)
    save_fig("09_so_sanh_mo_hinh.png")

    # 6. Chọn mô hình tốt nhất (theo R2_test cao nhất trong Giai đoạn 2)
    best_row = results_df.sort_values(by="R2_test", ascending=False).iloc[0]
    best_name = best_row["Model"].replace(" (Tuned)", "")
    best_model_pipeline = best_pipelines[best_name]

    y_pred_best = best_model_pipeline.predict(X_test)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred_best, alpha=0.4)
    lims = [min(y_test.min(), y_pred_best.min()), max(y_test.max(), y_pred_best.max())]
    plt.plot(lims, lims, "r--", label="Dự đoán hoàn hảo")
    plt.xlabel("Điểm thực tế")
    plt.ylabel("Điểm dự đoán")
    plt.title(f"Thực tế vs Dự đoán ({best_name})")
    plt.legend()
    save_fig("10_best_model_thuc_te_vs_du_doan.png")

    # Vẽ Feature Importance nếu mô hình hỗ trợ
    estimator = best_model_pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        feature_names = best_model_pipeline.named_steps["preprocessor"].get_feature_names_out()
        importances = pd.Series(estimator.feature_importances_, index=feature_names)
        top10 = importances.sort_values(ascending=False).head(10)
        plt.figure(figsize=(8, 5))
        top10.sort_values().plot(kind="barh")
        plt.title(f"Top 10 đặc trưng quan trọng nhất ({best_name})")
        save_fig("11_feature_importance.png")

    # 7. Đóng gói mô hình cuối cùng bằng joblib
    model_path = "models/best_model_phase2.pkl"
    joblib.dump(best_model_pipeline, model_path)
    print(f"\nĐã lưu Pipeline mô hình tốt nhất ({best_name}) tại: {model_path}")


if __name__ == "__main__":
    main()
