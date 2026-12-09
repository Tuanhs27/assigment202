import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # lưu ảnh ra file, không mở cửa sổ
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

RANDOM_STATE = 42
TARGET = "Exam_Score"
DATA_PATH = "data/StudentPerformanceFactors.csv"
Path("figures").mkdir(exist_ok=True)

def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}", dpi=150)
    plt.close()

df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)               # (6607, 20)
df.info()                               # kiểu dữ liệu, số giá trị non-null
print(df.describe().round(2).T)         # thống kê cột số
na = df.isna().sum()
print(na[na > 0])                       # chỉ in cột có NaN
print("Dòng trùng:", df.duplicated().sum())

num_cols = df.drop(columns=TARGET).select_dtypes(include="number").columns
cat_cols = df.select_dtypes(exclude="number").columns

plt.figure(figsize=(7, 4))
sns.histplot(df[TARGET], bins=30, kde=True)
plt.title("Phân phối điểm thi")
save_fig("01_phan_phoi_diem.png")

plt.figure(figsize=(8, 6))
sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm")
save_fig("02_heatmap_tuong_quan.png")

fig, axes = plt.subplots(1, 7, figsize=(21, 4))
for ax, c in zip(axes, list(num_cols) + [TARGET]):
    sns.boxplot(y=df[c], ax=ax); ax.set_title(c, fontsize=9)
save_fig("03_boxplot_truoc.png")

df = df.drop_duplicates().copy()

# --- NaN ---
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])
print("NaN còn lại:", int(df.isna().sum().sum()))     # 0

# --- Outlier ---
def clip_iqr(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return s.clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

df["Hours_Studied"] = clip_iqr(df["Hours_Studied"])    # 43 giá trị -> [4, 36]
# Tutoring_Sessions: giữ nguyên, 4-8 buổi là hợp lý
df[TARGET] = df[TARGET].clip(upper=100)                # 1 giá trị 101 -> 100

df_enc = pd.get_dummies(df, columns=list(cat_cols), drop_first=True, dtype=int)
X = df_enc.drop(columns=TARGET)
y = df_enc[TARGET]
print(X.shape)                                         # (6607, 27)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)
print(len(X_train), len(X_test))                       # 5285, 1322

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

lr = LinearRegression()
lr.fit(X_train_s, y_train)
y_pred_train = lr.predict(X_train_s)
y_pred = lr.predict(X_test_s)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)
r2_train = r2_score(y_train, y_pred_train)

# 1. Thực tế vs dự đoán

plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.4)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, "r--", label="Dự đoán hoàn hảo")
plt.xlabel("Điểm thực tế"); plt.ylabel("Điểm dự đoán"); plt.legend()
save_fig("05_thuc_te_vs_du_doan.png")

# 2. Phân phối sai số
residuals = y_test - y_pred
plt.figure(figsize=(7, 4))
sns.histplot(residuals, bins=40, kde=True)
plt.axvline(0, color="r", linestyle="--")
save_fig("06_residuals.png")

# 3. Sai số theo giá trị dự đoán
plt.figure(figsize=(7, 4))
plt.scatter(y_pred, residuals, alpha=0.4)
plt.axhline(0, color="r", linestyle="--")
save_fig("07_residuals_vs_pred.png")

# 4. Hệ số hồi quy (đã scale nên so sánh được)
coef = pd.Series(lr.coef_, index=X.columns)
top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(10)
plt.figure(figsize=(8, 5))
top.sort_values().plot(kind="barh")
save_fig("08_he_so_hoi_quy.png")

# Lưu để Giai đoạn 2 so sánh
pd.DataFrame([{"Model": "Linear Regression (cơ sở)", "MSE": mse,
               "RMSE": rmse, "MAE": mae, "R2": r2}]).to_csv("baseline_results.csv", index=False)

pd.DataFrame([{"Model": "Linear Regression (cơ sở)", "MSE": mse, "RMSE": rmse,
               "MAE": mae, "R2_test": r2, "R2_train": r2_train}]).round(4).to_csv(
    "baseline_results.csv", index=False)

import joblib
os.makedirs("models", exist_ok=True)
joblib.dump({"model": lr, "scaler": scaler, "columns": list(X.columns)},
            "models/baseline_phase1.pkl")