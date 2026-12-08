# Dự án Machine Learning: Dự đoán Điểm thi Học sinh (`Exam_Score`)

Dự án xây dựng quy trình Machine Learning hoàn chỉnh từ khâu khám phá dữ liệu, làm sạch, xây dựng mô hình cơ sở (Giai đoạn 1) đến tối ưu hóa siêu tham số bằng `Pipeline` + `GridSearchCV` và đóng gói mô hình dự đoán thực tế (Giai đoạn 2).

---

## 1. Cấu trúc thư mục dự án

```text
assigment202/
├── data/
│   └── StudentPerformanceFactors.csv   # Tập dữ liệu gốc (6.607 dòng, 20 cột)
├── figures/                            # Các biểu đồ trực quan hóa (01 -> 11)
├── models/
│   ├── baseline_phase1.pkl             # Mô hình cơ sở Giai đoạn 1 (Linear Regression)
│   └── best_model_phase2.pkl           # Pipeline mô hình tốt nhất Giai đoạn 2 (Random Forest)
├── phase1_baseline.py                  # Code Giai đoạn 1: EDA, làm sạch, mô hình cơ sở
├── phase2_optimization.py              # Code Giai đoạn 2: Pipeline, GridSearchCV, so sánh & lưu model
├── model_run.py                        # Chương trình CLI cho người dùng nhập liệu và dự đoán
├── baseline_results.csv                # Kết quả đánh giá mô hình Giai đoạn 1
├── phase2_results.csv                  # Bảng tổng hợp so sánh Giai đoạn 1 & Giai đoạn 2
├── REPORT.md                           # Báo cáo kết quả chi tiết
├── requirements.txt                    # Danh sách thư viện cần thiết
└── README.md                           # Tài liệu giải thích toàn bộ dự án (file này)
```

---

## 2. Bài toán & Dữ liệu
- **Loại bài toán:** Hồi quy (Regression) — dự đoán biến mục tiêu `Exam_Score` (điểm thi).
- **Dữ liệu:** `StudentPerformanceFactors.csv` gồm 6.607 mẫu và 19 đặc trưng đầu vào:
  - **6 đặc trưng số:** `Hours_Studied`, `Attendance`, `Sleep_Hours`, `Previous_Scores`, `Tutoring_Sessions`, `Physical_Activity`.
  - **13 đặc trưng phân loại:** `Parental_Involvement`, `Access_to_Resources`, `Extracurricular_Activities`, `Motivation_Level`, `Internet_Access`, `Family_Income`, `Teacher_Quality`, `School_Type`, `Peer_Influence`, `Learning_Disabilities`, `Parental_Education_Level`, `Distance_from_Home`, `Gender`.

---

## 3. Quy trình thực hiện

### Giai đoạn 1: Chuẩn bị dữ liệu & Mô hình cơ sở (`phase1_baseline.py`)
  1. **Khám phá dữ liệu (EDA):**
     - Đọc dữ liệu: `pd.read_csv(DATA_PATH)`.
     - Kiểm tra kích thước, kiểu dữ liệu, thống kê, `NaN`, dòng trùng: `df.shape`, `df.info()`, `df.describe()`, `df.isna().sum()`, `df.duplicated().sum()`.
     - Trực quan hóa: `sns.histplot()`, `sns.heatmap()`, `sns.boxplot()` và lưu ảnh bằng hàm `save_fig(name)`.
  2. **Làm sạch dữ liệu:**
     - Xóa dòng trùng: `df.drop_duplicates()`.
     - Điền giá trị thiếu (`NaN`): `df[c].fillna(df[c].median())` (cột số) và `df[c].fillna(df[c].mode()[0])` (cột phân loại).
     - Xử lý ngoại lệ (outliers): gọi hàm `clip_iqr(df["Hours_Studied"])` và `df[TARGET].clip(upper=100)`.
  3. **Tiền xử lý:**
     - Mã hóa One-Hot: `pd.get_dummies(..., drop_first=True)`.
     - Chia tập Train/Test (80/20): `train_test_split(X, y, test_size=0.2, random_state=42)`.
     - Chuẩn hóa dữ liệu: `StandardScaler().fit_transform(X_train)` và `.transform(X_test)`.
  4. **Huấn luyện & Đánh giá:**
     - Huấn luyện & dự đoán: `LinearRegression().fit()` và `.predict()`.
     - Tính chỉ số: `mean_squared_error()`, `np.sqrt()`, `mean_absolute_error()`, `r2_score()`.
     - Xuất kết quả & lưu mô hình: `.to_csv("baseline_results.csv")` và `joblib.dump(..., "models/baseline_phase1.pkl")`.

### Giai đoạn 2: Tối ưu hóa & Đóng gói (`phase2_optimization.py`)
  1. **Làm sạch & chia tập dữ liệu (trong `main()`):**
     - Đọc & làm sạch đồng bộ Giai đoạn 1: `pd.read_csv()`, `.drop_duplicates()`, `clip_iqr()`, `.clip(upper=100)`.
     - Chia Train/Test trước khi tiền xử lý: `train_test_split(X, y, test_size=0.2, random_state=42)`.
  2. **Xây dựng Pipeline (trong `main()`):**
     - Pipeline cột số: `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])`.
     - Pipeline cột phân loại: `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))])`.
     - Gộp tiền xử lý: `ColumnTransformer(...)` và ghép với mô hình bằng `Pipeline([("preprocessor", preprocessor), ("model", estimator)])`.
  3. **Thử nghiệm & Tinh chỉnh siêu tham số (trong `main()`):**
     - Dùng `GridSearchCV(estimator=pipe, param_grid=..., cv=5, scoring="neg_mean_squared_error")` và `.fit(X_train, y_train)` cho 3 mô hình: `KNeighborsRegressor()`, `DecisionTreeRegressor()`, `RandomForestRegressor()`.
  4. **So sánh, Trực quan hóa & Đóng gói (trong `main()`):**
     - Đánh giá trên tập Test: `best_pipe.predict(X_test)` kết hợp `mean_squared_error()`, `mean_absolute_error()`, `r2_score()`.
     - Ghép bảng so sánh với Giai đoạn 1: `pd.concat()` và `.to_csv("phase2_results.csv")`.
     - Vẽ biểu đồ: `axes[0].bar()`, `axes[1].bar()`, `plt.scatter()`, `top10.plot(kind="barh")` và lưu bằng `save_fig(name)`.
     - Đóng gói mô hình tốt nhất: `joblib.dump(best_model_pipeline, "models/best_model_phase2.pkl")`.

### Ứng dụng thực tế (`model_run.py`)
- `input_number(prompt)`: Nhận và kiểm tra dữ liệu số từ bàn phím (trả về `np.nan` nếu người dùng nhấn **Enter** bỏ qua).
- `input_category(prompt)`: Nhận dữ liệu phân loại dạng chuỗi từ bàn phím (trả về `np.nan` nếu bỏ qua).
- `main()`: Nạp `models/best_model_phase2.pkl` bằng `joblib.load()`, thu thập 19 đặc trưng đầu vào qua `input_number()` và `input_category()`, gom thành `pd.DataFrame` và gọi `model.predict()` để in ra điểm thi dự đoán.

---

## 4. Kết quả tổng hợp

| Mô hình | MSE | RMSE | MAE | R² (Test) | R² (Train) |
|---|---:|---:|---:|---:|---:|
| **Linear Regression (cơ sở)** | **3.2615** | **1.8060** | **0.4549** | **0.7693** | 0.7182 |
| Random Forest (Tuned) | 4.7005 | 2.1681 | 1.1341 | 0.6675 | 0.8567 |
| KNN (Tuned) | 5.4603 | 2.3367 | 1.3591 | 0.6137 | 1.0000 |
| Decision Tree (Tuned) | 6.2860 | 2.5072 | 1.5924 | 0.5553 | 0.5396 |

> **Nhận xét:** `Random Forest (Tuned)` là mô hình tốt nhất trong nhóm nâng cao Giai đoạn 2, nhưng `Linear Regression` vẫn đạt `R² = 0.7693` cao nhất toàn dự án do mối quan hệ giữa các yếu tố học tập và điểm thi trong tập dữ liệu này mang tính tuyến tính rất mạnh.

---

## 5. Hướng dẫn chạy dự án

1. **Chạy Giai đoạn 1 (tùy chọn, đã có sẵn kết quả):**
   ```powershell
   python phase1_baseline.py
   ```
2. **Chạy Giai đoạn 2 (tối ưu hóa & đóng gói mô hình):**
   ```powershell
   python phase2_optimization.py
   ```
3. **Chạy dự đoán tương tác với người dùng:**
   ```powershell
   python model_run.py
   ```
