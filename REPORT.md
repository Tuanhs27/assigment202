# Báo cáo Dự án Machine Learning Hoàn chỉnh

**Bài toán:** Dự đoán điểm thi (`Exam_Score`) của học sinh — Bài toán Hồi quy (Regression)  
**Tập dữ liệu:** `data/StudentPerformanceFactors.csv` (6.607 dòng, 20 cột)

---

## 1. Tóm tắt Giai đoạn 1 (Chuẩn bị dữ liệu & Mô hình cơ sở)
- **Khám phá & Làm sạch:** Xử lý giá trị khuyết thiếu (median cho cột số, mode cho cột phân loại), loại bỏ trùng lặp, xử lý ngoại lệ bằng IQR (`Hours_Studied`) và giới hạn điểm tối đa 100 (`Exam_Score`).
- **Tiền xử lý:** Mã hóa One-Hot (`drop_first=True`), chuẩn hóa `StandardScaler`, chia tập Train (80% - 5.285 mẫu) và Test (20% - 1.322 mẫu) với `random_state=42`.
- **Mô hình cơ sở (`Linear Regression`):** Đạt `MSE = 3.2615`, `RMSE = 1.8060`, `MAE = 0.4549`, `R²_test = 0.7693`.

---

## 2. Giai đoạn 2: Tối ưu hóa & Hoàn thiện dự án

### 2.1. Pipeline & Tiền xử lý
Toàn bộ quy trình tiền xử lý và huấn luyện được đóng gói trong `sklearn.pipeline.Pipeline` kết hợp `ColumnTransformer` (`phase2_optimization.py`):
- **Đặc trưng số:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Đặc trưng phân loại:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(drop="first", handle_unknown="ignore")`

### 2.2. Thử nghiệm mô hình nâng cao & Tối ưu siêu tham số (`GridSearchCV`, `cv=5`)
Ba mô hình nâng cao được thử nghiệm và tinh chỉnh siêu tham số bằng `GridSearchCV` (5-fold Cross-Validation, tối ưu `neg_mean_squared_error`):

| Mô hình | Siêu tham số tối ưu | CV RMSE |
|---|---|---|
| **KNN (Tuned)** | `n_neighbors=15`, `p=2`, `weights='distance'` | 2.6114 |
| **Decision Tree (Tuned)** | `max_depth=5`, `min_samples_leaf=5`, `min_samples_split=2` | 2.8037 |
| **Random Forest (Tuned)** | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=2`, `min_samples_split=5` | 2.4531 |

### 2.3. So sánh kết quả trên tập Test

| Mô hình | MSE | RMSE | MAE | R² (Test) | R² (Train) |
|---|---:|---:|---:|---:|---:|
| **Linear Regression (cơ sở)** | **3.2615** | **1.8060** | **0.4549** | **0.7693** | 0.7182 |
| Random Forest (Tuned) | 4.7005 | 2.1681 | 1.1341 | 0.6675 | 0.8567 |
| KNN (Tuned) | 5.4603 | 2.3367 | 1.3591 | 0.6137 | 1.0000 |
| Decision Tree (Tuned) | 6.2860 | 2.5072 | 1.5924 | 0.5553 | 0.5396 |

**Nhận xét:**
- Trong nhóm mô hình nâng cao, **Random Forest (Tuned)** cho kết quả tốt nhất (`R²_test = 0.6675`, `RMSE = 2.1681`), vượt trội so với KNN và Decision Tree.
- **KNN (Tuned)** có `R²_train = 1.0000` nhưng `R²_test = 0.6137` do sử dụng `weights='distance'` dẫn đến hiện tượng overfitting trên tập huấn luyện.
- **Linear Regression** ở Giai đoạn 1 vẫn là mô hình đạt hiệu suất cao nhất (`R²_test = 0.7693`), chứng tỏ mối quan hệ giữa các yếu tố học tập và điểm thi trong tập dữ liệu này mang tính **tuyến tính rất mạnh**; các mô hình phi tuyến/dựa trên cây khó nội suy mượt bằng hồi quy tuyến tính.

---

## 3. Sản phẩm bàn giao
- Mã nguồn Giai đoạn 1: `phase1_baseline.py`
- Mã nguồn Giai đoạn 2 (Pipeline + GridSearchCV + Đóng gói): `phase2_optimization.py`
- Bảng kết quả so sánh: `phase2_results.csv`
- Mô hình Pipeline đóng gói bằng `joblib`: `models/best_model_phase2.pkl` (Random Forest Pipeline) và `models/baseline_phase1.pkl`
- Biểu đồ trực quan hóa:
  - `figures/09_so_sanh_mo_hinh.png`: So sánh R² và RMSE giữa các mô hình
  - `figures/10_best_model_thuc_te_vs_du_doan.png`: Điểm thực tế vs Dự đoán (Random Forest)
  - `figures/11_feature_importance.png`: Top 10 đặc trưng quan trọng nhất
