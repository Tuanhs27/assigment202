import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "models/best_model_phase2.pkl"

NUM_FIELDS = [
    ("Hours_Studied", "Số giờ học mỗi tuần (VD: 20)"),
    ("Attendance", "Tỷ lệ chuyên cần % (VD: 85)"),
    ("Sleep_Hours", "Số giờ ngủ mỗi ngày (VD: 7)"),
    ("Previous_Scores", "Điểm kỳ trước (VD: 75)"),
    ("Tutoring_Sessions", "Số buổi học thêm/tháng (VD: 2)"),
    ("Physical_Activity", "Số giờ hoạt động thể chất/tuần (VD: 3)"),
]

# Bổ sung danh sách giá trị hợp lệ (valid_options) để kiểm tra đầu vào
CAT_FIELDS = [
    ("Parental_Involvement", "Mức độ quan tâm của phụ huynh", ["Low", "Medium", "High"]),
    ("Access_to_Resources", "Khả năng tiếp cận tài nguyên học tập", ["Low", "Medium", "High"]),
    ("Extracurricular_Activities", "Tham gia hoạt động ngoại khóa", ["Yes", "No"]),
    ("Motivation_Level", "Mức độ động lực", ["Low", "Medium", "High"]),
    ("Internet_Access", "Có kết nối Internet", ["Yes", "No"]),
    ("Family_Income", "Thu nhập gia đình", ["Low", "Medium", "High"]),
    ("Teacher_Quality", "Chất lượng giáo viên", ["Low", "Medium", "High"]),
    ("School_Type", "Loại trường", ["Public", "Private"]),
    ("Peer_Influence", "Ảnh hưởng từ bạn bè", ["Positive", "Neutral", "Negative"]),
    ("Learning_Disabilities", "Khó khăn trong học tập", ["Yes", "No"]),
    ("Parental_Education_Level", "Trình độ học vấn phụ huynh", ["High School", "College", "Postgraduate"]),
    ("Distance_from_Home", "Khoảng cách từ nhà đến trường", ["Near", "Moderate", "Far"]),
    ("Gender", "Giới tính", ["Male", "Female"]),
]


def input_number(prompt: str) -> float:
    while True:
        raw = input(f"  {prompt} [Enter để bỏ qua]: ").strip()
        if raw == "":
            return np.nan
        try:
            return float(raw)
        except ValueError:
            print("    -> Vui lòng nhập một số hợp lệ hoặc nhấn Enter để bỏ qua.")


def input_category(prompt: str, valid_options: list[str]) -> object:
    options_str = " / ".join(valid_options)
    valid_map = {opt.lower(): opt for opt in valid_options}

    while True:
        raw = input(f"  {prompt} ({options_str}) [Enter để bỏ qua]: ").strip()
        if raw == "":
            return np.nan
        key = raw.lower()
        if key in valid_map:
            return valid_map[key]  # Tự động chuẩn hóa về đúng định dạng gốc (VD: "medium" -> "Medium")
        print(f"    -> Giá trị không hợp lệ. Vui lòng chọn trong: {options_str}")


def main() -> None:
    model = joblib.load(MODEL_PATH)

    print("=== DỰ ĐOÁN ĐIỂM THI (Exam_Score) ===")
    print("Nhập thông tin học sinh (có thể nhấn Enter để bỏ qua trường chưa biết):\n")

    user_data = {}
    for col, desc in NUM_FIELDS:
        user_data[col] = input_number(desc)

    for col, desc, options in CAT_FIELDS:
        user_data[col] = input_category(desc, options)

    df_input = pd.DataFrame([user_data])

    # Ép kiểu cột phân loại về object để SimpleImputer xử lý NaN chính xác, không báo cảnh báo
    cat_cols = [col for col, _, _ in CAT_FIELDS]
    df_input[cat_cols] = df_input[cat_cols].astype(object)

    raw_pred = model.predict(df_input)[0]
    predicted_score = float(np.clip(raw_pred, 0, 100))

    print(f"\n=> Điểm thi dự đoán (Exam_Score): {predicted_score:.2f}")


if __name__ == "__main__":
    main()