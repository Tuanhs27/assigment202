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

CAT_FIELDS = [
    ("Parental_Involvement", "Mức độ quan tâm của phụ huynh (Low / Medium / High)"),
    ("Access_to_Resources", "Khả năng tiếp cận tài nguyên học tập (Low / Medium / High)"),
    ("Extracurricular_Activities", "Tham gia hoạt động ngoại khóa (Yes / No)"),
    ("Motivation_Level", "Mức độ động lực (Low / Medium / High)"),
    ("Internet_Access", "Có kết nối Internet (Yes / No)"),
    ("Family_Income", "Thu nhập gia đình (Low / Medium / High)"),
    ("Teacher_Quality", "Chất lượng giáo viên (Low / Medium / High)"),
    ("School_Type", "Loại trường (Public / Private)"),
    ("Peer_Influence", "Ảnh hưởng từ bạn bè (Positive / Neutral / Negative)"),
    ("Learning_Disabilities", "Khó khăn trong học tập (Yes / No)"),
    ("Parental_Education_Level", "Trình độ học vấn phụ huynh (High School / College / Postgraduate)"),
    ("Distance_from_Home", "Khoảng cách từ nhà đến trường (Near / Moderate / Far)"),
    ("Gender", "Giới tính (Male / Female)"),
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


def input_category(prompt: str) -> object:
    raw = input(f"  {prompt} [Enter để bỏ qua]: ").strip()
    return raw if raw != "" else np.nan


def main() -> None:
    model = joblib.load(MODEL_PATH)

    print("=== DỰ ĐOÁN ĐIỂM THI (Exam_Score) ===")
    print("Nhập thông tin học sinh (có thể nhấn Enter để bỏ qua trường chưa biết):\n")

    user_data = {}
    for col, desc in NUM_FIELDS:
        user_data[col] = input_number(desc)

    for col, desc in CAT_FIELDS:
        user_data[col] = input_category(desc)

    df_input = pd.DataFrame([user_data])
    predicted_score = model.predict(df_input)[0]

    print(f"\n=> Điểm thi dự đoán (Exam_Score): {predicted_score:.2f}")


if __name__ == "__main__":
    main()
