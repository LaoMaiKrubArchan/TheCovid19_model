# main_pipeline.py

import os
from pipeline.data_loader import load_data
from pipeline.preprocess import preprocess_data
from model.train import train_model
from model.evaluate import evaluate_model
from pipeline.utils import save_model


def main():
    print("🚀 Starting Pipeline...")

    # ====== Setup Base Path ======
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    data_path = os.path.join(
    BASE_DIR,
    "data",
    "staging",
    "staging_zone",
    "covid_combined.csv"
)
    model_path = os.path.join(BASE_DIR, "model", "model.pkl")


    # สร้างโฟลเดอร์ models ถ้ายังไม่มี
    # os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

    # ====== 1. Load Data ======
    data = load_data(data_path)
    print(f"✅ Data Loaded ({len(data)} records)")

    # ====== 2. Preprocess ======
    X_train, X_test, y_train, y_test = preprocess_data(data)
    print("✅ Data Preprocessed")

    # ====== 3. Train ======
    model = train_model(X_train, y_train)
    print("✅ Model Trained")

    # ====== 4. Evaluate ======
    score = evaluate_model(model, X_test, y_test)
    print(f"📊 Model Score: {score}")

    # ====== 5. Save Model ======
    save_model(model, model_path)
    print("💾 Model Saved")

    print("🎉 Pipeline Finished Successfully")


if __name__ == "__main__":
    main()
