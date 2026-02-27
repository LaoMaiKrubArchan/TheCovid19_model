from sklearn.model_selection import train_test_split
import numpy as np

def preprocess_data(df):

    # เลือกเฉพาะตัวเลข
    df = df.select_dtypes(include="number")

    # ลบ infinity ก่อน
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # เติมค่า NaN ด้วย 0
    df.fillna(0, inplace=True)

    # กำหนด target
    y = df["Confirmed"]

    # Feature
    X = df.drop("Confirmed", axis=1)

    # แบ่ง train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test
