from sklearn.model_selection import train_test_split
import pandas as pd

if __name__ == "__main__":
    df = pd.read_csv("data/health_lifestyle.csv")

    # Merge normal and normal weight into one BMI category
    df["BMI Category"] = df["BMI Category"].replace({
        "Normal Weight": "Normal"
    })

    # Separate Systolic and Disastolic blood pressure into two features
    df[["Systolic BP", "Diastolic BP"]] = (
        df["Blood Pressure"]
        .str.split("/", expand=True)
        .astype(int)
    )

    df = df.drop(columns=["Blood Pressure"])

    X, y = df.drop(columns=["Sleep Duration", "Person ID"]), df["Sleep Duration"]

    X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )