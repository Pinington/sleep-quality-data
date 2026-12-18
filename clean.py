from sklearn.model_selection import train_test_split
import pandas as pd

if __name__ == "__main__":
    df = pd.read_csv("data/health_lifestyle.csv")

    X, y = df.drop(columns=["Sleep Duration", "Person ID"]), df["Sleep Duration"]

    X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42
        )