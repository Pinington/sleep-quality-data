import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

GOOD_SLEEP_THRESHOLD = 6.0


def main():

    df = pd.read_csv("data/health_lifestyle.csv")

    # Merge equivalent BMI categories
    df["BMI Category"] = df["BMI Category"].replace({
        "Normal Weight": "Normal"
    })

    # Encode BMI categories
    df["BMI Category"] = df["BMI Category"].map({
        "Normal": 1,
        "Overweight": 2,
        "Obese": 3
    })

    # Separate blood pressure into systolic and diastolic
    df[["Systolic BP", "Diastolic BP"]] = (
        df["Blood Pressure"]
        .str.split("/", expand=True)
        .astype(int)
    )

    df = df.drop(columns=["Blood Pressure"])


    # 1 = Good sleep 
    # 0 = Bad sleep 
    y = (df["Sleep Duration"] >= GOOD_SLEEP_THRESHOLD).astype(int)

    # Remove irrelevant columns
    X = df.drop(columns=[
        "Sleep Duration",
        "Person ID",
        "Gender"
    ])

    numerical_features = [
        "Age",
        "Quality of Sleep",
        "Physical Activity Level",
        "Stress Level",
        "BMI Category",
        "Systolic BP",
        "Diastolic BP"
    ]

    categorical_features = ["Occupation"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


    # Standard preprocessing for KNN and Logistic Regression
    preprocessor = ColumnTransformer([
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ])

    # Polynomial preprocessing for Logistic Regression
    polynomial_preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(
                    degree=2,
                    include_bias=False
                )),
                ("poly_scaler", StandardScaler())
            ]),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ])

    # Trees do not require feature scaling
    tree_preprocessor = ColumnTransformer([
        (
            "num",
            "passthrough",
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ])


    models = {
        "KNN": Pipeline([
            ("preprocessor", preprocessor),
            ("model", KNeighborsClassifier(
                n_neighbors=5,
                metric="euclidean"
            ))
        ]),

        "Polynomial Logistic Regression": Pipeline([
            ("preprocessor", polynomial_preprocessor),
            ("model", LogisticRegression(
                max_iter=2000
            ))
        ]),

        "Decision Tree (Entropy)": Pipeline([
            ("preprocessor", tree_preprocessor),
            ("model", DecisionTreeClassifier(
                criterion="entropy",
                max_depth=5,
                random_state=42
            ))
        ])
    }

    results = []

    for name, model in models.items():

        # Train
        model.fit(X_train, y_train)

        # Predict
        predictions = model.predict(X_test)

        # Metrics
        accuracy = accuracy_score(y_test, predictions)
        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced_accuracy
        })

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        print(f"Accuracy:          {accuracy:.4f}")
        print(f"Balanced Accuracy: {balanced_accuracy:.4f}")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            target_names=["Bad Sleep", "Good Sleep"],
            zero_division=0
        ))

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df
        .sort_values(by="Balanced Accuracy", ascending=False)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
