import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import combinations

SLEEP_THRESHOLD = 6.5
AGGREGATE_FEATURES = ["Gender", "Occupation", "BMI Category"]


def plot_feature_relationships(df):
    numerical_features = [
        col for col in df.select_dtypes(include="number").columns
        if col not in ["Sleep Duration", "Person ID"]
    ]

    plot_df = df[numerical_features].copy()

    plot_df["Sleep Category"] = (
        df["Sleep Duration"] > SLEEP_THRESHOLD
    ).map({
        True: "Above threshold",
        False: "Below threshold"
    })

    sns.pairplot(
        plot_df,
        vars=numerical_features,
        hue="Sleep Category",
        palette={
            "Above threshold": "red",
            "Below threshold": "blue"
        },
        diag_kind="hist",
        corner=True
    )

    plt.suptitle("Feature Relationships by Sleep Duration", y=1.02)
    plt.show()


def plot_sleep_relationships(df):
    features = [
        col for col in df.columns
        if col not in ["Sleep Duration", "Person ID"]
    ]

    n_features = len(features)
    n_cols = 2
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(16, 5 * n_rows)
    )

    axes = axes.flatten()

    for ax, feature in zip(axes, features):

        if feature in AGGREGATE_FEATURES:
            sns.boxplot(
                data=df,
                x=feature,
                y="Sleep Duration",
                ax=ax
            )

            ax.tick_params(axis="x", rotation=30)

        else:
            sns.scatterplot(
                data=df,
                x=feature,
                y="Sleep Duration",
                ax=ax
            )

        ax.set_title(f"Sleep Duration vs {feature}")

    for ax in axes[n_features:]:
        fig.delaxes(ax)

    fig.suptitle("Sleep Duration vs All Features", fontsize=16)
    plt.tight_layout()
    plt.show()


from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def plot_pca(df):

    X = df.drop(
        columns=["Sleep Duration", "Person ID"],
        errors="ignore"
    )

    y = (df["Sleep Duration"] > SLEEP_THRESHOLD).map({
        True: "Above threshold",
        False: "Below threshold"
    })

    numerical_features = X.select_dtypes(include="number").columns
    categorical_features = X.select_dtypes(exclude="number").columns

    # Preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    X_processed = preprocessor.fit_transform(X)

    # PCA
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_processed)

    pca_df = pd.DataFrame(
        components,
        columns=["PC1", "PC2"]
    )

    pca_df["Sleep Duration"] = df["Sleep Duration"].values

    # Plot
    plt.figure(figsize=(10, 7))

    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Sleep Duration",
        palette="viridis",
        alpha=0.8,
        s=50
    )

    plt.colorbar(
        plt.cm.ScalarMappable(
            cmap="viridis",
            norm=plt.Normalize(
                pca_df["Sleep Duration"].min(),
                pca_df["Sleep Duration"].max()
            )
        ),
        ax=plt.gca(),
        label="Sleep Duration (hours)"
    )

    explained_variance = pca.explained_variance_ratio_

    plt.xlabel(f"PC1 ({explained_variance[0]:.1%} variance)")
    plt.ylabel(f"PC2 ({explained_variance[1]:.1%} variance)")

    plt.title("PCA - Sleep Duration Categories")
    plt.tight_layout()
    plt.show()

    print(f"PC1 explained variance: {explained_variance[0]:.2%}")
    print(f"PC2 explained variance: {explained_variance[1]:.2%}")
    print(f"Total explained variance: {sum(explained_variance):.2%}")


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

    print(df)

    plot_feature_relationships(df)
    plot_sleep_relationships(df)
    plot_pca(df)
