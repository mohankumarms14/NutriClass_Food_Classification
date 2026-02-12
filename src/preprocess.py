import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_and_split_data(filepath):
    # Load data
    df = pd.read_csv(filepath)

    # Define target
    y = df["Food_Name"]

    # Define features
    X = df.drop("Food_Name", axis=1)

    # One-hot encode categorical features
    X = pd.get_dummies(X, drop_first=True)

    # Encode target labels
    le = LabelEncoder()
    y = le.fit_transform(y)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, le