import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocess import load_and_split_data


def train_model():

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Data path
    data_path = os.path.join(BASE_DIR, "data", "synthetic_food_dataset_imbalanced.csv")

    X_train, X_test, y_train, y_test, le = load_and_split_data(data_path)

    # Save feature columns
    feature_columns = X_train.columns

    # Create model pipeline
    svm_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("model", SVC())
    ])

    # Train model
    svm_pipeline.fit(X_train, y_train)

    # Define models directory
    models_dir = os.path.join(BASE_DIR, "models")

    # Create models folder if not exists
    os.makedirs(models_dir, exist_ok=True)

    # Define save paths
    model_path = os.path.join(models_dir, "best_model_svm.pkl")
    encoder_path = os.path.join(models_dir, "label_encoder.pkl")
    feature_path = os.path.join(models_dir, "feature_columns.pkl")

    # Save files
    joblib.dump(svm_pipeline, model_path)
    joblib.dump(le, encoder_path)
    joblib.dump(feature_columns, feature_path)

    print("Model trained and saved successfully!")

if __name__ == "__main__":
        train_model()

