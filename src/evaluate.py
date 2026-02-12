import os
import joblib
from sklearn.metrics import accuracy_score, classification_report

from preprocess import load_and_split_data


def evaluate_model():

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Paths
    data_path = os.path.join(BASE_DIR, "data", "synthetic_food_dataset_imbalanced.csv")
    models_dir = os.path.join(BASE_DIR, "models")

    model_path = os.path.join(models_dir, "best_model_svm.pkl")
    encoder_path = os.path.join(models_dir, "label_encoder.pkl")

    # Load data
    X_train, X_test, y_train, y_test, le = load_and_split_data(data_path)

    # Load saved model
    model = joblib.load(model_path)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)

    print("\nModel Evaluation Results")
    print("----------------------------")
    print("Accuracy:", accuracy)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_))


if __name__ == "__main__":
    evaluate_model()