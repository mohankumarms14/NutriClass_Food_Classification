import os
import joblib
import pandas as pd


def load_model():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(BASE_DIR, "models")

    model_path = os.path.join(models_dir, "best_model_svm.pkl")
    encoder_path = os.path.join(models_dir, "label_encoder.pkl")
    feature_columns = joblib.load(os.path.join(models_dir, "feature_columns.pkl"))

    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)

    return model, label_encoder, feature_columns


def get_user_input():
    print("\nEnter nutritional values:")

    data = {
        "Calories": float(input("Calories: ")),
        "Protein": float(input("Protein: ")),
        "Fat": float(input("Fat: ")),
        "Carbs": float(input("Carbs: ")),
        "Sugar": float(input("Sugar: ")),
        "Fiber": float(input("Fiber: ")),
        "Sodium": float(input("Sodium: ")),
        "Cholesterol": float(input("Cholesterol: ")),
        "Glycemic_Index": float(input("Glycemic Index: ")),
        "Water_Content": float(input("Water Content: ")),
        "Serving_Size": float(input("Serving Size: ")),
        "Meal_Type": input("Meal Type (Breakfast/Lunch/Dinner/Snack): "),
        "Preparation_Method": input("Preparation Method (Baked/Fried/Raw/etc): "),
        "Is_Vegan": input("Is Vegan (Yes/No): "),
        "Is_Gluten_Free": input("Is Gluten Free (Yes/No): ")
    }

    return pd.DataFrame([data])


def preprocess_input(df, feature_columns):
    df = pd.get_dummies(df, drop_first=True)

    # Add missing columns
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    # Ensure correct column order
    df = df[feature_columns]

    return df


def predict_food():
    model, label_encoder, feature_columns = load_model()

    user_df = get_user_input()

    # Preprocess and align columns
    user_df = preprocess_input(user_df, feature_columns)

    prediction = model.predict(user_df)
    food_name = label_encoder.inverse_transform(prediction)

    print("\nPredicted Food:", food_name[0])


if __name__ == "__main__":
    predict_food()