# 🍽️ NutriClass: Food Classification Using Nutritional Data

## 📌 Project Overview

NutriClass is a machine learning project that classifies food items based on their nutritional attributes.  
Using features such as calories, protein, carbohydrates, fat, sugar, and more, the system predicts the **Food Name** using supervised learning algorithms.

This project demonstrates end-to-end machine learning development including:

- Data preprocessing
- Feature engineering
- Model training and comparison
- Model evaluation
- Model deployment via script-based prediction

---

## 📊 Dataset Features

The dataset includes the following features:

- Calories
- Protein
- Fat
- Carbs
- Sugar
- Fiber
- Sodium
- Cholesterol
- Glycemic Index
- Water Content
- Serving Size
- Meal Type
- Preparation Method
- Is Vegan
- Is Gluten Free

Target Variable:
- **Food_Name (10 classes)**

---

## 🤖 Models Evaluated

The following models were trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Gradient Boosting

### 🏆 Best Model:
**Support Vector Machine (SVM)**  
Accuracy: ~99%

---

## 🏗️ Project Structure

NutriClass_Food_Classification/
│
├── data/
│ └── synthetic_food_dataset_imbalanced.csv
│
├── models/
│ ├── best_model_svm.pkl
│ ├── label_encoder.pkl
│ └── feature_columns.pkl
│
├── note_books/
│ └── food_nutrition.ipynb
│
├── src/
│ ├── preprocess.py
│ ├── train.py
│ ├── evaluate.py
│ └── predict.py
│
├── requirements.txt
└── README.md


---


---

## 📈 Results

All models achieved high accuracy (>98%), demonstrating strong separability among food classes based on nutritional features.

SVM achieved the highest performance (~99% accuracy).

---

## 🎯 Key Learnings

- Proper problem formulation is critical in ML.
- Feature scaling improves model convergence.
- Tree-based and margin-based classifiers perform well on structured data.
- Saving feature columns prevents prediction-time mismatches.
- Modular code structure improves reproducibility and maintainability.

---

## 👨‍💻 Author

Mohan Kumar  
Machine Learning Project – Food Classification System

---

