# 🎓 Student Query Classification System

## 1. Project Overview

The **Student Query Classification System** is an AI-powered application that automatically classifies university-related student queries into predefined categories using Machine Learning and Natural Language Processing (NLP).

The project uses TF-IDF for text feature extraction and compares Logistic Regression and Linear SVM models to identify the best-performing classifier.

A Streamlit-based web interface allows students to enter their queries and receive a predicted category along with a confidence score.

## 2. Features

- Student query input through a simple web interface.
- Student name input.
- Automatic query category prediction.
- Confidence score display.
- Comparison of Logistic Regression and Linear SVM.
- 5-fold cross-validation using Macro F1-score.
- Model evaluation using Accuracy, Macro F1-score, and Confusion Matrix.
- Interactive Streamlit interface.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Dataset handling |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification |
| Linear SVM | Classification |
| Streamlit | Web application interface |
| Pickle | Saving the trained model |
| NumPy | Numerical operations |

## 4. System Architecture Diagram

The following diagram illustrates how the frontend, trained model, and dataset interact.

```mermaid
flowchart TD
    A[Student] --> B[Streamlit UI]
    B --> C[Enter Student Query]
    C --> D[app.py]
    D --> E[Load model1.pkl]
    E --> F[TF-IDF Vectorization]
    F --> G[Trained Classification Model]
    G --> H[Predict Category]
    H --> I[Calculate Confidence Score]
    I --> J[Display Results]
    J --> K[Student]
    
    L[university_dataset.csv] --> M[main.py]
    M --> N[Model Training]
    N --> O[Logistic Regression]
    N --> P[Linear SVM]
    O --> Q[Model Evaluation]
    P --> Q
    Q --> R[Select Best Model]
    R --> S[Save model1.pkl]
    S --> E
```

## 5. Machine Learning Workflow Diagram

```mermaid
flowchart TD
    A[Start] --> B[Load Dataset]
    B --> C[Extract Text and Category]
    C --> D[Train Test Split 80:20]
    D --> E[TF-IDF Feature Extraction]
    E --> F[Train Logistic Regression]
    E --> G[Train Linear SVM]
    F --> H[5-Fold Cross Validation]
    G --> H
    H --> I[Compare Macro F1 Scores]
    I --> J[Select Best Model]
    J --> K[Train Best Model]
    K --> L[Evaluate on Test Data]
    L --> M[Save Model as model1.pkl]
    M --> N[Deploy Using Streamlit]
    N --> O[Predict Student Query Category]
    O --> P[Display Category and Confidence]
```

## 6. Project Structure

```text
Student-Query-Classification/
│
├── app.py
├── main.py
├── university_dataset.csv
├── model1.pkl
├── README.md
└── requirements.txt
```

- `app.py` – Streamlit frontend application.
- `main.py` – Machine learning model training and evaluation.
- `university_dataset.csv` – Dataset containing student queries and categories.
- `model1.pkl` – Saved trained classification pipeline.
- `README.md` – Project documentation.
- `requirements.txt` – Required Python libraries.

## 7. Dataset Description

The dataset used for training is `university_dataset.csv`.

| Column | Description |
|---|---|
| `text` | Student's university-related query |
| `category` | Category assigned to the student query |

The `text` column is used as the input feature, while `category` is used as the prediction target.

## 8. Machine Learning Workflow

1. Load the university student query dataset.
2. Extract the `text` column as input features.
3. Extract the `category` column as target labels.
4. Split the dataset into training and testing sets (80:20).
5. Apply TF-IDF vectorization to convert text into numerical features.
6. Train Logistic Regression and Linear SVM models.
7. Perform 5-fold cross-validation using Macro F1-score.
8. Select the model with the highest average cross-validation Macro F1-score.
9. Evaluate the selected model on the test dataset.
10. Save the trained model as `model1.pkl`.
11. Load the saved model into the Streamlit application.

## 9. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd Student-Query-Classification
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Train the Model

```bash
python app.py
```

This trains and evaluates the classification models and saves the best-performing model as `model1.pkl`.

### Step 4: Run the Streamlit Application

```bash
streamlit run streamlit.py
```

The application will open in your browser.

## 10. Requirements

Create a `requirements.txt` file:

```text
streamlit
pandas
scikit-learn
matplotlib
numpy
```

## 11. Model Evaluation

The project evaluates the selected model using:

- **Accuracy:** Measures the overall percentage of correctly classified queries.
- **Macro F1-score:** Calculates the average F1-score across all categories.
- **Confusion Matrix:** Shows correct and incorrect classifications for each category.
- **Cross-validation:** Uses 5-fold cross-validation to compare model performance.

The model with the highest average cross-validation Macro F1-score is selected for final training.

## 12. Application Output

When a student enters a query and clicks the Predict Category button, the application displays:

1. Predicted query category.
2. Confidence score.
3. Student name.
4. Original student query.
5. Prediction summary.

**Example Input:**

"I am unable to access my university portal."

**Example Output:**

- Predicted Category: Determined by the trained model.
- Confidence Score: Generated by the application.

**Note:** Logistic Regression provides probability estimates through `predict_proba()`. Linear SVM does not directly provide calibrated probabilities, so its displayed confidence-like score should not be interpreted as a true probability.

## 13. Future Enhancements

- Add student ID and ticket tracking.
- Implement priority prediction (Low, Medium, High).
- Store submitted queries in a database.
- Add an administrator dashboard.
- Provide automated responses to frequently asked questions.
- Improve model performance using additional training data.

## 14. Conclusion

The Student Query Classification System demonstrates how Machine Learning and Natural Language Processing can automate the classification of university-related student queries.

By combining TF-IDF, classification algorithms, and Streamlit, the project provides a simple and interactive interface for identifying the appropriate category of student support requests.