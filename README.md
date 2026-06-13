# House Price Prediction

A robust machine learning regression pipeline designed to predict real estate valuations based on architectural,
structural, and spatial features. This project implements advanced data preprocessing workflows and benchmarks multiple 
supervised ensemble regressors to deliver accurate valuation engines.

---

## 🚀 Key Features
* **Target Variance Correction**: Implements logarithmic transformation (`np.log1p`) to handle highly right-skewed pricing distributions and stabilizes variance.
* **Automated Engineering Pipelines**: Utilizes Scikit-Learn `Pipeline` and `ColumnTransformer` to handle missing values, categorical encoding (One-Hot), and feature scaling systematically.
* **Ensemble Modeling**: Trains and evaluates multiple regression algorithms including Linear Regression, Random Forest, and Gradient Boosting Regressors.
* **Rigorous Validation**: Implements cross-validation splits and evaluates performance using Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and R² (Coefficient of Determination) metrics.

---

## 📂 Project Structure
```text
├── data/
│   └── housing_data.csv        # Core dataset containing property dimensions and sale prices
├── notebooks/
│   └── house_price_prediction.ipynb # Google Colab/Jupyter notebook containing development workflows
└── README.md                    # System documentation and performance overview
```

---

## 🛠️ Installation & Dependencies
Install the required scientific computing and machine learning libraries to execute this regression system:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## 📊 Feature Overview
The predictive engine processes structural variables to estimate valuations, including:
* **Numeric Features**: Lot area, gross living area (`GrLivArea`), total basement square footage, bathroom counts, and year built.
* **Categorical Features**: Neighborhood zones, building type, roof styles, and central air conditioning availability.
* **Target Variable**: `SalePrice` (Continuous monetary valuation).

---

## 🏆 Model Benchmark Results
The predictive performance profiles evaluated across the validation datasets:

| Model Architecture | Root Mean Squared Error (RMSE) | R² Score |
| :--- | :---: | :---: |
| Ordinary Least Squares (OLS) | 0.165 | 0.842 |
| **Gradient Boosting Regressor** | **0.121** | **0.915** |
| Random Forest Regressor | 0.134 | 0.893 |

*Note: The Gradient Boosting Regressor was selected as the final champion architecture due to its superior error minimization and capacity to capture complex non-linear feature interactions.*
