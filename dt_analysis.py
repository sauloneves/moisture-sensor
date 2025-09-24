import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneOut
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import mannwhitneyu

# --- Load and preprocess dataset ---
data = pd.read_csv("sem_comp.csv")
cols_to_convert = ["Densidade (g/cm3)", "Condutividade (uS/cm)", "Permissividade", "Umidade (%)"]
for col in cols_to_convert:
    data[col] = data[col].str.replace(",", ".").astype(float)

# --- Dataset split ---
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# --- Model definition ---
model = DecisionTreeRegressor(random_state=0)

loo = LeaveOneOut()
all_predictions = []
mse_values, mae_values, residuals = [], [], []
all_y_test, all_y_pred = [], []

# --- LOOCV evaluation ---
for train_index, test_index in loo.split(X):
    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    all_y_test.append(y_test[0])
    all_y_pred.append(y_pred[0])

    all_predictions.append({
        "Model": "Decision Tree",
        "True Value": y_test[0],
        "Predicted Value": y_pred[0]
    })

    mse_values.append(mean_squared_error([y_test[0]], [y_pred[0]]))
    mae_values.append(mean_absolute_error([y_test[0]], [y_pred[0]]))
    residuals.append(y_test[0] - y_pred[0])

# --- Aggregate results ---
residual_mean = np.mean(residuals)
residual_std = np.std(residuals)
uncertainty = 2 * residual_std
mse_mean = np.mean(mse_values)
mae_mean = np.mean(mae_values)
correlation = np.corrcoef(all_y_test, all_y_pred)[0, 1]

model_results = {
    "Model": "Decision Tree",
    "Residual Mean": residual_mean,
    "Residual Std": residual_std,
    "Uncertainty": uncertainty,
    "MSE": mse_mean,
    "MAE": mae_mean,
    "Correlation": correlation
}

# --- Save predictions ---
predictions_df = pd.DataFrame(all_predictions)
predictions_df["Residual"] = predictions_df["True Value"] - predictions_df["Predicted Value"]
predictions_df.to_csv("model_predictions_noComp.csv", index=False)

# --- Summary metrics ---
metrics_df = pd.DataFrame([model_results])
print("\nPerformance Metrics:")
print(metrics_df)

# --- Mann–Whitney U Test: compare Decision Tree from two experiments ---
dt1 = pd.read_csv("model_predictions_less.csv")
dt2 = pd.read_csv("model_predictions_noComp.csv")

df_decision_tree1 = dt1[dt1["Model"] == "Decision Tree"]
df_decision_tree2 = dt2[dt2["Model"] == "Decision Tree"]

mae1 = abs(df_decision_tree1["True Value"] - df_decision_tree1["Predicted Value"]).tolist()
mae2 = abs(df_decision_tree2["True Value"] - df_decision_tree2["Predicted Value"]).tolist()

u_stat, p_value = mannwhitneyu(mae1, mae2, alternative="two-sided")

print("\nMann-Whitney U Test Results:")
print(f"U-statistic = {u_stat}, p-value = {p_value}")

if p_value < 0.05:
    print("There is a statistically significant difference between the two groups.")
else:
    print("No statistically significant difference between the two groups.")

