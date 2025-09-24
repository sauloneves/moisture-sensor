import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import f_oneway, ttest_ind

# Load dataset
df2 = pd.read_csv("moisture.csv")

# Define dataset
X = df2.iloc[:, :-1].values
y = df2.iloc[:, -1].values

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=0),
    "Random Forest 5": RandomForestRegressor(n_estimators=5, random_state=0),
    "Random Forest 10": RandomForestRegressor(n_estimators=10, random_state=0),
    "Random Forest 15": RandomForestRegressor(n_estimators=15, random_state=0),
}

# Leave-One-Out Cross-Validation
loo = LeaveOneOut()
all_predictions = []

for model_name, model in models.items():
    for train_index, test_index in loo.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        all_predictions.append({
            "Model": model_name,
            "True Value": y_test[0],
            "Predicted Value": y_pred[0],
            "MAE": abs(y_test[0] - y_pred[0])
        })

# Save predictions
predictions_df = pd.DataFrame(all_predictions)
predictions_df.to_csv("model_predictions_less.csv", index=False)

# Group predictions (every 5 iterations)
grouped_means = predictions_df[["True Value", "Predicted Value"]].groupby(predictions_df.index // 5).mean()
grouped_means["Model"] = predictions_df["Model"][::5].reset_index(drop=True)
grouped_means = grouped_means[["Model", "True Value", "Predicted Value"]]
grouped_means["Residual"] = grouped_means["True Value"] - grouped_means["Predicted Value"]

# Compute metrics per model
results = []
for model in grouped_means["Model"].unique():
    model_data = grouped_means[grouped_means["Model"] == model]
    residuals = model_data["Residual"]
    results.append({
        "Model": model,
        "Residual Mean": residuals.mean(),
        "Residual Std": residuals.std(),
        "Uncertainty": 2 * residuals.std(),
        "MSE": mean_squared_error(model_data["True Value"], model_data["Predicted Value"]),
        "MAE": mean_absolute_error(model_data["True Value"], model_data["Predicted Value"]),
        "R2": r2_score(model_data["True Value"], model_data["Predicted Value"]),
    })

metrics_df = pd.DataFrame(results)
print("\nPerformance Metrics:")
print(metrics_df)

# --- Statistical Testing ---

# Group MAE values by model (per-sample errors)
mae_grouped = predictions_df.groupby("Model")["MAE"]

# Extract MAE values for each model
mae_values_by_model = [mae_grouped.get_group(model) for model in mae_grouped.groups.keys()]
model_names = list(mae_grouped.groups.keys())

# Perform ANOVA
anova_result_mae = f_oneway(*mae_values_by_model)
print("\nANOVA Result (MAE):", anova_result_mae)

# Pairwise t-tests
pairwise_mae_results = []
for i, model1 in enumerate(model_names):
    for j, model2 in enumerate(model_names):
        if i < j:
            t_stat, p_value = ttest_ind(
                mae_grouped.get_group(model1),
                mae_grouped.get_group(model2)
            )
            pairwise_mae_results.append({
                "Model 1": model1,
                "Model 2": model2,
                "T-Statistic": t_stat,
                "P-Value": p_value
            })

pairwise_mae_df = pd.DataFrame(pairwise_mae_results)
print("\nPairwise T-Test Results:")
print(pairwise_mae_df)

