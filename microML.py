import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from micromlgen import port

# --- Load dataset ---
df = pd.read_csv("moisture.csv")
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# --- Define models ---
models = {
    "decision_tree": DecisionTreeRegressor(random_state=0),
    "random_forest_5": RandomForestRegressor(n_estimators=5, random_state=0),
    "random_forest_10": RandomForestRegressor(n_estimators=10, random_state=0),
    "random_forest_15": RandomForestRegressor(n_estimators=15, random_state=0),
}

# --- Train and export ---
for name, model in models.items():
    model.fit(X, y)
    c_code = port(model)

    filename = f"{name}.c"
    with open(filename, "w") as f:
        f.write(c_code)

    print(f"✅ Model '{name}' exported to {filename}")

