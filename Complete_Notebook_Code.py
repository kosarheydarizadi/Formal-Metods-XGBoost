# Complete Notebook Code Export
# Original cell order is preserved.


# CELL NUMBER: 1
# Step 1: Install required libraries

get_ipython().system('pip install -q xgboost scikit-learn pandas numpy matplotlib')
get_ipython().system('pip install -q python-sat[pblib] ortools')

print("All required libraries installed successfully!")


# CELL NUMBER: 2
# Step 2: Check environment and library versions

import sys
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import ortools
import matplotlib
import pysat

print("Python version:", sys.version)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)
print("Scikit-learn version:", sklearn.__version__)
print("XGBoost version:", xgb.__version__)
print("OR-Tools version:", ortools.__version__)
print("Matplotlib version:", matplotlib.__version__)
print("PySAT: Successfully imported")

print("\nEnvironment is ready!")


# CELL NUMBER: 3
# Step 3: Load and inspect Breast Cancer dataset

from sklearn.datasets import load_breast_cancer
import pandas as pd
import numpy as np

# Load dataset
dataset = load_breast_cancer()

X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)

y = pd.Series(dataset.target, name="target")

# Dataset information
print("Dataset Name: Breast Cancer Wisconsin")
print("-" * 50)

print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])
print("Number of classes:", len(np.unique(y)))

print("\nClass Distribution:")
print(y.value_counts().sort_index())

print("\nClass Names:")
print(dataset.target_names)

print("\nMissing Values:", X.isnull().sum().sum())

print("\nFeature Information:")
display(X.head())

print("\nStatistical Summary:")
display(X.describe())

print("\nDataset loaded successfully!")


# CELL NUMBER: 4
# Step 4: Train Gradient-Boosted Tree Models

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import pandas as pd

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model configurations
configurations = [
    {"n_estimators": 10, "max_depth": 3},
    {"n_estimators": 50, "max_depth": 3},
    {"n_estimators": 100, "max_depth": 3},
    {"n_estimators": 200, "max_depth": 3},
    {"n_estimators": 50, "max_depth": 6},
    {"n_estimators": 100, "max_depth": 6},
    {"n_estimators": 200, "max_depth": 6}
]

results = []

for config in configurations:

    model = XGBClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        learning_rate=0.1,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results.append({
        "Trees": config["n_estimators"],
        "Depth": config["max_depth"],
        "Accuracy": accuracy
    })

results_df = pd.DataFrame(results)

print("Model Training Results:")
display(results_df)

print("\nTraining completed successfully!")


# CELL NUMBER: 5
# Step 4 (Final): Train and Validate XGBoost Models

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import pandas as pd

# Split: 70% Train, 10% Validation, 20% Test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.125,
    random_state=42,
    stratify=y_train_val
)

print("Train samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))

# Model configurations specified in the project
tree_values = [10, 50, 100, 200]
depth_values = [3, 4, 5, 6]

validation_results = []
trained_models = {}

for n_trees in tree_values:
    for depth in depth_values:

        model = XGBClassifier(
            n_estimators=n_trees,
            max_depth=depth,
            learning_rate=0.1,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        val_predictions = model.predict(X_val)
        val_accuracy = accuracy_score(y_val, val_predictions)

        key = (n_trees, depth)
        trained_models[key] = model

        validation_results.append({
            "Trees": n_trees,
            "Depth": depth,
            "Validation Accuracy": val_accuracy
        })

validation_df = pd.DataFrame(validation_results)

validation_df = validation_df.sort_values(
    "Validation Accuracy",
    ascending=False
).reset_index(drop=True)

print("\nValidation Results:")
display(validation_df)

# Select the best model using validation data only
best_config = (
    int(validation_df.iloc[0]["Trees"]),
    int(validation_df.iloc[0]["Depth"])
)

best_model = trained_models[best_config]

# Evaluate the selected model on the test set only once
test_predictions = best_model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_predictions)

print("\nBest Configuration:", best_config)
print("Final Test Accuracy:", round(test_accuracy, 4))


# CELL NUMBER: 6
# Step 6: Extract XGBoost Tree Structures

import json
import pandas as pd

# Use the selected model
selected_model = best_model

# Export all trees in JSON format
tree_dumps = selected_model.get_booster().get_dump(
    dump_format="json"
)

nodes_data = []

for tree_id, tree_json in enumerate(tree_dumps):

    tree = json.loads(tree_json)

    def extract_nodes(node, tree_id):

        if "leaf" in node:
            nodes_data.append({
                "Tree": tree_id,
                "Node": node["nodeid"],
                "Type": "Leaf",
                "Feature": None,
                "Threshold": None,
                "Leaf_Value": node["leaf"]
            })

        else:
            nodes_data.append({
                "Tree": tree_id,
                "Node": node["nodeid"],
                "Type": "Split",
                "Feature": node["split"],
                "Threshold": node["split_condition"],
                "Leaf_Value": None
            })

            for child in node["children"]:
                extract_nodes(child, tree_id)

    extract_nodes(tree, tree_id)

tree_structure_df = pd.DataFrame(nodes_data)

# Summary
print("Number of trees:", len(tree_dumps))
print("Total nodes:", len(tree_structure_df))
print("Split nodes:", (tree_structure_df["Type"] == "Split").sum())
print("Leaf nodes:", (tree_structure_df["Type"] == "Leaf").sum())

print("\nFirst 20 nodes:")
display(tree_structure_df.head(20))

print("\nTree structure extraction completed!")


# CELL NUMBER: 7
# Step 7: Validate Extracted Trees Against Original XGBoost

import json
import numpy as np
import xgboost as xgb
from scipy.special import logit

booster = best_model.get_booster()

# Get XGBoost configuration
config = json.loads(booster.save_config())

base_score = float(
    config["learner"]["learner_model_param"]["base_score"]
    .strip("[]")
)

# Convert base probability to raw log-odds
base_margin = logit(base_score)

def get_leaf_value(node, sample):
    if "leaf" in node:
        return float(node["leaf"])

    feature = node["split"]
    threshold = float(node["split_condition"])

    feature_index = int(feature[1:])
    feature_value = sample[feature_index]

    if feature_value < threshold:
        child = node["children"][0]
    else:
        child = node["children"][1]

    return get_leaf_value(child, sample)


# Select test samples
X_check = X_test.to_numpy()

# Original XGBoost raw predictions
original_margin = booster.predict(
    xgb.DMatrix(X_test),
    output_margin=True
)

# Reconstructed predictions from extracted trees
reconstructed_margin = []

for sample in X_check:
    total = base_margin

    for tree_json in tree_dumps:
        tree = json.loads(tree_json)
        total += get_leaf_value(tree, sample)

    reconstructed_margin.append(total)

reconstructed_margin = np.array(reconstructed_margin)

# Compare predictions
max_error = np.max(
    np.abs(original_margin - reconstructed_margin)
)

original_classes = (original_margin > 0).astype(int)
reconstructed_classes = (reconstructed_margin > 0).astype(int)

agreement = np.mean(
    original_classes == reconstructed_classes
)

print("Validation Results")
print("-" * 45)
print("Maximum margin error:", max_error)
print("Class prediction agreement:", agreement)
print("Exact class agreement:",
      "PASS" if agreement == 1.0 else "FAIL")

print("\nTree reconstruction validation completed!")


# CELL NUMBER: 8
# Step 7: Validate Extracted Trees Against Original XGBoost
# Fixed feature-name mapping

import json
import numpy as np
import xgboost as xgb
from scipy.special import logit

booster = best_model.get_booster()

# Read model configuration
config = json.loads(booster.save_config())

base_score = float(
    config["learner"]["learner_model_param"]["base_score"]
    .strip("[]")
)

base_margin = logit(base_score)

# Map feature names to their column indices
feature_map = {
    name: index
    for index, name in enumerate(X.columns)
}

def get_leaf_value(node, sample):

    if "leaf" in node:
        return float(node["leaf"])

    feature = node["split"]
    threshold = float(node["split_condition"])

    feature_index = feature_map[feature]
    feature_value = sample[feature_index]

    if feature_value < threshold:
        child = node["children"][0]
    else:
        child = node["children"][1]

    return get_leaf_value(child, sample)


# Original model predictions
original_margin = booster.predict(
    xgb.DMatrix(X_test),
    output_margin=True
)

# Reconstructed predictions
reconstructed_margin = []

for sample in X_test.to_numpy():

    total = base_margin

    for tree_json in tree_dumps:
        tree = json.loads(tree_json)
        total += get_leaf_value(tree, sample)

    reconstructed_margin.append(total)

reconstructed_margin = np.array(reconstructed_margin)

# Compare results
max_error = np.max(
    np.abs(original_margin - reconstructed_margin)
)

original_classes = (original_margin > 0).astype(int)
reconstructed_classes = (reconstructed_margin > 0).astype(int)

agreement = np.mean(
    original_classes == reconstructed_classes
)

print("Validation Results")
print("-" * 45)
print("Maximum margin error:", max_error)
print("Class prediction agreement:", agreement)
print("Exact class agreement:",
      "PASS" if agreement == 1.0 else "FAIL")

print("\nValidation completed!")


# CELL NUMBER: 9
# Step 8: Define Perturbation Bounds

import numpy as np
import pandas as pd

EPSILON = 0.1

X_train_np = X_train.to_numpy()
X_test_np = X_test.to_numpy()

feature_min = X_train_np.min(axis=0)
feature_max = X_train_np.max(axis=0)

lower_bounds = np.maximum(
    X_test_np - EPSILON,
    feature_min
)

upper_bounds = np.minimum(
    X_test_np + EPSILON,
    feature_max
)

print("Perturbation Configuration")
print("-" * 45)
print("Epsilon:", EPSILON)
print("Number of test samples:", len(X_test))
print("Number of features:", X_test.shape[1])
print("Bounds shape:", lower_bounds.shape)

print("\nFirst sample - first 5 features:")
for i in range(5):
    print(
        X.columns[i],
        "| Original:", X_test_np[0, i],
        "| Lower:", lower_bounds[0, i],
        "| Upper:", upper_bounds[0, i]
    )

print("\nAll bounds valid:",
      np.all(lower_bounds <= upper_bounds))


# CELL NUMBER: 10
# Step 8: Define Perturbation Bounds (Corrected)

import numpy as np

EPSILON = 0.1

X_test_np = X_test.to_numpy()

lower_bounds = X_test_np - EPSILON
upper_bounds = X_test_np + EPSILON

print("Perturbation Configuration")
print("-" * 45)
print("Epsilon:", EPSILON)
print("Number of test samples:", len(X_test))
print("Number of features:", X_test.shape[1])
print("Bounds shape:", lower_bounds.shape)

print("\nFirst sample - first 5 features:")
for i in range(5):
    print(
        X.columns[i],
        "| Original:", X_test_np[0, i],
        "| Lower:", lower_bounds[0, i],
        "| Upper:", upper_bounds[0, i]
    )

print("\nAll bounds valid:",
      np.all(lower_bounds <= upper_bounds))

print("All original samples inside bounds:",
      np.all(
          (X_test_np >= lower_bounds) &
          (X_test_np <= upper_bounds)
      ))


# CELL NUMBER: 11
# Step 9: Extract Leaf Paths for MILP Encoding

import json
import pandas as pd

leaf_paths = []

def extract_leaf_paths(node, tree_id, current_path):

    if "leaf" in node:
        leaf_paths.append({
            "tree_id": tree_id,
            "leaf_id": node["nodeid"],
            "leaf_value": float(node["leaf"]),
            "path": current_path.copy()
        })
        return

    feature_name = node["split"]
    feature_index = feature_map[feature_name]
    threshold = float(node["split_condition"])

    children_by_id = {
        child["nodeid"]: child
        for child in node["children"]
    }

    # Yes branch: feature < threshold
    extract_leaf_paths(
        children_by_id[node["yes"]],
        tree_id,
        current_path + [{
            "feature_index": feature_index,
            "feature_name": feature_name,
            "threshold": threshold,
            "direction": "less"
        }]
    )

    # No branch: feature >= threshold
    extract_leaf_paths(
        children_by_id[node["no"]],
        tree_id,
        current_path + [{
            "feature_index": feature_index,
            "feature_name": feature_name,
            "threshold": threshold,
            "direction": "greater_equal"
        }]
    )


for tree_id, tree_json in enumerate(tree_dumps):
    tree = json.loads(tree_json)
    extract_leaf_paths(tree, tree_id, [])

leaf_paths_df = pd.DataFrame([
    {
        "Tree": item["tree_id"],
        "Leaf": item["leaf_id"],
        "Leaf_Value": item["leaf_value"],
        "Path_Length": len(item["path"])
    }
    for item in leaf_paths
])

print("Leaf Path Extraction Results")
print("-" * 45)
print("Number of trees:", len(tree_dumps))
print("Total extracted leaves:", len(leaf_paths))
print("Expected leaves:", 363)
print("Extraction matches:",
      len(leaf_paths) == 363)

print("\nPath length statistics:")
print(leaf_paths_df["Path_Length"].describe())

print("\nFirst 5 extracted leaves:")
display(leaf_paths_df.head())


# CELL NUMBER: 12
# Step 10: Check Leaf Reachability Under Perturbation Bounds

def is_leaf_reachable(path, sample_index):

    for condition in path:

        feature_index = condition["feature_index"]
        threshold = condition["threshold"]

        lower = lower_bounds[sample_index, feature_index]
        upper = upper_bounds[sample_index, feature_index]

        if condition["direction"] == "less":
            # Requires x < threshold
            if lower >= threshold:
                return False

        else:
            # Requires x >= threshold
            if upper < threshold:
                return False

    return True


reachable_counts = []

for sample_index in range(len(X_test)):

    sample_count = 0

    for leaf in leaf_paths:

        if is_leaf_reachable(leaf["path"], sample_index):
            sample_count += 1

    reachable_counts.append(sample_count)


reachable_counts = np.array(reachable_counts)

print("Leaf Reachability Results")
print("-" * 45)
print("Test samples:", len(X_test))
print("Total leaves per model:", len(leaf_paths))
print("Minimum reachable leaves:", reachable_counts.min())
print("Maximum reachable leaves:", reachable_counts.max())
print("Mean reachable leaves:", reachable_counts.mean())
print("Mean reachable percentage:",
      100 * reachable_counts.mean() / len(leaf_paths))

print("\nReachability count for first 10 samples:")
print(reachable_counts[:10])

print("\nAll samples have at least one reachable leaf per tree:",
      all(
          sum(
              1 for leaf in leaf_paths
              if leaf["tree_id"] == tree_id
              and is_leaf_reachable(leaf["path"], sample_index)
          ) >= 1
          for sample_index in range(len(X_test))
          for tree_id in range(len(tree_dumps))
      ))


# CELL NUMBER: 13
# Step 11: Build Basic MILP Leaf-Selection Model

from ortools.linear_solver import pywraplp

sample_index = 0

solver = pywraplp.Solver.CreateSolver("SCIP")

if solver is None:
    raise RuntimeError("SCIP solver is not available.")

leaf_variables = {}

# Create one binary variable for every reachable leaf
for leaf_index, leaf in enumerate(leaf_paths):

    if is_leaf_reachable(leaf["path"], sample_index):

        leaf_variables[leaf_index] = solver.BoolVar(
            f"leaf_{leaf['tree_id']}_{leaf['leaf_id']}"
        )

# Exactly one reachable leaf per tree
for tree_id in range(len(tree_dumps)):

    tree_leaf_vars = [
        leaf_variables[i]
        for i, leaf in enumerate(leaf_paths)
        if i in leaf_variables and leaf["tree_id"] == tree_id
    ]

    solver.Add(sum(tree_leaf_vars) == 1)

# Feasibility objective
solver.Minimize(0)

status = solver.Solve()

print("Basic MILP Construction")
print("-" * 45)
print("Solver:", "SCIP")
print("Sample index:", sample_index)
print("Total model leaves:", len(leaf_paths))
print("Reachable leaf variables:", len(leaf_variables))
print("Binary variables:", len(leaf_variables))
print("Tree constraints:", len(tree_dumps))

print("\nSolver status:",
      solver.StatusName(status))

print("Feasible:",
      status in (
          pywraplp.Solver.OPTIMAL,
          pywraplp.Solver.FEASIBLE
      ))


# CELL NUMBER: 14
# Step 11: Build Basic MILP Leaf-Selection Model

from ortools.linear_solver import pywraplp

sample_index = 0

solver = pywraplp.Solver.CreateSolver("SCIP")

if solver is None:
    raise RuntimeError("SCIP solver is not available.")

leaf_variables = {}

# Create one binary variable for every reachable leaf
for leaf_index, leaf in enumerate(leaf_paths):

    if is_leaf_reachable(leaf["path"], sample_index):

        leaf_variables[leaf_index] = solver.BoolVar(
            f"leaf_{leaf['tree_id']}_{leaf['leaf_id']}"
        )

# Exactly one reachable leaf per tree
for tree_id in range(len(tree_dumps)):

    tree_leaf_vars = [
        leaf_variables[i]
        for i, leaf in enumerate(leaf_paths)
        if i in leaf_variables and leaf["tree_id"] == tree_id
    ]

    solver.Add(sum(tree_leaf_vars) == 1)

# Feasibility objective
solver.Minimize(0)

status = solver.Solve()

# Display results
status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

print("Basic MILP Construction")
print("-" * 45)
print("Solver: SCIP")
print("Sample index:", sample_index)
print("Total model leaves:", len(leaf_paths))
print("Reachable leaf variables:", len(leaf_variables))
print("Binary variables:", len(leaf_variables))
print("Tree constraints:", len(tree_dumps))

print("\nSolver status:",
      status_names.get(status, f"UNKNOWN ({status})"))

print("Feasible:",
      status in (
          pywraplp.Solver.OPTIMAL,
          pywraplp.Solver.FEASIBLE
      ))


# CELL NUMBER: 15
# Step 12: Build MILP with Shared Feature Constraints

from ortools.linear_solver import pywraplp

sample_index = 0

solver = pywraplp.Solver.CreateSolver("SCIP")

if solver is None:
    raise RuntimeError("SCIP solver is not available.")

# Continuous perturbed input variables
x_vars = []

for feature_index in range(X_test.shape[1]):

    var = solver.NumVar(
        float(lower_bounds[sample_index, feature_index]),
        float(upper_bounds[sample_index, feature_index]),
        f"x_{feature_index}"
    )

    x_vars.append(var)

# Binary leaf-selection variables
leaf_variables = {}

for leaf_index, leaf in enumerate(leaf_paths):

    if is_leaf_reachable(leaf["path"], sample_index):

        leaf_variables[leaf_index] = solver.BoolVar(
            f"leaf_{leaf['tree_id']}_{leaf['leaf_id']}"
        )

# Exactly one selected leaf per tree
for tree_id in range(len(tree_dumps)):

    tree_leaf_vars = [
        leaf_variables[i]
        for i, leaf in enumerate(leaf_paths)
        if i in leaf_variables and leaf["tree_id"] == tree_id
    ]

    solver.Add(sum(tree_leaf_vars) == 1)

# Enforce every selected leaf's path conditions
for leaf_index, leaf in enumerate(leaf_paths):

    if leaf_index not in leaf_variables:
        continue

    z = leaf_variables[leaf_index]

    for condition in leaf["path"]:

        feature_index = condition["feature_index"]
        threshold = condition["threshold"]

        if condition["direction"] == "less":

            solver.Add(
                x_vars[feature_index] <
                threshold + 1e-9 + 
                (upper_bounds[sample_index, feature_index] -
                 lower_bounds[sample_index, feature_index]) *
                (1 - z)
            )

        else:

            solver.Add(
                x_vars[feature_index] >=
                threshold - 
                (upper_bounds[sample_index, feature_index] -
                 lower_bounds[sample_index, feature_index]) *
                (1 - z)
            )

# Feasibility objective
solver.Minimize(0)

status = solver.Solve()

status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

print("MILP with Shared Feature Constraints")
print("-" * 45)
print("Solver: SCIP")
print("Sample index:", sample_index)
print("Input variables:", len(x_vars))
print("Binary leaf variables:", len(leaf_variables))
print("Tree selection constraints:", len(tree_dumps))
print("Path conditions:", sum(
    len(leaf["path"])
    for i, leaf in enumerate(leaf_paths)
    if i in leaf_variables
))

print("\nSolver status:",
      status_names.get(status, f"UNKNOWN ({status})"))

print("Feasible:",
      status in (
          pywraplp.Solver.OPTIMAL,
          pywraplp.Solver.FEASIBLE
      ))


# CELL NUMBER: 16
# Step 12: Build MILP with Shared Feature Constraints
# Corrected for OR-Tools (strict inequalities)

from ortools.linear_solver import pywraplp

sample_index = 0

solver = pywraplp.Solver.CreateSolver("SCIP")

if solver is None:
    raise RuntimeError("SCIP solver is not available.")

# Continuous perturbed input variables
x_vars = []

for feature_index in range(X_test.shape[1]):
    var = solver.NumVar(
        float(lower_bounds[sample_index, feature_index]),
        float(upper_bounds[sample_index, feature_index]),
        f"x_{feature_index}"
    )
    x_vars.append(var)

# Binary leaf-selection variables
leaf_variables = {}

for leaf_index, leaf in enumerate(leaf_paths):
    if is_leaf_reachable(leaf["path"], sample_index):
        leaf_variables[leaf_index] = solver.BoolVar(
            f"leaf_{leaf['tree_id']}_{leaf['leaf_id']}"
        )

# Exactly one selected leaf per tree
for tree_id in range(len(tree_dumps)):
    tree_leaf_vars = [
        leaf_variables[i]
        for i, leaf in enumerate(leaf_paths)
        if i in leaf_variables and leaf["tree_id"] == tree_id
    ]
    solver.Add(sum(tree_leaf_vars) == 1)

# Path constraints using Big-M
for leaf_index, leaf in enumerate(leaf_paths):

    if leaf_index not in leaf_variables:
        continue

    z = leaf_variables[leaf_index]

    for condition in leaf["path"]:

        j = condition["feature_index"]
        threshold = condition["threshold"]

        lower = float(lower_bounds[sample_index, j])
        upper = float(upper_bounds[sample_index, j])

        if condition["direction"] == "less":
            # XGBoost yes branch: x < threshold
            # Use a small tolerance to represent strict inequality.
            delta = 1e-9

            M = max(0.0, upper - threshold + delta)

            solver.Add(
                x_vars[j] <= threshold - delta + M * (1 - z)
            )

        else:
            # XGBoost no branch: x >= threshold
            M = max(0.0, threshold - lower)

            solver.Add(
                x_vars[j] >= threshold - M * (1 - z)
            )

# Feasibility objective
solver.Minimize(0)

status = solver.Solve()

status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

print("MILP with Shared Feature Constraints")
print("-" * 45)
print("Solver: SCIP")
print("Sample index:", sample_index)
print("Input variables:", len(x_vars))
print("Binary leaf variables:", len(leaf_variables))
print("Tree selection constraints:", len(tree_dumps))
print("Solver status:", status_names.get(status, status))
print(
    "Feasible:",
    status in (
        pywraplp.Solver.OPTIMAL,
        pywraplp.Solver.FEASIBLE
    )
)


# CELL NUMBER: 17
# Step 13: Validate MILP Selected Leaves

selected_leaves = []

for leaf_index, variable in leaf_variables.items():

    if variable.solution_value() > 0.5:
        selected_leaves.append(leaf_paths[leaf_index])

# Reconstructed margin from selected leaves
milp_margin = base_margin + sum(
    leaf["leaf_value"]
    for leaf in selected_leaves
)

# Get MILP input values
milp_input = np.array([
    variable.solution_value()
    for variable in x_vars
]).reshape(1, -1)

# Predict with original XGBoost
original_milp_margin = booster.predict(
    xgb.DMatrix(
        milp_input,
        feature_names=list(X.columns)
    ),
    output_margin=True
)[0]

print("MILP Solution Validation")
print("-" * 45)
print("Selected leaves:", len(selected_leaves))
print("Expected selected leaves:", len(tree_dumps))
print("MILP reconstructed margin:", milp_margin)
print("Original XGBoost margin:", original_milp_margin)
print(
    "Absolute margin error:",
    abs(milp_margin - original_milp_margin)
)

print(
    "\nLeaf count correct:",
    len(selected_leaves) == len(tree_dumps)
)

print(
    "Margin agreement:",
    np.isclose(
        milp_margin,
        original_milp_margin,
        atol=1e-5
    )
)


# CELL NUMBER: 18
# Step 13: Diagnose MILP Leaf Selection

milp_input_1d = milp_input[0]

mismatches = []

for tree_id, tree_json in enumerate(tree_dumps):

    tree = json.loads(tree_json)

    # Original XGBoost leaf for this input
    original_leaf_id = None
    node = tree

    while "leaf" not in node:

        feature_name = node["split"]
        feature_index = feature_map[feature_name]
        threshold = float(node["split_condition"])

        children_by_id = {
            child["nodeid"]: child
            for child in node["children"]
        }

        if milp_input_1d[feature_index] < threshold:
            node = children_by_id[node["yes"]]
        else:
            node = children_by_id[node["no"]]

    original_leaf_id = node["nodeid"]
    original_leaf_value = float(node["leaf"])

    # MILP selected leaf for this tree
    selected = [
        leaf for leaf in selected_leaves
        if leaf["tree_id"] == tree_id
    ][0]

    if selected["leaf_id"] != original_leaf_id:

        mismatches.append({
            "Tree": tree_id,
            "MILP_leaf": selected["leaf_id"],
            "Original_leaf": original_leaf_id,
            "MILP_value": selected["leaf_value"],
            "Original_value": original_leaf_value
        })

mismatch_df = pd.DataFrame(mismatches)

print("Leaf Selection Diagnosis")
print("-" * 45)
print("Total trees:", len(tree_dumps))
print("Mismatched trees:", len(mismatches))
print("Matching trees:", len(tree_dumps) - len(mismatches))

if len(mismatches) > 0:
    display(mismatch_df.head(20))
else:
    print("All selected leaves match the original model.")


# CELL NUMBER: 19
# Step 14: Diagnose XGBoost Margin Reconstruction

# Sum leaf values selected by MILP
selected_leaf_sum = sum(
    leaf["leaf_value"]
    for leaf in selected_leaves
)

# Get XGBoost raw margin
original_margin = float(
    booster.predict(
        xgb.DMatrix(
            milp_input,
            feature_names=list(X.columns)
        ),
        output_margin=True
    )[0]
)

# Calculate base contribution from actual model output
inferred_base_margin = original_margin - selected_leaf_sum

# Read configured base score
print("XGBoost Margin Diagnosis")
print("-" * 45)

print("Selected leaf sum:", selected_leaf_sum)
print("Original XGBoost margin:", original_margin)
print("Configured base score:", base_score)
print("Previously calculated base margin:", base_margin)
print("Inferred base margin:", inferred_base_margin)

print("\nReconstruction using inferred base margin:",
      inferred_base_margin + selected_leaf_sum)

print("Reconstruction error:",
      abs(
          inferred_base_margin +
          selected_leaf_sum -
          original_margin
      ))


# CELL NUMBER: 20
# Step 15: Verify Base Margin Across Test Samples

original_test_margins = booster.predict(
    xgb.DMatrix(X_test),
    output_margin=True
)

inferred_base_margins = []

for sample_index in range(len(X_test)):

    sample = X_test.iloc[sample_index].to_numpy()
    total_leaf_sum = 0.0

    for tree_json in tree_dumps:
        tree = json.loads(tree_json)
        total_leaf_sum += get_leaf_value(tree, sample)

    inferred_base_margins.append(
        original_test_margins[sample_index] - total_leaf_sum
    )

inferred_base_margins = np.array(inferred_base_margins)

print("Base Margin Verification")
print("-" * 45)
print("Number of test samples:", len(X_test))
print("Mean inferred base margin:",
      inferred_base_margins.mean())
print("Minimum:", inferred_base_margins.min())
print("Maximum:", inferred_base_margins.max())
print("Standard deviation:",
      inferred_base_margins.std())

print("\nBase margin is constant:",
      np.allclose(
          inferred_base_margins,
          inferred_base_margins[0],
          atol=1e-5
      ))


# CELL NUMBER: 21
# Step 16: Correct Base Margin and Validate Reconstruction

corrected_base_margin = float(
    inferred_base_margins.mean()
)

reconstructed_test_margins = []

for sample_index in range(len(X_test)):

    sample = X_test.iloc[sample_index].to_numpy()

    leaf_sum = 0.0

    for tree_json in tree_dumps:
        tree = json.loads(tree_json)
        leaf_sum += get_leaf_value(tree, sample)

    reconstructed_test_margins.append(
        corrected_base_margin + leaf_sum
    )

reconstructed_test_margins = np.array(
    reconstructed_test_margins
)

margin_errors = np.abs(
    original_test_margins -
    reconstructed_test_margins
)

original_classes = (
    original_test_margins > 0
).astype(int)

reconstructed_classes = (
    reconstructed_test_margins > 0
).astype(int)

print("Corrected Margin Validation")
print("-" * 45)
print("Corrected base margin:", corrected_base_margin)
print("Maximum margin error:", margin_errors.max())
print(
    "Class agreement:",
    np.mean(original_classes == reconstructed_classes)
)
print(
    "Validation:",
    "PASS" if np.allclose(
        original_test_margins,
        reconstructed_test_margins,
        atol=1e-5
    ) else "FAIL"
)


# CELL NUMBER: 22
# Step 17: Validate MILP Solution with Corrected Base Margin

corrected_milp_margin = (
    corrected_base_margin +
    sum(leaf["leaf_value"] for leaf in selected_leaves)
)

original_milp_margin = float(
    booster.predict(
        xgb.DMatrix(
            milp_input,
            feature_names=list(X.columns)
        ),
        output_margin=True
    )[0]
)

milp_margin_error = abs(
    corrected_milp_margin - original_milp_margin
)

print("Corrected MILP Validation")
print("-" * 45)
print("Selected leaves:", len(selected_leaves))
print("Corrected base margin:", corrected_base_margin)
print("Reconstructed MILP margin:", corrected_milp_margin)
print("Original XGBoost margin:", original_milp_margin)
print("Absolute margin error:", milp_margin_error)

print(
    "\nMargin agreement:",
    np.isclose(
        corrected_milp_margin,
        original_milp_margin,
        atol=1e-5
    )
)


# CELL NUMBER: 23
# Step 18: Independent MILP Leaf Diagnosis

milp_sample = np.asarray(milp_input).reshape(-1)
milp_sample_df = pd.DataFrame(
    [milp_sample],
    columns=list(X.columns)
)

# 1. Calculate leaf values directly from the original XGBoost trees
actual_leaf_values = []

for tree_json in tree_dumps:
    tree = json.loads(tree_json)
    actual_leaf_values.append(
        float(get_leaf_value(tree, milp_sample))
    )

actual_leaf_sum = sum(actual_leaf_values)

# 2. Calculate the sum of leaves selected by MILP
selected_leaf_sum = sum(
    float(leaf["leaf_value"])
    for leaf in selected_leaves
)

# 3. Get the original XGBoost margin for exactly the same input
original_margin = float(
    booster.predict(
        xgb.DMatrix(
            milp_sample_df,
            feature_names=list(X.columns)
        ),
        output_margin=True
    )[0]
)

# 4. Infer the base margin for this exact input
inferred_milp_base = original_margin - actual_leaf_sum

# 5. Check whether the MILP input is inside the perturbation bounds
inside_bounds = bool(
    np.all(milp_sample >= lower_bounds[0] - 1e-8) and
    np.all(milp_sample <= upper_bounds[0] + 1e-8)
)

print("Independent MILP Diagnosis")
print("-" * 50)
print("MILP input inside bounds:", inside_bounds)
print("Number of actual tree leaves:", len(actual_leaf_values))
print("Number of MILP selected leaves:", len(selected_leaves))
print("Actual XGBoost leaf sum:", actual_leaf_sum)
print("MILP selected leaf sum:", selected_leaf_sum)
print("Leaf sum difference:", abs(actual_leaf_sum - selected_leaf_sum))
print("Original XGBoost margin:", original_margin)
print("Inferred base margin for MILP input:", inferred_milp_base)
print("Test-set mean base margin:", corrected_base_margin)

print("\nFirst 5 actual leaf values:", actual_leaf_values[:5])
print(
    "First 5 MILP selected leaves:",
    selected_leaves[:5]
)


# CELL NUMBER: 24
# Step 19: Direct XGBoost Prediction Consistency Check

# Same MILP input in two formats
milp_array = np.asarray(milp_input, dtype=np.float32).reshape(1, -1)

milp_dataframe = pd.DataFrame(
    milp_array,
    columns=list(X.columns)
)

dmatrix_array = xgb.DMatrix(
    milp_array,
    feature_names=list(X.columns)
)

dmatrix_dataframe = xgb.DMatrix(
    milp_dataframe
)

# Predictions using both input formats
margin_array = float(
    booster.predict(dmatrix_array, output_margin=True)[0]
)

margin_dataframe = float(
    booster.predict(dmatrix_dataframe, output_margin=True)[0]
)

# Predictions for the original first test sample
test_sample = X_test.iloc[[0]]

test_margin = float(
    booster.predict(
        xgb.DMatrix(test_sample),
        output_margin=True
    )[0]
)

# Direct leaf indices from XGBoost
leaf_indices = booster.predict(
    dmatrix_array,
    pred_leaf=True
).reshape(-1)

print("XGBoost Consistency Check")
print("-" * 50)
print("MILP input shape:", milp_array.shape)
print("Number of features:", len(X.columns))
print("Array prediction margin:", margin_array)
print("DataFrame prediction margin:", margin_dataframe)
print("Original first test sample margin:", test_margin)

print("\nPrediction format difference:",
      abs(margin_array - margin_dataframe))

print("\nFirst 10 XGBoost leaf indices:",
      leaf_indices[:10].astype(int).tolist())

print("First 10 MILP leaf IDs:",
      [leaf["leaf_id"] for leaf in selected_leaves[:10]])

print("\nFeature names match:",
      list(booster.feature_names) == list(X.columns))

print("Model base score:",
      booster.save_config().split('"base_score":"')[1].split('"')[0])


# CELL NUMBER: 25
# Step 20: Identify Exact Leaf Mismatches

xgb_leaf_ids = leaf_indices.astype(int)

mismatch_rows = []

for tree_id, selected in enumerate(selected_leaves):
    actual_id = int(xgb_leaf_ids[tree_id])
    selected_id = int(selected["leaf_id"])

    if actual_id != selected_id:
        mismatch_rows.append({
            "tree_id": tree_id,
            "MILP_leaf": selected_id,
            "XGBoost_leaf": actual_id,
            "MILP_value": selected["leaf_value"]
        })

print("Leaf Mismatch Analysis")
print("-" * 50)
print("Total trees:", len(selected_leaves))
print("Matching leaves:",
      len(selected_leaves) - len(mismatch_rows))
print("Mismatching leaves:", len(mismatch_rows))

if mismatch_rows:
    display(pd.DataFrame(mismatch_rows))

# Check the third tree's selected path
tree_2_selected = selected_leaves[2]

print("\nThird Tree Selected Path:")
print(tree_2_selected["path"])

print("\nThird Tree MILP leaf:",
      tree_2_selected["leaf_id"])

print("Third Tree XGBoost leaf:",
      int(xgb_leaf_ids[2]))

# Check original sample and MILP input
print("\nInput Comparison")
print("MILP input first 5 features:",
      milp_array[0, :5])

print("Test sample first 5 features:",
      X_test.iloc[0, :5].to_numpy())


# CELL NUMBER: 26
# Step 21: Inspect Tree 2 Path Conditions

tree_id = 2
tree_json = json.loads(tree_dumps[tree_id])
selected = selected_leaves[tree_id]

print("Tree ID:", tree_id)
print("MILP selected leaf:", selected["leaf_id"])
print("XGBoost actual leaf:", int(xgb_leaf_ids[tree_id]))
print("-" * 60)

for condition in selected["path"]:
    j = condition["feature_index"]
    threshold = condition["threshold"]
    direction = condition["direction"]

    value = float(milp_array[0, j])
    lower = float(lower_bounds[0, j])
    upper = float(upper_bounds[0, j])

    print("Feature:", condition["feature_name"])
    print("Value:", value)
    print("Threshold:", threshold)
    print("Direction:", direction)
    print("Lower bound:", lower)
    print("Upper bound:", upper)

    if direction == "less":
        print("Condition satisfied:", value < threshold)
    else:
        print("Condition satisfied:", value >= threshold)

    print("-" * 40)

print("\nXGBoost leaf IDs for all trees:")
print(xgb_leaf_ids.tolist())


# CELL NUMBER: 27
# Step 22: Inspect All Mismatching Tree Paths

for row in mismatch_rows:
    tree_id = row["tree_id"]
    selected = selected_leaves[tree_id]

    print("\n" + "=" * 65)
    print("TREE:", tree_id)
    print("MILP leaf:", row["MILP_leaf"])
    print("XGBoost leaf:", row["XGBoost_leaf"])

    for condition in selected["path"]:
        j = condition["feature_index"]
        threshold = condition["threshold"]
        direction = condition["direction"]
        value = float(milp_array[0, j])

        print({
            "feature": condition["feature_name"],
            "value": value,
            "threshold": threshold,
            "direction": direction,
            "difference": value - threshold,
            "condition_satisfied": (
                value < threshold
                if direction == "less"
                else value >= threshold
            )
        })


# CELL NUMBER: 28
# Step 23: Compare JSON Thresholds with Float32 Thresholds

threshold_checks = []

for row in mismatch_rows:
    tree_id = row["tree_id"]
    selected = selected_leaves[tree_id]

    for condition in selected["path"]:
        j = condition["feature_index"]

        json_threshold = float(condition["threshold"])
        float32_threshold = float(
            np.float32(json_threshold)
        )

        value = float(milp_array[0, j])
        xgb_value = float(np.float32(value))

        threshold_checks.append({
            "tree_id": tree_id,
            "feature": condition["feature_name"],
            "direction": condition["direction"],
            "input_float32": xgb_value,
            "json_threshold": json_threshold,
            "float32_threshold": float32_threshold,
            "json_less": value < json_threshold,
            "float32_less": np.float32(value) < np.float32(json_threshold)
        })

threshold_check_df = pd.DataFrame(threshold_checks)

display(threshold_check_df)

print("\nFloat32 conversion changed threshold:",
      np.any(
          threshold_check_df["json_threshold"] !=
          threshold_check_df["float32_threshold"]
      ))

print("Total inspected conditions:", len(threshold_check_df))


# CELL NUMBER: 29
# Step 24: Rebuild Leaf Paths with Float32 Thresholds

def extract_leaf_paths_float32(tree, current_path=None):
    if current_path is None:
        current_path = []

    if "leaf" in tree:
        return [{
            "leaf_id": int(tree["nodeid"]),
            "leaf_value": float(tree["leaf"]),
            "path": current_path.copy()
        }]

    feature_name = tree["split"]
    feature_index = feature_map[feature_name]

    threshold = float(np.float32(tree["split_condition"]))

    yes_path = current_path + [{
        "feature_index": feature_index,
        "feature_name": feature_name,
        "threshold": threshold,
        "direction": "less"
    }]

    no_path = current_path + [{
        "feature_index": feature_index,
        "feature_name": feature_name,
        "threshold": threshold,
        "direction": "greater_equal"
    }]

    results = []

    results.extend(
        extract_leaf_paths_float32(tree["children"][0], yes_path)
    )

    results.extend(
        extract_leaf_paths_float32(tree["children"][1], no_path)
    )

    return results


leaf_paths = []

for tree_id, tree_json in enumerate(tree_dumps):
    tree = json.loads(tree_json)

    paths = extract_leaf_paths_float32(tree)

    for leaf in paths:
        leaf["tree_id"] = tree_id

    leaf_paths.append(paths)

print("Float32 Leaf Path Extraction")
print("-" * 45)
print("Trees:", len(leaf_paths))
print("Total leaves:", sum(len(x) for x in leaf_paths))
print("Original leaves:", sum(
    1 for tree in tree_dumps
    for node in [json.loads(tree)]
))
print("Threshold type:",
      type(leaf_paths[0][0]["path"][0]["threshold"]).__name__)


# CELL NUMBER: 30
# Step 25: Validate Float32 Leaf Paths Against XGBoost

new_mismatch_rows = []
total_checked = 0

for tree_id, tree_json in enumerate(tree_dumps):
    tree = json.loads(tree_json)

    actual_leaf_id = int(xgb_leaf_ids[tree_id])

    matching_paths = []

    for leaf in leaf_paths[tree_id]:
        path_satisfied = True

        for condition in leaf["path"]:
            j = condition["feature_index"]
            threshold = np.float32(condition["threshold"])
            value = np.float32(milp_array[0, j])

            if condition["direction"] == "less":
                if not value < threshold:
                    path_satisfied = False
                    break
            else:
                if not value >= threshold:
                    path_satisfied = False
                    break

        if path_satisfied:
            matching_paths.append(leaf)

    total_checked += 1

    if len(matching_paths) != 1:
        new_mismatch_rows.append({
            "tree_id": tree_id,
            "matching_paths": len(matching_paths),
            "xgboost_leaf": actual_leaf_id
        })
    elif matching_paths[0]["leaf_id"] != actual_leaf_id:
        new_mismatch_rows.append({
            "tree_id": tree_id,
            "matching_paths": 1,
            "milp_path_leaf": matching_paths[0]["leaf_id"],
            "xgboost_leaf": actual_leaf_id
        })

print("Float32 Path Validation")
print("-" * 45)
print("Trees checked:", total_checked)
print("Mismatching trees:", len(new_mismatch_rows))
print("Matching trees:", total_checked - len(new_mismatch_rows))

if new_mismatch_rows:
    display(pd.DataFrame(new_mismatch_rows))
else:
    print("All tree paths match XGBoost.")


# CELL NUMBER: 31
# Step 26: Rebuild MILP with Corrected Float32 Leaf Paths

from ortools.linear_solver import pywraplp

sample_index = 0

solver = pywraplp.Solver.CreateSolver("SCIP")
assert solver is not None, "SCIP solver is unavailable."

solver.SetTimeLimit(60000)

# Feature variables
x_vars = []

for j in range(X_test.shape[1]):
    lb = float(lower_bounds[sample_index, j])
    ub = float(upper_bounds[sample_index, j])

    x_vars.append(
        solver.NumVar(lb, ub, f"x_{j}")
    )

# Reachable leaves using corrected paths
reachable_leaves = []

for tree_id, tree_leaves in enumerate(leaf_paths):
    tree_reachable = []

    for leaf in tree_leaves:
        reachable = True

        for condition in leaf["path"]:
            j = condition["feature_index"]
            threshold = float(condition["threshold"])

            lb = float(lower_bounds[sample_index, j])
            ub = float(upper_bounds[sample_index, j])

            if condition["direction"] == "less":
                if lb >= threshold:
                    reachable = False
                    break
            else:
                if ub < threshold:
                    reachable = False
                    break

        if reachable:
            tree_reachable.append(leaf)

    reachable_leaves.append(tree_reachable)

# Binary variables for reachable leaves
z_vars = {}
for tree_id, tree_leaves in enumerate(reachable_leaves):
    for leaf in tree_leaves:
        z_vars[(tree_id, leaf["leaf_id"])] = solver.BoolVar(
            f"z_{tree_id}_{leaf['leaf_id']}"
        )

# Exactly one leaf per tree
for tree_id, tree_leaves in enumerate(reachable_leaves):
    solver.Add(
        solver.Sum([
            z_vars[(tree_id, leaf["leaf_id"])]
            for leaf in tree_leaves
        ]) == 1
    )

# Shared feature constraints using Big-M
for tree_id, tree_leaves in enumerate(reachable_leaves):
    for leaf in tree_leaves:
        z = z_vars[(tree_id, leaf["leaf_id"])]

        for condition in leaf["path"]:
            j = condition["feature_index"]
            threshold = float(condition["threshold"])

            lb = float(lower_bounds[sample_index, j])
            ub = float(upper_bounds[sample_index, j])

            M = max(0.0, ub - lb)

            if condition["direction"] == "less":
                # Approximation of strict inequality
                delta = 1e-7
                solver.Add(
                    x_vars[j] <= threshold - delta + M * (1 - z)
                )
            else:
                solver.Add(
                    x_vars[j] >= threshold - M * (1 - z)
                )

# Feasibility objective
solver.Minimize(0)

status = solver.Solve()

status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

print("Corrected MILP Results")
print("-" * 45)
print("Solver status:", status_names.get(status, str(status)))
print("Input variables:", len(x_vars))
print("Binary leaf variables:", len(z_vars))
print("Tree constraints:", len(reachable_leaves))
print("Reachable leaves:", sum(len(x) for x in reachable_leaves))
print("Feasible:", status in [
    pywraplp.Solver.OPTIMAL,
    pywraplp.Solver.FEASIBLE
])


# CELL NUMBER: 32
# Step 27: Validate Corrected MILP Solution Against XGBoost

corrected_milp_input = np.array(
    [var.solution_value() for var in x_vars],
    dtype=np.float32
).reshape(1, -1)

corrected_selected_leaves = []

for tree_id, tree_leaves in enumerate(reachable_leaves):
    selected = []

    for leaf in tree_leaves:
        z = z_vars[(tree_id, leaf["leaf_id"])]

        if z.solution_value() > 0.5:
            selected.append(leaf)

    if len(selected) != 1:
        raise ValueError(
            f"Tree {tree_id}: expected exactly one selected leaf, "
            f"found {len(selected)}"
        )

    corrected_selected_leaves.append(selected[0])

# Actual XGBoost leaf IDs
corrected_dmatrix = xgb.DMatrix(
    pd.DataFrame(
        corrected_milp_input,
        columns=list(X.columns)
    )
)

actual_leaf_ids = booster.predict(
    corrected_dmatrix,
    pred_leaf=True
).reshape(-1).astype(int)

# Compare selected leaves with actual leaves
leaf_mismatches = []

for tree_id, selected_leaf in enumerate(corrected_selected_leaves):
    if selected_leaf["leaf_id"] != actual_leaf_ids[tree_id]:
        leaf_mismatches.append({
            "tree_id": tree_id,
            "MILP_leaf": selected_leaf["leaf_id"],
            "XGBoost_leaf": int(actual_leaf_ids[tree_id])
        })

# Compare reconstructed margin
selected_leaf_sum = sum(
    leaf["leaf_value"]
    for leaf in corrected_selected_leaves
)

actual_margin = float(
    booster.predict(
        corrected_dmatrix,
        output_margin=True
    )[0]
)

reconstructed_margin = corrected_base_margin + selected_leaf_sum

print("Corrected MILP Validation")
print("-" * 50)
print("MILP input within bounds:",
      bool(np.all(corrected_milp_input[0] >= lower_bounds[0]) and
           np.all(corrected_milp_input[0] <= upper_bounds[0])))
print("Selected leaves:", len(corrected_selected_leaves))
print("Matching leaves:", 50 - len(leaf_mismatches))
print("Mismatching leaves:", len(leaf_mismatches))
print("Original XGBoost margin:", actual_margin)
print("Reconstructed margin:", reconstructed_margin)
print("Margin error:", abs(actual_margin - reconstructed_margin))

if leaf_mismatches:
    display(pd.DataFrame(leaf_mismatches))


# CELL NUMBER: 33
# Step 28: Diagnose MILP Bound Violations

milp_input_float64 = np.array(
    [var.solution_value() for var in x_vars],
    dtype=np.float64
)

milp_input_float32 = milp_input_float64.astype(np.float32)

lb = lower_bounds[0].astype(np.float64)
ub = upper_bounds[0].astype(np.float64)

below_indices = np.where(milp_input_float64 < lb)[0]
above_indices = np.where(milp_input_float64 > ub)[0]

print("MILP Bound Diagnosis")
print("-" * 50)

print("Float64 within bounds:",
      bool(np.all(milp_input_float64 >= lb) and
           np.all(milp_input_float64 <= ub)))

print("Float32 within bounds:",
      bool(np.all(milp_input_float32 >= lb) and
           np.all(milp_input_float32 <= ub)))

print("Violations below lower bounds:", len(below_indices))
print("Violations above upper bounds:", len(above_indices))

print("Maximum lower-bound violation:",
      float(np.max(np.maximum(lb - milp_input_float64, 0))))

print("Maximum upper-bound violation:",
      float(np.max(np.maximum(milp_input_float64 - ub, 0))))

if len(below_indices) > 0 or len(above_indices) > 0:
    violation_indices = np.unique(
        np.concatenate([below_indices, above_indices])
    )

    violation_df = pd.DataFrame({
        "feature": [X.columns[j] for j in violation_indices],
        "MILP_float64": milp_input_float64[violation_indices],
        "MILP_float32": milp_input_float32[violation_indices],
        "lower_bound": lb[violation_indices],
        "upper_bound": ub[violation_indices]
    })

    display(violation_df)


# CELL NUMBER: 34
# Step 29: Analyze Float32 Conversion Error

conversion_error = np.abs(
    milp_input_float32.astype(np.float64) -
    milp_input_float64
)

print("Float32 Conversion Analysis")
print("-" * 50)
print("Maximum conversion error:",
      float(np.max(conversion_error)))
print("Mean conversion error:",
      float(np.mean(conversion_error)))
print("Features changed after conversion:",
      int(np.sum(conversion_error > 0)))

print("Float64 minimum:", float(np.min(milp_input_float64)))
print("Float64 maximum:", float(np.max(milp_input_float64)))

print("Float32 values outside original bounds:",
      int(np.sum(milp_input_float32.astype(np.float64) < lb) +
          np.sum(milp_input_float32.astype(np.float64) > ub)))

conversion_df = pd.DataFrame({
    "feature": X.columns,
    "float64": milp_input_float64,
    "float32": milp_input_float32,
    "lower_bound": lb,
    "upper_bound": ub,
    "conversion_error": conversion_error
})

display(
    conversion_df.sort_values(
        "conversion_error", ascending=False
    ).head(10)
)


# CELL NUMBER: 35
# Step 30: Check Bounds in XGBoost Float32 Input Space

lb32 = lb.astype(np.float32)
ub32 = ub.astype(np.float32)

# Compare the actual float32 model input against float32 bounds
below32 = milp_input_float32 < lb32
above32 = milp_input_float32 > ub32

print("Float32 Bound Validation")
print("-" * 50)
print("Lower-bound violations:", int(np.sum(below32)))
print("Upper-bound violations:", int(np.sum(above32)))
print("All float32 bounds valid:",
      bool(np.all(~below32) and np.all(~above32)))

# Inspect all affected features
affected = np.where(below32 | above32)[0]

if len(affected) > 0:
    display(pd.DataFrame({
        "feature": [X.columns[j] for j in affected],
        "milp_float32": milp_input_float32[affected],
        "lower_float32": lb32[affected],
        "upper_float32": ub32[affected],
        "lower_float64": lb[affected],
        "upper_float64": ub[affected]
    }))


# CELL NUMBER: 36
# Step 31: Final Float32 MILP Validation

final_dmatrix = xgb.DMatrix(
    pd.DataFrame(
        milp_input_float32.reshape(1, -1),
        columns=list(X.columns)
    )
)

final_leaf_ids = booster.predict(
    final_dmatrix,
    pred_leaf=True
).reshape(-1).astype(int)

final_margin = float(
    booster.predict(
        final_dmatrix,
        output_margin=True
    )[0]
)

selected_leaf_ids = np.array([
    leaf["leaf_id"] for leaf in corrected_selected_leaves
])

leaf_match_count = int(
    np.sum(final_leaf_ids == selected_leaf_ids)
)

final_leaf_sum = sum(
    leaf["leaf_value"]
    for leaf in corrected_selected_leaves
)

final_reconstructed_margin = (
    corrected_base_margin + final_leaf_sum
)

final_margin_error = abs(
    final_margin - final_reconstructed_margin
)

print("Final Float32 MILP Validation")
print("-" * 50)
print("Input within float32 bounds:", 
      bool(np.all(milp_input_float32 >= lb32) and
           np.all(milp_input_float32 <= ub32)))
print("Matching leaves:", leaf_match_count, "/ 50")
print("Mismatching leaves:", 50 - leaf_match_count)
print("XGBoost margin:", final_margin)
print("Reconstructed margin:", final_reconstructed_margin)
print("Margin error:", final_margin_error)
print("Leaf validation:",
      "PASS" if leaf_match_count == 50 else "FAIL")
print("Margin validation:",
      "PASS" if final_margin_error < 1e-5 else "FAIL")


# CELL NUMBER: 37
# Step 32: Determine Original and MILP Input Predictions

original_sample = X_test.iloc[0:1]

original_prediction = int(
    booster.predict(
        xgb.DMatrix(original_sample),
        output_margin=False
    )[0] >= 0.5
)

milp_prediction = int(
    final_margin >= 0
)

print("Prediction Comparison")
print("-" * 50)
print("Original XGBoost prediction:", original_prediction)
print("MILP input prediction:", milp_prediction)
print("Original class:",
      "Malignant" if original_prediction == 0 else "Benign")
print("MILP input class:",
      "Malignant" if milp_prediction == 0 else "Benign")
print("Class changed:",
      original_prediction != milp_prediction)
print("Original sample margin:",
      float(booster.predict(
          xgb.DMatrix(original_sample),
          output_margin=True
      )[0]))
print("MILP input margin:", final_margin)


# CELL NUMBER: 38
# Step 33: Check Whether a Class-Changing Leaf Assignment Exists

from ortools.linear_solver import pywraplp

sample_index = 0

attack_solver = pywraplp.Solver.CreateSolver("SCIP")
assert attack_solver is not None

attack_solver.SetTimeLimit(60000)

# Feature variables
attack_x = []

for j in range(X_test.shape[1]):
    attack_x.append(
        attack_solver.NumVar(
            float(lower_bounds[sample_index, j]),
            float(upper_bounds[sample_index, j]),
            f"attack_x_{j}"
        )
    )

# Reachable leaves using float32 thresholds
attack_reachable = []

for tree_id, tree_leaves in enumerate(leaf_paths):
    current = []

    for leaf in tree_leaves:
        reachable = True

        for condition in leaf["path"]:
            j = condition["feature_index"]
            threshold = float(condition["threshold"])

            lb_value = float(lower_bounds[sample_index, j])
            ub_value = float(upper_bounds[sample_index, j])

            if condition["direction"] == "less":
                if lb_value >= threshold:
                    reachable = False
                    break
            else:
                if ub_value < threshold:
                    reachable = False
                    break

        if reachable:
            current.append(leaf)

    attack_reachable.append(current)

# Binary leaf variables
attack_z = {}

for tree_id, leaves in enumerate(attack_reachable):
    for leaf in leaves:
        attack_z[(tree_id, leaf["leaf_id"])] = (
            attack_solver.BoolVar(
                f"attack_z_{tree_id}_{leaf['leaf_id']}"
            )
        )

# Exactly one leaf per tree
for tree_id, leaves in enumerate(attack_reachable):
    attack_solver.Add(
        attack_solver.Sum([
            attack_z[(tree_id, leaf["leaf_id"])]
            for leaf in leaves
        ]) == 1
    )

# Shared feature constraints
for tree_id, leaves in enumerate(attack_reachable):
    for leaf in leaves:
        z = attack_z[(tree_id, leaf["leaf_id"])]

        for condition in leaf["path"]:
            j = condition["feature_index"]
            threshold = float(condition["threshold"])

            lb_value = float(lower_bounds[sample_index, j])
            ub_value = float(upper_bounds[sample_index, j])

            if condition["direction"] == "less":
                delta = 1e-7
                M = max(0.0, ub_value - threshold + delta)

                attack_solver.Add(
                    attack_x[j] <=
                    threshold - delta + M * (1 - z)
                )
            else:
                M = max(0.0, threshold - lb_value)

                attack_solver.Add(
                    attack_x[j] >=
                    threshold - M * (1 - z)
                )

# Class-changing condition:
# XGBoost binary prediction changes from class 0 to class 1
# when the raw margin is >= 0.
attack_margin = (
    corrected_base_margin +
    attack_solver.Sum([
        leaf["leaf_value"] * attack_z[
            (tree_id, leaf["leaf_id"])
        ]
        for tree_id, leaves in enumerate(attack_reachable)
        for leaf in leaves
    ])
)

attack_solver.Add(attack_margin >= 0)

attack_solver.Minimize(0)

attack_status = attack_solver.Solve()

status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

print("Class-Change MILP Results")
print("-" * 50)
print("Solver status:",
      status_names.get(attack_status, str(attack_status)))
print("Input variables:", len(attack_x))
print("Binary leaf variables:", len(attack_z))
print("Tree constraints:", len(attack_reachable))
print("Class-change condition: margin >= 0")


# CELL NUMBER: 39
# Step 34: Analyze Original Sample Margin and Decision Boundary

original_margin = float(
    booster.predict(
        xgb.DMatrix(X_test.iloc[[0]]),
        output_margin=True
    )[0]
)

original_probability = float(
    booster.predict(
        xgb.DMatrix(X_test.iloc[[0]]),
        output_margin=False
    )[0]
)

print("Original Sample Decision Analysis")
print("-" * 50)
print("Original margin:", original_margin)
print("Original probability:", original_probability)
print("Distance to margin boundary:", abs(original_margin))
print("Required margin change:", -original_margin)
print("Original class:",
      "Malignant" if original_margin < 0 else "Benign")
print("Class-change threshold: margin >= 0")


# CELL NUMBER: 40
# Step 35: Diagnostic MILP Without Class-Change Constraint

diagnostic_solver = pywraplp.Solver.CreateSolver("SCIP")
assert diagnostic_solver is not None

diagnostic_solver.SetTimeLimit(60000)

diagnostic_x = []

for j in range(X_test.shape[1]):
    diagnostic_x.append(
        diagnostic_solver.NumVar(
            float(lower_bounds[0, j]),
            float(upper_bounds[0, j]),
            f"diag_x_{j}"
        )
    )

diagnostic_z = {}

for tree_id, leaves in enumerate(attack_reachable):
    for leaf in leaves:
        diagnostic_z[(tree_id, leaf["leaf_id"])] = (
            diagnostic_solver.BoolVar(
                f"diag_z_{tree_id}_{leaf['leaf_id']}"
            )
        )

for tree_id, leaves in enumerate(attack_reachable):
    diagnostic_solver.Add(
        diagnostic_solver.Sum([
            diagnostic_z[(tree_id, leaf["leaf_id"])]
            for leaf in leaves
        ]) == 1
    )

for tree_id, leaves in enumerate(attack_reachable):
    for leaf in leaves:
        z = diagnostic_z[(tree_id, leaf["leaf_id"])]

        for condition in leaf["path"]:
            j = condition["feature_index"]
            threshold = float(condition["threshold"])

            lb_value = float(lower_bounds[0, j])
            ub_value = float(upper_bounds[0, j])

            if condition["direction"] == "less":
                delta = 1e-7
                M = max(0.0, ub_value - threshold + delta)

                diagnostic_solver.Add(
                    diagnostic_x[j] <=
                    threshold - delta + M * (1 - z)
                )
            else:
                M = max(0.0, threshold - lb_value)

                diagnostic_solver.Add(
                    diagnostic_x[j] >=
                    threshold - M * (1 - z)
                )

diagnostic_solver.Minimize(0)

diagnostic_status = diagnostic_solver.Solve()

print("Diagnostic MILP Results")
print("-" * 50)
print("Solver status:",
      status_names.get(diagnostic_status, str(diagnostic_status)))
print("Class-change constraint: NOT INCLUDED")
print("Tree constraints:", len(attack_reachable))
print("Binary variables:", len(diagnostic_z))


# CELL NUMBER: 41
# Step 36: Compute Minimum and Maximum Reachable Margins

def solve_margin_extreme(objective_sense):
    solver = pywraplp.Solver.CreateSolver("SCIP")
    assert solver is not None

    solver.SetTimeLimit(60000)

    z = {}

    for tree_id, leaves in enumerate(attack_reachable):
        for leaf in leaves:
            z[(tree_id, leaf["leaf_id"])] = solver.BoolVar(
                f"extreme_z_{tree_id}_{leaf['leaf_id']}"
            )

    for tree_id, leaves in enumerate(attack_reachable):
        solver.Add(
            solver.Sum([
                z[(tree_id, leaf["leaf_id"])]
                for leaf in leaves
            ]) == 1
        )

    for tree_id, leaves in enumerate(attack_reachable):
        for leaf in leaves:
            selected = z[(tree_id, leaf["leaf_id"])]

            for condition in leaf["path"]:
                j = condition["feature_index"]
                threshold = float(condition["threshold"])
                lb_value = float(lower_bounds[0, j])
                ub_value = float(upper_bounds[0, j])

                if condition["direction"] == "less":
                    delta = 1e-7
                    M = max(0.0, ub_value - threshold + delta)
                    solver.Add(
                        diagnostic_x[j] <=
                        threshold - delta + M * (1 - selected)
                    )
                else:
                    M = max(0.0, threshold - lb_value)
                    solver.Add(
                        diagnostic_x[j] >=
                        threshold - M * (1 - selected)
                    )

    margin_expr = (
        corrected_base_margin +
        solver.Sum([
            leaf["leaf_value"] * z[(tree_id, leaf["leaf_id"])]
            for tree_id, leaves in enumerate(attack_reachable)
            for leaf in leaves
        ])
    )

    if objective_sense == "min":
        solver.Minimize(margin_expr)
    else:
        solver.Maximize(margin_expr)

    status = solver.Solve()

    if status not in (pywraplp.Solver.OPTIMAL,
                      pywraplp.Solver.FEASIBLE):
        return status_names.get(status, str(status)), None

    return status_names.get(status, str(status)), margin_expr.solution_value()

# Create independent feature variables for each optimization
# The path constraints are rebuilt in the helper below.
def solve_margin_extreme_clean(objective_sense):
    solver = pywraplp.Solver.CreateSolver("SCIP")
    assert solver is not None
    solver.SetTimeLimit(60000)

    x = [
        solver.NumVar(
            float(lower_bounds[0, j]),
            float(upper_bounds[0, j]),
            f"x_{j}"
        )
        for j in range(X_test.shape[1])
    ]

    z = {}
    for tree_id, leaves in enumerate(attack_reachable):
        for leaf in leaves:
            z[(tree_id, leaf["leaf_id"])] = solver.BoolVar(
                f"z_{tree_id}_{leaf['leaf_id']}"
            )

    for tree_id, leaves in enumerate(attack_reachable):
        solver.Add(solver.Sum([
            z[(tree_id, leaf["leaf_id"])] for leaf in leaves
        ]) == 1)

    for tree_id, leaves in enumerate(attack_reachable):
        for leaf in leaves:
            selected = z[(tree_id, leaf["leaf_id"])]

            for condition in leaf["path"]:
                j = condition["feature_index"]
                t = float(condition["threshold"])
                lo = float(lower_bounds[0, j])
                hi = float(upper_bounds[0, j])

                if condition["direction"] == "less":
                    delta = 1e-7
                    M = max(0.0, hi - t + delta)
                    solver.Add(x[j] <= t - delta + M * (1 - selected))
                else:
                    M = max(0.0, t - lo)
                    solver.Add(x[j] >= t - M * (1 - selected))

    margin = corrected_base_margin + solver.Sum([
        leaf["leaf_value"] * z[(tree_id, leaf["leaf_id"])]
        for tree_id, leaves in enumerate(attack_reachable)
        for leaf in leaves
    ])

    if objective_sense == "min":
        solver.Minimize(margin)
    else:
        solver.Maximize(margin)

    status = solver.Solve()

    if status not in (pywraplp.Solver.OPTIMAL,
                      pywraplp.Solver.FEASIBLE):
        return status_names.get(status, str(status)), None

    return status_names.get(status, str(status)), float(margin.solution_value())

min_status, min_margin = solve_margin_extreme_clean("min")
max_status, max_margin = solve_margin_extreme_clean("max")

print("Margin Optimization Results")
print("-" * 50)
print("Minimum solver status:", min_status)
print("Minimum reachable margin:", min_margin)
print("Maximum solver status:", max_status)
print("Maximum reachable margin:", max_margin)
print("Class-change boundary: 0.0")


# CELL NUMBER: 42
# Step 37: Rebuild Max-Margin MILP and Validate with XGBoost

max_solver = pywraplp.Solver.CreateSolver("SCIP")
assert max_solver is not None
max_solver.SetTimeLimit(60000)

max_x = [
    max_solver.NumVar(
        float(lower_bounds[0, j]),
        float(upper_bounds[0, j]),
        f"max_x_{j}"
    )
    for j in range(X_test.shape[1])
]

max_z = {}

for tree_id, leaves in enumerate(attack_reachable):
    for leaf in leaves:
        max_z[(tree_id, leaf["leaf_id"])] = max_solver.BoolVar(
            f"max_z_{tree_id}_{leaf['leaf_id']}"
        )

for tree_id, leaves in enumerate(attack_reachable):
    max_solver.Add(
        max_solver.Sum([
            max_z[(tree_id, leaf["leaf_id"])]
            for leaf in leaves
        ]) == 1
    )

for tree_id, leaves in enumerate(attack_reachable):
    for leaf in leaves:
        z = max_z[(tree_id, leaf["leaf_id"])]

        for condition in leaf["path"]:
            j = condition["feature_index"]
            t = float(condition["threshold"])
            lo = float(lower_bounds[0, j])
            hi = float(upper_bounds[0, j])

            if condition["direction"] == "less":
                delta = 1e-7
                M = max(0.0, hi - t + delta)
                max_solver.Add(
                    max_x[j] <= t - delta + M * (1 - z)
                )
            else:
                M = max(0.0, t - lo)
                max_solver.Add(
                    max_x[j] >= t - M * (1 - z)
                )

max_margin_expr = corrected_base_margin + max_solver.Sum([
    leaf["leaf_value"] * max_z[(tree_id, leaf["leaf_id"])]
    for tree_id, leaves in enumerate(attack_reachable)
    for leaf in leaves
])

max_solver.Maximize(max_margin_expr)
max_status = max_solver.Solve()

if max_status not in (
    pywraplp.Solver.OPTIMAL,
    pywraplp.Solver.FEASIBLE
):
    print("Maximum-margin optimization failed:",
          status_names.get(max_status, str(max_status)))
else:
    max_input64 = np.array(
        [v.solution_value() for v in max_x],
        dtype=np.float64
    )
    max_input32 = max_input64.astype(np.float32)

    selected_max_leaves = []

    for tree_id, leaves in enumerate(attack_reachable):
        selected = [
            leaf for leaf in leaves
            if max_z[(tree_id, leaf["leaf_id"])].solution_value() > 0.5
        ]
        if len(selected) != 1:
            raise ValueError(f"Invalid leaf selection in tree {tree_id}")
        selected_max_leaves.append(selected[0])

    max_dmatrix = xgb.DMatrix(
        pd.DataFrame(max_input32.reshape(1, -1), columns=list(X.columns))
    )

    actual_max_margin = float(
        booster.predict(max_dmatrix, output_margin=True)[0]
    )

    actual_max_leaves = booster.predict(
        max_dmatrix, pred_leaf=True
    ).reshape(-1).astype(int)

    selected_max_ids = np.array([
        leaf["leaf_id"] for leaf in selected_max_leaves
    ])

    print("Maximum-Margin Validation")
    print("-" * 50)
    print("Solver status:",
          status_names.get(max_status, str(max_status)))
    print("Input within float32 bounds:",
          bool(np.all(max_input32 >= lb32) and
               np.all(max_input32 <= ub32)))
    print("MILP maximum margin:", float(max_margin_expr.solution_value()))
    print("Actual XGBoost margin:", actual_max_margin)
    print("Margin error:",
          abs(float(max_margin_expr.solution_value()) - actual_max_margin))
    print("Matching leaves:",
          int(np.sum(actual_max_leaves == selected_max_ids)), "/ 50")
    print("Class changed:",
          actual_max_margin >= 0)


# CELL NUMBER: 43
# Step 38: Rebuild Minimum-Margin MILP and Validate with XGBoost

min_solver = pywraplp.Solver.CreateSolver("SCIP")
assert min_solver is not None
min_solver.SetTimeLimit(60000)

min_x = [
    min_solver.NumVar(
        float(lower_bounds[0, j]),
        float(upper_bounds[0, j]),
        f"min_x_{j}"
    )
    for j in range(X_test.shape[1])
]

min_z = {}

for tree_id, leaves in enumerate(attack_reachable):
    for leaf in leaves:
        min_z[(tree_id, leaf["leaf_id"])] = min_solver.BoolVar(
            f"min_z_{tree_id}_{leaf['leaf_id']}"
        )

for tree_id, leaves in enumerate(attack_reachable):
    min_solver.Add(
        min_solver.Sum([
            min_z[(tree_id, leaf["leaf_id"])]
            for leaf in leaves
        ]) == 1
    )

for tree_id, leaves in enumerate(attack_reachable):
    for leaf in leaves:
        z = min_z[(tree_id, leaf["leaf_id"])]

        for condition in leaf["path"]:
            j = condition["feature_index"]
            t = float(condition["threshold"])
            lo = float(lower_bounds[0, j])
            hi = float(upper_bounds[0, j])

            if condition["direction"] == "less":
                delta = 1e-7
                M = max(0.0, hi - t + delta)
                min_solver.Add(
                    min_x[j] <= t - delta + M * (1 - z)
                )
            else:
                M = max(0.0, t - lo)
                min_solver.Add(
                    min_x[j] >= t - M * (1 - z)
                )

min_margin_expr = corrected_base_margin + min_solver.Sum([
    leaf["leaf_value"] * min_z[(tree_id, leaf["leaf_id"])]
    for tree_id, leaves in enumerate(attack_reachable)
    for leaf in leaves
])

min_solver.Minimize(min_margin_expr)
min_status = min_solver.Solve()

if min_status not in (
    pywraplp.Solver.OPTIMAL,
    pywraplp.Solver.FEASIBLE
):
    print("Minimum-margin optimization failed:",
          status_names.get(min_status, str(min_status)))
else:
    min_input64 = np.array(
        [v.solution_value() for v in min_x],
        dtype=np.float64
    )
    min_input32 = min_input64.astype(np.float32)

    selected_min_leaves = []

    for tree_id, leaves in enumerate(attack_reachable):
        selected = [
            leaf for leaf in leaves
            if min_z[(tree_id, leaf["leaf_id"])].solution_value() > 0.5
        ]
        if len(selected) != 1:
            raise ValueError(f"Invalid leaf selection in tree {tree_id}")
        selected_min_leaves.append(selected[0])

    min_dmatrix = xgb.DMatrix(
        pd.DataFrame(min_input32.reshape(1, -1), columns=list(X.columns))
    )

    actual_min_margin = float(
        booster.predict(min_dmatrix, output_margin=True)[0]
    )

    actual_min_leaves = booster.predict(
        min_dmatrix, pred_leaf=True
    ).reshape(-1).astype(int)

    selected_min_ids = np.array([
        leaf["leaf_id"] for leaf in selected_min_leaves
    ])

    print("Minimum-Margin Validation")
    print("-" * 50)
    print("Solver status:",
          status_names.get(min_status, str(min_status)))
    print("Input within float32 bounds:",
          bool(np.all(min_input32 >= lb32) and
               np.all(min_input32 <= ub32)))
    print("MILP minimum margin:", float(min_margin_expr.solution_value()))
    print("Actual XGBoost margin:", actual_min_margin)
    print("Margin error:",
          abs(float(min_margin_expr.solution_value()) - actual_min_margin))
    print("Matching leaves:",
          int(np.sum(actual_min_leaves == selected_min_ids)), "/ 50")
    print("Class changed:",
          actual_min_margin >= 0)


# CELL NUMBER: 44
# Step 39: Prepare 10 Test Samples for Robustness Evaluation

NUM_EVAL_SAMPLES = 10
EVAL_SAMPLE_INDICES = list(range(NUM_EVAL_SAMPLES))

assert len(X_test) >= NUM_EVAL_SAMPLES

evaluation_samples = X_test.iloc[EVAL_SAMPLE_INDICES].copy()

evaluation_lower_bounds = (
    evaluation_samples.to_numpy(dtype=np.float64) - EPSILON
)

evaluation_upper_bounds = (
    evaluation_samples.to_numpy(dtype=np.float64) + EPSILON
)

print("Evaluation Dataset Preparation")
print("-" * 50)
print("Dataset: Breast Cancer Wisconsin")
print("Total test samples:", len(X_test))
print("Selected evaluation samples:", len(evaluation_samples))
print("Number of features:", evaluation_samples.shape[1])
print("Epsilon:", EPSILON)
print("Lower bounds shape:", evaluation_lower_bounds.shape)
print("Upper bounds shape:", evaluation_upper_bounds.shape)
print(
    "All bounds valid:",
    bool(np.all(evaluation_lower_bounds <= evaluation_upper_bounds))
)
print(
    "All original samples inside bounds:",
    bool(np.all(
        (evaluation_samples.to_numpy() >= evaluation_lower_bounds) &
        (evaluation_samples.to_numpy() <= evaluation_upper_bounds)
    ))
)


# CELL NUMBER: 45
# Step 40: Record Original Predictions for 10 Evaluation Samples

eval_dmatrix = xgb.DMatrix(evaluation_samples)

eval_margins = booster.predict(
    eval_dmatrix,
    output_margin=True
)

eval_probabilities = booster.predict(
    eval_dmatrix,
    output_margin=False
)

eval_predictions = (eval_margins >= 0).astype(int)

evaluation_baseline_df = pd.DataFrame({
    "sample_index": EVAL_SAMPLE_INDICES,
    "true_label": y_test.iloc[EVAL_SAMPLE_INDICES].to_numpy(),
    "predicted_class": eval_predictions,
    "probability": eval_probabilities,
    "original_margin": eval_margins,
    "predicted_label": [
        "Benign" if p == 1 else "Malignant"
        for p in eval_predictions
    ]
})

display(evaluation_baseline_df)

print("Baseline Accuracy:",
      accuracy_score(
          y_test.iloc[EVAL_SAMPLE_INDICES],
          eval_predictions
      ))
print("Malignant predictions:",
      int(np.sum(eval_predictions == 0)))
print("Benign predictions:",
      int(np.sum(eval_predictions == 1)))


# CELL NUMBER: 46
# Step 41: Construct Inward-Rounded Float32 Bounds

def ceil_float32(value):
    result = np.float32(value)
    if float(result) < float(value):
        result = np.nextafter(
            result, np.float32(np.inf)
        )
    return result

def floor_float32(value):
    result = np.float32(value)
    if float(result) > float(value):
        result = np.nextafter(
            result, np.float32(-np.inf)
        )
    return result

evaluation_lower_bounds_f32 = np.vectorize(
    ceil_float32
)(evaluation_lower_bounds)

evaluation_upper_bounds_f32 = np.vectorize(
    floor_float32
)(evaluation_upper_bounds)

evaluation_samples_f32 = evaluation_samples.to_numpy(
    dtype=np.float32
)

lower_ok = np.all(
    evaluation_lower_bounds_f32 <= evaluation_upper_bounds_f32
)

samples_inside = np.all(
    (evaluation_samples_f32 >= evaluation_lower_bounds_f32) &
    (evaluation_samples_f32 <= evaluation_upper_bounds_f32)
)

print("Float32 Bound Preparation")
print("-" * 50)
print("Lower bounds shape:", evaluation_lower_bounds_f32.shape)
print("Upper bounds shape:", evaluation_upper_bounds_f32.shape)
print("All bounds valid:", bool(lower_ok))
print("All original samples inside bounds:", bool(samples_inside))
print(
    "Minimum representable values per feature:",
    int(np.min(evaluation_lower_bounds_f32.size))
)


# CELL NUMBER: 47
# Step 42: Calculate Reachable Leaves for Evaluation Samples

def is_leaf_reachable_f32(path, sample_index):
    for condition in path:
        j = condition["feature_index"]
        threshold = np.float32(condition["threshold"])

        lower = evaluation_lower_bounds_f32[sample_index, j]
        upper = evaluation_upper_bounds_f32[sample_index, j]

        if condition["direction"] == "less":
            previous_value = np.nextafter(
                threshold, np.float32(-np.inf)
            )
            if lower > previous_value:
                return False

        else:
            if upper < threshold:
                return False

    return True


evaluation_reachable_leaves = {}

for sample_index in range(len(evaluation_samples)):
    reachable_by_tree = {}

    for tree_id, paths in enumerate(leaf_paths):
        reachable = [
            leaf for leaf in paths
            if is_leaf_reachable_f32(
                leaf["path"], sample_index
            )
        ]

        reachable_by_tree[tree_id] = reachable

    evaluation_reachable_leaves[sample_index] = reachable_by_tree


reachable_summary = []

for sample_index, trees in evaluation_reachable_leaves.items():
    counts = [len(leaves) for leaves in trees.values()]

    reachable_summary.append({
        "sample_index": sample_index,
        "total_reachable_leaves": sum(counts),
        "min_per_tree": min(counts),
        "max_per_tree": max(counts),
        "trees_without_reachable_leaf": sum(
            count == 0 for count in counts
        )
    })

reachable_summary_df = pd.DataFrame(reachable_summary)

display(reachable_summary_df)

print("Total trees:", len(leaf_paths))
print("Total evaluation samples:", len(evaluation_samples))
print(
    "All trees have at least one reachable leaf:",
    bool((reachable_summary_df["trees_without_reachable_leaf"] == 0).all())
)


# CELL NUMBER: 48
# Step 43: Validate Leaf Paths Against XGBoost for All 10 Samples

evaluation_leaf_indices = booster.predict(
    xgb.DMatrix(evaluation_samples_f32),
    pred_leaf=True
)

path_validation_results = []

for sample_index in range(len(evaluation_samples)):
    mismatches = 0

    for tree_id, paths in enumerate(leaf_paths):
        xgb_leaf_id = int(
            evaluation_leaf_indices[sample_index, tree_id]
        )

        matched_path = None

        for leaf in paths:
            if leaf["leaf_id"] == xgb_leaf_id:
                matched_path = leaf
                break

        if matched_path is None:
            mismatches += 1
            continue

        path_satisfied = True

        for condition in matched_path["path"]:
            feature_index = condition["feature_index"]
            value = evaluation_samples_f32[
                sample_index, feature_index
            ]
            threshold = np.float32(condition["threshold"])

            if condition["direction"] == "less":
                condition_ok = value < threshold
            else:
                condition_ok = value >= threshold

            if not condition_ok:
                path_satisfied = False
                break

        if not path_satisfied:
            mismatches += 1

    path_validation_results.append({
        "sample_index": sample_index,
        "trees_checked": len(leaf_paths),
        "mismatching_trees": mismatches,
        "matching_trees": len(leaf_paths) - mismatches,
        "validation_pass": mismatches == 0
    })

path_validation_df = pd.DataFrame(path_validation_results)

display(path_validation_df)

print(
    "All 10 samples passed:",
    bool(path_validation_df["validation_pass"].all())
)
print(
    "Total mismatches:",
    int(path_validation_df["mismatching_trees"].sum())
)


# CELL NUMBER: 49
# Step 43: Validate Leaf Paths Against XGBoost for All 10 Samples

evaluation_leaf_df = pd.DataFrame(
    evaluation_samples_f32,
    columns=X.columns
)

evaluation_leaf_indices = booster.predict(
    xgb.DMatrix(evaluation_leaf_df),
    pred_leaf=True
)

path_validation_results = []

for sample_index in range(len(evaluation_samples)):
    mismatches = 0

    for tree_id, paths in enumerate(leaf_paths):
        xgb_leaf_id = int(
            evaluation_leaf_indices[sample_index, tree_id]
        )

        matched_path = next(
            (
                leaf for leaf in paths
                if leaf["leaf_id"] == xgb_leaf_id
            ),
            None
        )

        if matched_path is None:
            mismatches += 1
            continue

        for condition in matched_path["path"]:
            j = condition["feature_index"]
            value = evaluation_samples_f32[sample_index, j]
            threshold = np.float32(condition["threshold"])

            if condition["direction"] == "less":
                condition_ok = value < threshold
            else:
                condition_ok = value >= threshold

            if not condition_ok:
                mismatches += 1
                break

    path_validation_results.append({
        "sample_index": sample_index,
        "trees_checked": len(leaf_paths),
        "mismatching_trees": mismatches,
        "matching_trees": len(leaf_paths) - mismatches,
        "validation_pass": mismatches == 0
    })

path_validation_df = pd.DataFrame(path_validation_results)

display(path_validation_df)

print(
    "All 10 samples passed:",
    bool(path_validation_df["validation_pass"].all())
)
print(
    "Total mismatches:",
    int(path_validation_df["mismatching_trees"].sum())
)


# CELL NUMBER: 50
# Step 44: Validate Reconstructed Margins for 10 Samples

evaluation_leaf_values = booster.predict(
    xgb.DMatrix(evaluation_leaf_df),
    pred_leaf=True
)

evaluation_tree_dump = booster.get_dump(
    dump_format="json"
)

evaluation_reconstructed_margins = []

for sample_index in range(len(evaluation_samples)):
    leaf_sum = 0.0

    for tree_id, paths in enumerate(leaf_paths):
        leaf_id = int(
            evaluation_leaf_values[sample_index, tree_id]
        )

        matched_leaf = next(
            leaf for leaf in paths
            if leaf["leaf_id"] == leaf_id
        )

        leaf_sum += matched_leaf["leaf_value"]

    reconstructed_margin = corrected_base_margin + leaf_sum

    evaluation_reconstructed_margins.append(
        reconstructed_margin
    )

evaluation_margin_errors = np.abs(
    np.array(evaluation_reconstructed_margins) -
    eval_margins
)

margin_validation_df = pd.DataFrame({
    "sample_index": EVAL_SAMPLE_INDICES,
    "xgboost_margin": eval_margins,
    "reconstructed_margin": evaluation_reconstructed_margins,
    "absolute_error": evaluation_margin_errors,
    "validation_pass": evaluation_margin_errors < 1e-5
})

display(margin_validation_df)

print("Maximum margin error:",
      float(np.max(evaluation_margin_errors)))
print("Mean margin error:",
      float(np.mean(evaluation_margin_errors)))
print("All margins validated:",
      bool(margin_validation_df["validation_pass"].all()))


# CELL NUMBER: 51
# Step 45: Define Float32-Aware MILP Builder

from ortools.linear_solver import pywraplp

def build_robustness_milp(sample_index, objective="max"):

    lb = evaluation_lower_bounds_f32[sample_index].astype(np.float64)
    ub = evaluation_upper_bounds_f32[sample_index].astype(np.float64)

    solver = pywraplp.Solver.CreateSolver("SCIP")

    if solver is None:
        raise RuntimeError("SCIP solver is unavailable.")

    x_vars = [
        solver.NumVar(lb[j], ub[j], f"x_{j}")
        for j in range(len(X.columns))
    ]

    leaf_vars = {}
    tree_constraints = []

    for tree_id, paths in enumerate(leaf_paths):

        reachable = evaluation_reachable_leaves[sample_index][tree_id]

        tree_vars = []

        for leaf in reachable:

            leaf_id = leaf["leaf_id"]
            z = solver.BoolVar(f"leaf_{tree_id}_{leaf_id}")

            leaf_vars[(tree_id, leaf_id)] = z
            tree_vars.append(z)

            for path_id, condition in enumerate(leaf["path"]):

                j = condition["feature_index"]
                threshold = np.float32(condition["threshold"])

                if condition["direction"] == "less":

                    previous_value = float(
                        np.nextafter(
                            threshold,
                            np.float32(-np.inf)
                        )
                    )

                    big_m = max(0.0, ub[j] - previous_value)

                    solver.Add(
                        x_vars[j] <= previous_value +
                        big_m * (1 - z)
                    )

                else:

                    threshold_value = float(threshold)
                    big_m = max(0.0, threshold_value - lb[j])

                    solver.Add(
                        x_vars[j] >= threshold_value -
                        big_m * (1 - z)
                    )

        constraint = solver.Constraint(1, 1)

        for z in tree_vars:
            constraint.SetCoefficient(z, 1)

        tree_constraints.append(constraint)

    margin_expr = solver.Objective()

    for (tree_id, leaf_id), z in leaf_vars.items():

        leaf = next(
            item for item in leaf_paths[tree_id]
            if item["leaf_id"] == leaf_id
        )

        margin_expr.SetCoefficient(z, leaf["leaf_value"])

    margin_expr.SetOffset(float(corrected_base_margin))

    if objective == "max":
        margin_expr.SetMaximization()
    elif objective == "min":
        margin_expr.SetMinimization()
    else:
        raise ValueError("objective must be 'max' or 'min'")

    return solver, x_vars, leaf_vars


print("MILP builder created successfully.")
print("Float32-aware split boundaries: enabled")
print("Evaluation samples:", len(evaluation_samples))
print("Trees per sample:", len(leaf_paths))
print("Objective support: min / max")


# CELL NUMBER: 52
# Step 46: Test MILP Optimization on Sample 0

test_solver, test_x_vars, test_leaf_vars = build_robustness_milp(
    sample_index=0,
    objective="max"
)

test_solver.SetTimeLimit(60000)

test_status = test_solver.Solve()

status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

print("MILP Test - Sample 0")
print("-" * 50)
print("Solver status:", status_names.get(test_status, "UNKNOWN"))
print("Input variables:", len(test_x_vars))
print("Binary leaf variables:", len(test_leaf_vars))
print("Selected leaves:",
      sum(1 for v in test_leaf_vars.values() if v.solution_value() > 0.5)
      if test_status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]
      else "N/A")

if test_status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:
    test_max_margin = (
        test_solver.Objective().Value() +
        float(corrected_base_margin)
    )

    print("Maximum reachable margin:", test_max_margin)
    print("Original XGBoost margin:", float(eval_margins[0]))
    print("Potential class change:", test_max_margin >= 0)
else:
    print("No feasible solution available.")


# CELL NUMBER: 53
# Step 47: Validate MILP Maximum-Margin Point Against XGBoost

milp_test_input = np.array(
    [v.solution_value() for v in test_x_vars],
    dtype=np.float64
)

milp_test_input_f32 = milp_test_input.astype(np.float32)

milp_test_df = pd.DataFrame(
    [milp_test_input_f32],
    columns=X.columns
)

actual_xgb_margin = float(
    booster.predict(
        xgb.DMatrix(milp_test_df),
        output_margin=True
    )[0]
)

selected_milp_leaves = {}

for (tree_id, leaf_id), variable in test_leaf_vars.items():
    if variable.solution_value() > 0.5:
        selected_milp_leaves[tree_id] = leaf_id

actual_xgb_leaves = booster.predict(
    xgb.DMatrix(milp_test_df),
    pred_leaf=True
)[0]

leaf_mismatches = sum(
    selected_milp_leaves.get(tree_id) != int(actual_xgb_leaves[tree_id])
    for tree_id in range(len(leaf_paths))
)

print("MILP Solution Validation")
print("-" * 50)
print("Input inside Float32 bounds:",
      bool(np.all(milp_test_input_f32 >= evaluation_lower_bounds_f32[0]) and
           np.all(milp_test_input_f32 <= evaluation_upper_bounds_f32[0])))
print("Selected leaves:", len(selected_milp_leaves))
print("Leaf mismatches:", leaf_mismatches)
print("MILP maximum margin:", test_max_margin)
print("Actual XGBoost margin:", actual_xgb_margin)
print("Absolute margin error:",
      abs(test_max_margin - actual_xgb_margin))
print("Actual class changed:", actual_xgb_margin >= 0)


# CELL NUMBER: 54
# Step 48: Diagnose MILP Objective and Base Margin

objective_value = test_solver.Objective().Value()

selected_leaf_sum = 0.0

for (tree_id, leaf_id), variable in test_leaf_vars.items():
    if variable.solution_value() > 0.5:
        leaf = next(
            item for item in leaf_paths[tree_id]
            if item["leaf_id"] == leaf_id
        )
        selected_leaf_sum += leaf["leaf_value"]

print("MILP Objective Diagnosis")
print("-" * 50)
print("Solver objective value:", objective_value)
print("Selected leaf sum:", selected_leaf_sum)
print("Corrected base margin:", corrected_base_margin)
print("Leaf sum + base margin:",
      selected_leaf_sum + corrected_base_margin)
print("Actual XGBoost margin:", actual_xgb_margin)
print("Objective minus actual margin:",
      objective_value - actual_xgb_margin)


# CELL NUMBER: 55
# Step 49: Record Corrected Sample 0 Result

sample_0_result = {
    "sample_index": 0,
    "solver_status": status_names.get(test_status, "UNKNOWN"),
    "original_margin": float(eval_margins[0]),
    "maximum_reachable_margin": float(objective_value),
    "actual_xgboost_margin": float(actual_xgb_margin),
    "margin_error": abs(objective_value - actual_xgb_margin),
    "selected_leaves": len(selected_milp_leaves),
    "leaf_mismatches": int(leaf_mismatches),
    "class_change_found": bool(actual_xgb_margin >= 0),
    "validation_pass": bool(
        leaf_mismatches == 0 and
        abs(objective_value - actual_xgb_margin) < 1e-5
    )
}

sample_0_results_df = pd.DataFrame([sample_0_result])

display(sample_0_results_df)

print("Sample 0 recorded successfully:",
      sample_0_result["validation_pass"])


# CELL NUMBER: 56
# Step 50: Evaluate Remaining 9 Samples

import time

remaining_results = []

for sample_index in range(1, len(evaluation_samples)):

    start_time = time.time()

    solver, x_vars, leaf_vars = build_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    elapsed = time.time() - start_time

    if status not in [pywraplp.Solver.OPTIMAL,
                      pywraplp.Solver.FEASIBLE]:

        remaining_results.append({
            "sample_index": sample_index,
            "solver_status": status_names.get(status, "UNKNOWN"),
            "runtime_seconds": elapsed,
            "maximum_reachable_margin": np.nan,
            "actual_xgboost_margin": np.nan,
            "margin_error": np.nan,
            "selected_leaves": 0,
            "leaf_mismatches": np.nan,
            "class_change_found": None,
            "validation_pass": False
        })
        continue

    milp_margin = solver.Objective().Value()

    milp_input = np.array(
        [v.solution_value() for v in x_vars],
        dtype=np.float64
    ).astype(np.float32)

    milp_df = pd.DataFrame(
        [milp_input],
        columns=X.columns
    )

    actual_margin = float(
        booster.predict(
            xgb.DMatrix(milp_df),
            output_margin=True
        )[0]
    )

    actual_leaves = booster.predict(
        xgb.DMatrix(milp_df),
        pred_leaf=True
    )[0]

    selected = {
        tree_id: leaf_id
        for (tree_id, leaf_id), variable in leaf_vars.items()
        if variable.solution_value() > 0.5
    }

    mismatches = sum(
        selected.get(tree_id) != int(actual_leaves[tree_id])
        for tree_id in range(len(leaf_paths))
    )

    margin_error = abs(milp_margin - actual_margin)

    inside_bounds = bool(
        np.all(milp_input >= evaluation_lower_bounds_f32[sample_index]) and
        np.all(milp_input <= evaluation_upper_bounds_f32[sample_index])
    )

    validation_pass = bool(
        len(selected) == len(leaf_paths) and
        mismatches == 0 and
        margin_error < 1e-5 and
        inside_bounds
    )

    remaining_results.append({
        "sample_index": sample_index,
        "solver_status": status_names.get(status, "UNKNOWN"),
        "runtime_seconds": elapsed,
        "maximum_reachable_margin": milp_margin,
        "actual_xgboost_margin": actual_margin,
        "margin_error": margin_error,
        "selected_leaves": len(selected),
        "leaf_mismatches": mismatches,
        "class_change_found": bool(actual_margin >= 0),
        "validation_pass": validation_pass
    })

    print(
        f"Sample {sample_index}: "
        f"{status_names.get(status, 'UNKNOWN')} | "
        f"Margin={actual_margin:.6f} | "
        f"Error={margin_error:.2e} | "
        f"Valid={validation_pass}"
    )

remaining_results_df = pd.DataFrame(remaining_results)

display(remaining_results_df)

print("Successfully solved:",
      int(remaining_results_df["solver_status"].isin(
          ["OPTIMAL", "FEASIBLE"]
      ).sum()), "/ 9")

print("Validated:",
      int(remaining_results_df["validation_pass"].sum()), "/ 9")


# CELL NUMBER: 57
# Step 51: Diagnose Leaf Mismatches in Samples 1, 5, 6

diagnostic_samples = [1, 5, 6]
mismatch_details = []

for sample_index in diagnostic_samples:

    solver, x_vars, leaf_vars = build_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    if status not in [pywraplp.Solver.OPTIMAL,
                      pywraplp.Solver.FEASIBLE]:
        print(f"Sample {sample_index}: Solver failed")
        continue

    x64 = np.array(
        [v.solution_value() for v in x_vars],
        dtype=np.float64
    )
    x32 = x64.astype(np.float32)

    selected = {
        tree_id: leaf_id
        for (tree_id, leaf_id), var in leaf_vars.items()
        if var.solution_value() > 0.5
    }

    actual = booster.predict(
        xgb.DMatrix(
            pd.DataFrame([x32], columns=X.columns)
        ),
        pred_leaf=True
    )[0]

    for tree_id in range(len(leaf_paths)):

        selected_id = selected.get(tree_id)
        actual_id = int(actual[tree_id])

        if selected_id == actual_id:
            continue

        selected_path = next(
            leaf for leaf in leaf_paths[tree_id]
            if leaf["leaf_id"] == selected_id
        )

        violated = []

        for condition in selected_path["path"]:
            j = condition["feature_index"]
            threshold = np.float32(condition["threshold"])

            if condition["direction"] == "less":
                ok64 = x64[j] <= float(
                    np.nextafter(threshold, np.float32(-np.inf))
                )
                ok32 = x32[j] < threshold
            else:
                ok64 = x64[j] >= float(threshold)
                ok32 = x32[j] >= threshold

            if not ok64 or not ok32:
                violated.append({
                    "feature": condition["feature_name"],
                    "direction": condition["direction"],
                    "threshold": float(threshold),
                    "value_float64": float(x64[j]),
                    "value_float32": float(x32[j]),
                    "condition_ok_float64": bool(ok64),
                    "condition_ok_float32": bool(ok32)
                })

        mismatch_details.append({
            "sample_index": sample_index,
            "tree_id": tree_id,
            "selected_leaf": selected_id,
            "actual_leaf": actual_id,
            "violated_conditions": violated
        })

print("Mismatch count:", len(mismatch_details))

for item in mismatch_details:
    print("\n", "=" * 55)
    print("Sample:", item["sample_index"])
    print("Tree:", item["tree_id"])
    print("MILP leaf:", item["selected_leaf"])
    print("XGBoost leaf:", item["actual_leaf"])
    print("Violated selected-path conditions:")
    for condition in item["violated_conditions"]:
        print(condition)

    if not item["violated_conditions"]:
        print("No direct path violation detected.")


# CELL NUMBER: 58
# Step 52: Rebuild MILP with Tighter SCIP Feasibility Tolerance

from ortools.linear_solver import pywraplp
import numpy as np

def build_robustness_milp(sample_index, objective="max"):

    lb = evaluation_lower_bounds_f32[sample_index].astype(np.float64)
    ub = evaluation_upper_bounds_f32[sample_index].astype(np.float64)

    solver = pywraplp.Solver.CreateSolver("SCIP")

    if solver is None:
        raise RuntimeError("SCIP solver is unavailable.")

    parameter_result = solver.SetSolverSpecificParametersAsString(
        "numerics/feastol = 1e-12"
    )

    print("Tighter feasibility tolerance accepted:",
          parameter_result)

    x_vars = [
        solver.NumVar(lb[j], ub[j], f"x_{j}")
        for j in range(len(X.columns))
    ]

    leaf_vars = {}

    for tree_id, paths in enumerate(leaf_paths):

        reachable = evaluation_reachable_leaves[sample_index][tree_id]
        tree_vars = []

        for leaf in reachable:

            leaf_id = leaf["leaf_id"]
            z = solver.BoolVar(f"leaf_{tree_id}_{leaf_id}")

            leaf_vars[(tree_id, leaf_id)] = z
            tree_vars.append(z)

            for condition in leaf["path"]:

                j = condition["feature_index"]
                threshold = np.float32(condition["threshold"])

                if condition["direction"] == "less":

                    previous_value = float(
                        np.nextafter(threshold, np.float32(-np.inf))
                    )

                    big_m = max(0.0, ub[j] - previous_value)

                    solver.Add(
                        x_vars[j] <=
                        previous_value + big_m * (1 - z)
                    )

                else:

                    threshold_value = float(threshold)
                    big_m = max(0.0, threshold_value - lb[j])

                    solver.Add(
                        x_vars[j] >=
                        threshold_value - big_m * (1 - z)
                    )

        constraint = solver.Constraint(1, 1)

        for z in tree_vars:
            constraint.SetCoefficient(z, 1)

    objective_expr = solver.Objective()

    for (tree_id, leaf_id), z in leaf_vars.items():

        leaf = next(
            item for item in leaf_paths[tree_id]
            if item["leaf_id"] == leaf_id
        )

        objective_expr.SetCoefficient(z, leaf["leaf_value"])

    objective_expr.SetOffset(float(corrected_base_margin))

    if objective == "max":
        objective_expr.SetMaximization()
    elif objective == "min":
        objective_expr.SetMinimization()
    else:
        raise ValueError("Objective must be 'max' or 'min'.")

    return solver, x_vars, leaf_vars


print("Updated MILP builder is ready.")


# CELL NUMBER: 59
# Step 53: Revalidate Previously Mismatched Samples

import time

recheck_results = []

for sample_index in [1, 5, 6]:

    start_time = time.time()

    solver, x_vars, leaf_vars = build_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()
    elapsed = time.time() - start_time

    if status not in [pywraplp.Solver.OPTIMAL,
                      pywraplp.Solver.FEASIBLE]:
        print(f"Sample {sample_index}: Solver status =",
              status_names.get(status, "UNKNOWN"))
        continue

    milp_margin = solver.Objective().Value()

    x64 = np.array(
        [v.solution_value() for v in x_vars],
        dtype=np.float64
    )
    x32 = x64.astype(np.float32)

    milp_df = pd.DataFrame([x32], columns=X.columns)
    dmatrix = xgb.DMatrix(milp_df)

    actual_margin = float(
        booster.predict(dmatrix, output_margin=True)[0]
    )
    actual_leaves = booster.predict(dmatrix, pred_leaf=True)[0]

    selected = {
        tree_id: leaf_id
        for (tree_id, leaf_id), var in leaf_vars.items()
        if var.solution_value() > 0.5
    }

    mismatches = sum(
        selected.get(tree_id) != int(actual_leaves[tree_id])
        for tree_id in range(len(leaf_paths))
    )

    margin_error = abs(milp_margin - actual_margin)

    inside_bounds = bool(
        np.all(x32 >= evaluation_lower_bounds_f32[sample_index]) and
        np.all(x32 <= evaluation_upper_bounds_f32[sample_index])
    )

    passed = bool(
        len(selected) == len(leaf_paths) and
        mismatches == 0 and
        margin_error < 1e-5 and
        inside_bounds
    )

    recheck_results.append({
        "sample_index": sample_index,
        "solver_status": status_names.get(status, "UNKNOWN"),
        "runtime_seconds": elapsed,
        "milp_margin": milp_margin,
        "actual_margin": actual_margin,
        "margin_error": margin_error,
        "leaf_mismatches": mismatches,
        "inside_bounds": inside_bounds,
        "validation_pass": passed
    })

    print(
        f"Sample {sample_index}: "
        f"mismatches={mismatches}, "
        f"margin_error={margin_error:.2e}, "
        f"valid={passed}"
    )

recheck_results_df = pd.DataFrame(recheck_results)
display(recheck_results_df)

print(
    "Validated:",
    int(recheck_results_df["validation_pass"].sum()),
    "/",
    len(recheck_results_df)
)


# CELL NUMBER: 60
# Step 54: Inspect Numerical Violations in Trees 15 and 17

sample_index = 1

solver, x_vars, leaf_vars = build_robustness_milp(
    sample_index=sample_index,
    objective="max"
)

solver.SetTimeLimit(60000)
status = solver.Solve()

print("Solver status:", status_names.get(status, "UNKNOWN"))

x64 = np.array(
    [v.solution_value() for v in x_vars],
    dtype=np.float64
)
x32 = x64.astype(np.float32)

for tree_id in [15, 17]:

    selected = [
        leaf_id
        for (t, leaf_id), var in leaf_vars.items()
        if t == tree_id and var.solution_value() > 0.5
    ]

    print("\n" + "=" * 55)
    print("Tree:", tree_id)
    print("Selected leaves:", selected)

    for leaf_id in selected:

        leaf = next(
            item for item in leaf_paths[tree_id]
            if item["leaf_id"] == leaf_id
        )

        for condition in leaf["path"]:

            if condition["feature_name"] != "fractal dimension error":
                continue

            j = condition["feature_index"]
            threshold = float(np.float32(condition["threshold"]))

            z_value = leaf_vars[(tree_id, leaf_id)].solution_value()

            print("Direction:", condition["direction"])
            print("Threshold:", repr(threshold))
            print("MILP float64 value:", repr(float(x64[j])))
            print("XGBoost float32 value:", repr(float(x32[j])))
            print("Selected leaf variable:", z_value)
            print("Difference (value - threshold):",
                  repr(float(x64[j] - threshold)))

            if condition["direction"] == "greater_equal":
                print("Constraint violation:",
                      repr(max(0.0, threshold - x64[j])))
            else:
                print("Constraint violation:",
                      repr(max(0.0, x64[j] - threshold)))

            print("Float32 branch:",
                  "greater_equal" if x32[j] >= np.float32(threshold)
                  else "less")


# CELL NUMBER: 61
# Step 55: Analyze Float32 Precision and Constraint Scale

feature_name = "fractal dimension error"
j = feature_map[feature_name]

threshold = np.float32(0.0013599999947473407)

previous_f32 = np.nextafter(
    threshold,
    np.float32(-np.inf)
)

next_f32 = np.nextafter(
    threshold,
    np.float32(np.inf)
)

print("Feature:", feature_name)
print("Feature index:", j)

print("\nFloat32 boundary analysis:")
print("Previous Float32:", repr(float(previous_f32)))
print("Threshold Float32:", repr(float(threshold)))
print("Next Float32:", repr(float(next_f32)))

print("\nAdjacent representable gaps:")
print("Threshold - previous:",
      float(threshold) - float(previous_f32))
print("Next - threshold:",
      float(next_f32) - float(threshold))

print("\nEvaluation bounds:")
print("Lower:", evaluation_lower_bounds_f32[1, j])
print("Upper:", evaluation_upper_bounds_f32[1, j])

print("\nMILP input:")
print("Float64:", repr(float(x64[j])))
print("Float32:", repr(float(x32[j])))

print("\nScale comparison:")
print("Feature range:",
      float(X.iloc[:, j].max() - X.iloc[:, j].min()))
print("Feature standard deviation:",
      float(X.iloc[:, j].std()))
print("Threshold magnitude:", abs(float(threshold)))


# CELL NUMBER: 62
# Step 56: Inspect SCIP Constraint Feasibility

sample_index = 1

solver, x_vars, leaf_vars = build_robustness_milp(
    sample_index=sample_index,
    objective="max"
)

solver.SetTimeLimit(60000)
status = solver.Solve()

print("Status:", status_names.get(status, "UNKNOWN"))
print("Solver tolerance:", "1e-12")

target_trees = [15, 17]

for tree_id in target_trees:

    print("\n" + "=" * 50)
    print("TREE:", tree_id)

    for (t, leaf_id), z in leaf_vars.items():

        if t != tree_id or z.solution_value() < 0.5:
            continue

        leaf = next(
            item for item in leaf_paths[t]
            if item["leaf_id"] == leaf_id
        )

        for condition in leaf["path"]:

            if condition["feature_name"] != "fractal dimension error":
                continue

            j = condition["feature_index"]
            threshold = float(np.float32(condition["threshold"]))

            previous = float(
                np.nextafter(
                    np.float32(threshold),
                    np.float32(-np.inf)
                )
            )

            lb = float(evaluation_lower_bounds_f32[sample_index, j])
            ub = float(evaluation_upper_bounds_f32[sample_index, j])

            big_m = max(0.0, threshold - lb)

            print("Selected leaf:", leaf_id)
            print("Direction:", condition["direction"])
            print("Variable value:", repr(x_vars[j].solution_value()))
            print("Threshold:", repr(threshold))
            print("Lower bound:", repr(lb))
            print("Big-M:", repr(big_m))
            print("Leaf variable:", z.solution_value())
            print("Constraint residual:",
                  repr(x_vars[j].solution_value() - threshold))
            print("Previous Float32:", repr(previous))

print("\nTotal constraints:", solver.NumConstraints())
print("Total variables:", solver.NumVariables())


# CELL NUMBER: 63
# Step 57: Calculate Feature Scaling Parameters

feature_means = X_train.mean().to_numpy(dtype=np.float64)
feature_stds = X_train.std().to_numpy(dtype=np.float64)

feature_stds = np.where(feature_stds == 0, 1.0, feature_stds)

scaled_lower = (
    evaluation_lower_bounds_f32.astype(np.float64) - feature_means
) / feature_stds

scaled_upper = (
    evaluation_upper_bounds_f32.astype(np.float64) - feature_means
) / feature_stds

print("Scaling parameters calculated.")
print("Number of features:", len(feature_means))
print("All standard deviations positive:",
      bool(np.all(feature_stds > 0)))

print("\nFeature 19:")
print("Mean:", feature_means[19])
print("Std:", feature_stds[19])
print("Original lower:", evaluation_lower_bounds_f32[1, 19])
print("Original upper:", evaluation_upper_bounds_f32[1, 19])
print("Scaled lower:", scaled_lower[1, 19])
print("Scaled upper:", scaled_upper[1, 19])

print("\nScaled bounds valid:",
      bool(np.all(scaled_lower <= scaled_upper)))

print("Original samples inside scaled bounds:",
      bool(np.all(
          (evaluation_samples_f32.astype(np.float64) - feature_means)
          / feature_stds >= scaled_lower
      ) and np.all(
          (evaluation_samples_f32.astype(np.float64) - feature_means)
          / feature_stds <= scaled_upper
      )))


# CELL NUMBER: 64
# Step 58: Build Scaled MILP Builder

def build_scaled_robustness_milp(sample_index, objective="max"):

    lb = scaled_lower[sample_index]
    ub = scaled_upper[sample_index]

    solver = pywraplp.Solver.CreateSolver("SCIP")

    if solver is None:
        raise RuntimeError("SCIP solver is unavailable.")

    solver.SetSolverSpecificParametersAsString(
        "numerics/feastol = 1e-12"
    )

    z_vars_input = [
        solver.NumVar(lb[j], ub[j], f"scaled_x_{j}")
        for j in range(len(X.columns))
    ]

    leaf_vars = {}

    for tree_id, paths in enumerate(leaf_paths):

        reachable = evaluation_reachable_leaves[sample_index][tree_id]
        tree_vars = []

        for leaf in reachable:

            leaf_id = leaf["leaf_id"]
            z = solver.BoolVar(f"leaf_{tree_id}_{leaf_id}")

            leaf_vars[(tree_id, leaf_id)] = z
            tree_vars.append(z)

            for condition in leaf["path"]:

                j = condition["feature_index"]

                threshold_original = float(
                    np.float32(condition["threshold"])
                )

                threshold_scaled = (
                    threshold_original - feature_means[j]
                ) / feature_stds[j]

                if condition["direction"] == "less":

                    previous_original = float(
                        np.nextafter(
                            np.float32(threshold_original),
                            np.float32(-np.inf)
                        )
                    )

                    previous_scaled = (
                        previous_original - feature_means[j]
                    ) / feature_stds[j]

                    big_m = max(0.0, ub[j] - previous_scaled)

                    solver.Add(
                        z_vars_input[j] <=
                        previous_scaled + big_m * (1 - z)
                    )

                else:

                    big_m = max(0.0, threshold_scaled - lb[j])

                    solver.Add(
                        z_vars_input[j] >=
                        threshold_scaled - big_m * (1 - z)
                    )

        constraint = solver.Constraint(1, 1)

        for z in tree_vars:
            constraint.SetCoefficient(z, 1)

    objective_expr = solver.Objective()

    for (tree_id, leaf_id), z in leaf_vars.items():

        leaf = next(
            item for item in leaf_paths[tree_id]
            if item["leaf_id"] == leaf_id
        )

        objective_expr.SetCoefficient(z, leaf["leaf_value"])

    objective_expr.SetOffset(float(corrected_base_margin))

    if objective == "max":
        objective_expr.SetMaximization()
    elif objective == "min":
        objective_expr.SetMinimization()
    else:
        raise ValueError("Objective must be max or min.")

    return solver, z_vars_input, leaf_vars


print("Scaled MILP builder created.")
print("Input variables use standardized coordinates.")
print("Original XGBoost thresholds are preserved.")


# CELL NUMBER: 65
# Step 59: Test Scaled MILP on Sample 1

sample_index = 1

test_solver, scaled_x_vars, test_leaf_vars = (
    build_scaled_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )
)

test_solver.SetTimeLimit(60000)
test_status = test_solver.Solve()

print("Solver status:", status_names.get(test_status, "UNKNOWN"))

if test_status == pywraplp.Solver.OPTIMAL:

    scaled_solution = np.array(
        [v.solution_value() for v in scaled_x_vars],
        dtype=np.float64
    )

    original_solution = (
        scaled_solution * feature_stds + feature_means
    )

    original_solution_f32 = original_solution.astype(np.float32)

    solution_df = pd.DataFrame(
        [original_solution_f32],
        columns=X.columns
    )

    dmatrix = xgb.DMatrix(solution_df)

    actual_margin = float(
        booster.predict(dmatrix, output_margin=True)[0]
    )

    actual_leaves = booster.predict(
        dmatrix,
        pred_leaf=True
    )[0]

    selected_leaves = {
        tree_id: leaf_id
        for (tree_id, leaf_id), z in test_leaf_vars.items()
        if z.solution_value() > 0.5
    }

    mismatches = []

    for tree_id, actual_leaf in enumerate(actual_leaves):

        selected_leaf = selected_leaves.get(tree_id)

        if selected_leaf != int(actual_leaf):
            mismatches.append({
                "tree_id": tree_id,
                "milp_leaf": selected_leaf,
                "xgb_leaf": int(actual_leaf)
            })

    milp_margin = float(test_solver.Objective().Value())
    margin_error = abs(milp_margin - actual_margin)

    lb32 = evaluation_lower_bounds_f32[sample_index]
    ub32 = evaluation_upper_bounds_f32[sample_index]

    inside_bounds = bool(
        np.all(original_solution_f32 >= lb32) and
        np.all(original_solution_f32 <= ub32)
    )

    print("\nValidation results:")
    print("MILP objective margin:", milp_margin)
    print("Actual XGBoost margin:", actual_margin)
    print("Margin error:", margin_error)
    print("Selected leaves:", len(selected_leaves))
    print("Leaf mismatches:", len(mismatches))
    print("Input inside Float32 bounds:", inside_bounds)

    print("\nValidation PASS:",
          margin_error < 1e-5 and
          len(mismatches) == 0 and
          inside_bounds)

    if mismatches:
        print("\nFirst mismatches:")
        print(mismatches[:5])

else:
    print("No optimal solution available for validation.")


# CELL NUMBER: 66
# Step 60: Revalidate Previously Failing Samples

scaled_validation_results = []

for sample_index in [1, 5, 6]:

    solver, scaled_vars, leaf_vars = build_scaled_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    if status != pywraplp.Solver.OPTIMAL:
        scaled_validation_results.append({
            "sample": sample_index,
            "status": status_names.get(status, "UNKNOWN"),
            "margin_error": np.nan,
            "leaf_mismatches": np.nan,
            "inside_bounds": False,
            "validation_pass": False
        })
        continue

    scaled_solution = np.array(
        [v.solution_value() for v in scaled_vars],
        dtype=np.float64
    )

    original_solution = (
        scaled_solution * feature_stds + feature_means
    )

    original_solution_f32 = original_solution.astype(np.float32)

    solution_df = pd.DataFrame(
        [original_solution_f32],
        columns=X.columns
    )

    dmatrix = xgb.DMatrix(solution_df)

    actual_margin = float(
        booster.predict(dmatrix, output_margin=True)[0]
    )

    actual_leaves = booster.predict(
        dmatrix, pred_leaf=True
    )[0]

    selected_leaves = {
        tree_id: leaf_id
        for (tree_id, leaf_id), z in leaf_vars.items()
        if z.solution_value() > 0.5
    }

    mismatches = sum(
        selected_leaves.get(tree_id) != int(actual_leaf)
        for tree_id, actual_leaf in enumerate(actual_leaves)
    )

    milp_margin = float(solver.Objective().Value())
    margin_error = abs(milp_margin - actual_margin)

    lb32 = evaluation_lower_bounds_f32[sample_index]
    ub32 = evaluation_upper_bounds_f32[sample_index]

    inside_bounds = bool(
        np.all(original_solution_f32 >= lb32) and
        np.all(original_solution_f32 <= ub32)
    )

    validation_pass = (
        margin_error < 1e-5 and
        mismatches == 0 and
        inside_bounds
    )

    scaled_validation_results.append({
        "sample": sample_index,
        "status": "OPTIMAL",
        "milp_margin": milp_margin,
        "actual_margin": actual_margin,
        "margin_error": margin_error,
        "leaf_mismatches": mismatches,
        "inside_bounds": inside_bounds,
        "validation_pass": validation_pass
    })

scaled_validation_df = pd.DataFrame(scaled_validation_results)

display(scaled_validation_df)

print("\nValidated samples:",
      int(scaled_validation_df["validation_pass"].sum()),
      "out of", len(scaled_validation_df))


# CELL NUMBER: 67
# Step 61: Scaled MILP Max-Margin Evaluation on 10 Samples

scaled_max_results = []

for sample_index in range(NUM_EVAL_SAMPLES):

    solver, scaled_vars, leaf_vars = build_scaled_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    if status != pywraplp.Solver.OPTIMAL:
        scaled_max_results.append({
            "sample": sample_index,
            "status": status_names.get(status, "UNKNOWN"),
            "milp_margin": np.nan,
            "actual_margin": np.nan,
            "margin_error": np.nan,
            "leaf_mismatches": np.nan,
            "inside_bounds": False,
            "validation_pass": False
        })
        continue

    scaled_solution = np.array(
        [v.solution_value() for v in scaled_vars],
        dtype=np.float64
    )

    original_solution = (
        scaled_solution * feature_stds + feature_means
    )

    solution_f32 = original_solution.astype(np.float32)
    solution_df = pd.DataFrame([solution_f32], columns=X.columns)
    dmatrix = xgb.DMatrix(solution_df)

    actual_margin = float(
        booster.predict(dmatrix, output_margin=True)[0]
    )

    actual_leaves = booster.predict(
        dmatrix, pred_leaf=True
    )[0]

    selected_leaves = {
        tree_id: leaf_id
        for (tree_id, leaf_id), z in leaf_vars.items()
        if z.solution_value() > 0.5
    }

    mismatches = sum(
        selected_leaves.get(tree_id) != int(actual_leaf)
        for tree_id, actual_leaf in enumerate(actual_leaves)
    )

    milp_margin = float(solver.Objective().Value())
    margin_error = abs(milp_margin - actual_margin)

    inside_bounds = bool(
        np.all(solution_f32 >= evaluation_lower_bounds_f32[sample_index]) and
        np.all(solution_f32 <= evaluation_upper_bounds_f32[sample_index])
    )

    validation_pass = (
        margin_error < 1e-5 and
        mismatches == 0 and
        inside_bounds
    )

    scaled_max_results.append({
        "sample": sample_index,
        "status": "OPTIMAL",
        "milp_margin": milp_margin,
        "actual_margin": actual_margin,
        "margin_error": margin_error,
        "leaf_mismatches": mismatches,
        "inside_bounds": inside_bounds,
        "validation_pass": validation_pass
    })

scaled_max_df = pd.DataFrame(scaled_max_results)

display(scaled_max_df)

print("\nMax-margin validation:",
      int(scaled_max_df["validation_pass"].sum()),
      "out of", NUM_EVAL_SAMPLES)


# CELL NUMBER: 68
# Step 62: Scaled MILP Min-Margin Evaluation on 10 Samples

scaled_min_results = []

for sample_index in range(NUM_EVAL_SAMPLES):

    solver, scaled_vars, leaf_vars = build_scaled_robustness_milp(
        sample_index=sample_index,
        objective="min"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    if status != pywraplp.Solver.OPTIMAL:
        scaled_min_results.append({
            "sample": sample_index,
            "status": status_names.get(status, "UNKNOWN"),
            "milp_margin": np.nan,
            "actual_margin": np.nan,
            "margin_error": np.nan,
            "leaf_mismatches": np.nan,
            "inside_bounds": False,
            "validation_pass": False
        })
        continue

    scaled_solution = np.array(
        [v.solution_value() for v in scaled_vars],
        dtype=np.float64
    )

    original_solution = (
        scaled_solution * feature_stds + feature_means
    )

    solution_f32 = original_solution.astype(np.float32)
    solution_df = pd.DataFrame([solution_f32], columns=X.columns)
    dmatrix = xgb.DMatrix(solution_df)

    actual_margin = float(
        booster.predict(dmatrix, output_margin=True)[0]
    )

    actual_leaves = booster.predict(
        dmatrix, pred_leaf=True
    )[0]

    selected_leaves = {
        tree_id: leaf_id
        for (tree_id, leaf_id), z in leaf_vars.items()
        if z.solution_value() > 0.5
    }

    mismatches = sum(
        selected_leaves.get(tree_id) != int(actual_leaf)
        for tree_id, actual_leaf in enumerate(actual_leaves)
    )

    milp_margin = float(solver.Objective().Value())
    margin_error = abs(milp_margin - actual_margin)

    inside_bounds = bool(
        np.all(solution_f32 >= evaluation_lower_bounds_f32[sample_index]) and
        np.all(solution_f32 <= evaluation_upper_bounds_f32[sample_index])
    )

    validation_pass = (
        margin_error < 1e-5 and
        mismatches == 0 and
        inside_bounds
    )

    scaled_min_results.append({
        "sample": sample_index,
        "status": "OPTIMAL",
        "milp_margin": milp_margin,
        "actual_margin": actual_margin,
        "margin_error": margin_error,
        "leaf_mismatches": mismatches,
        "inside_bounds": inside_bounds,
        "validation_pass": validation_pass
    })

scaled_min_df = pd.DataFrame(scaled_min_results)

display(scaled_min_df)

print("\nMin-margin validation:",
      int(scaled_min_df["validation_pass"].sum()),
      "out of", NUM_EVAL_SAMPLES)


# CELL NUMBER: 69
# Step 63: Aggregate Min-Max Margins and Determine Robustness

robustness_rows = []

for sample_index in range(NUM_EVAL_SAMPLES):

    original_margin = float(
        baseline_df.loc[
            baseline_df["sample"] == sample_index,
            "margin"
        ].iloc[0]
    )

    min_row = scaled_min_df[
        scaled_min_df["sample"] == sample_index
    ].iloc[0]

    max_row = scaled_max_df[
        scaled_max_df["sample"] == sample_index
    ].iloc[0]

    min_margin = float(min_row["actual_margin"])
    max_margin = float(max_row["actual_margin"])

    both_valid = bool(
        min_row["validation_pass"] and
        max_row["validation_pass"]
    )

    if not both_valid:
        robustness_status = "NOT_VALIDATED"

    elif original_margin < 0:
        robustness_status = (
            "NON_ROBUST"
            if max_margin >= 0
            else "ROBUST"
        )

    else:
        robustness_status = (
            "NON_ROBUST"
            if min_margin < 0
            else "ROBUST"
        )

    robustness_rows.append({
        "sample": sample_index,
        "original_margin": original_margin,
        "minimum_margin": min_margin,
        "maximum_margin": max_margin,
        "robustness_status": robustness_status,
        "validation_pass": both_valid
    })

robustness_df = pd.DataFrame(robustness_rows)

display(robustness_df)

print("\nRobustness summary:")
print(robustness_df["robustness_status"].value_counts())

print("\nAll samples validated:",
      bool(robustness_df["validation_pass"].all()))


# CELL NUMBER: 70
# Step 63 (Corrected): Aggregate Min-Max Margins and Determine Robustness

robustness_rows = []

# Recalculate original margins directly from XGBoost
original_samples_df = pd.DataFrame(
    evaluation_samples_f32,
    columns=X.columns
)

original_margins = booster.predict(
    xgb.DMatrix(original_samples_df),
    output_margin=True
)

for sample_index in range(NUM_EVAL_SAMPLES):

    original_margin = float(original_margins[sample_index])

    min_row = scaled_min_df[
        scaled_min_df["sample"] == sample_index
    ].iloc[0]

    max_row = scaled_max_df[
        scaled_max_df["sample"] == sample_index
    ].iloc[0]

    min_margin = float(min_row["actual_margin"])
    max_margin = float(max_row["actual_margin"])

    both_valid = bool(
        min_row["validation_pass"] and
        max_row["validation_pass"]
    )

    if not both_valid:
        robustness_status = "NOT_VALIDATED"

    elif original_margin < 0:
        robustness_status = (
            "NON_ROBUST" if max_margin >= 0 else "ROBUST"
        )

    else:
        robustness_status = (
            "NON_ROBUST" if min_margin < 0 else "ROBUST"
        )

    robustness_rows.append({
        "sample": sample_index,
        "original_margin": original_margin,
        "minimum_margin": min_margin,
        "maximum_margin": max_margin,
        "robustness_status": robustness_status,
        "validation_pass": both_valid
    })

robustness_df = pd.DataFrame(robustness_rows)

display(robustness_df)

print("\nRobustness summary:")
print(robustness_df["robustness_status"].value_counts())

print("\nAll samples validated:",
      bool(robustness_df["validation_pass"].all()))


# CELL NUMBER: 71
# Step 64: Prepare All 114 Test Samples

# Preserve pilot results
pilot_scaled_min_df = scaled_min_df.copy()
pilot_scaled_max_df = scaled_max_df.copy()
pilot_robustness_df = robustness_df.copy()

# Use the complete test set
EVAL_SAMPLE_INDICES = list(range(len(X_test)))
NUM_EVAL_SAMPLES = len(EVAL_SAMPLE_INDICES)

evaluation_samples = X_test.to_numpy(dtype=np.float64)

raw_lower = evaluation_samples - EPSILON
raw_upper = evaluation_samples + EPSILON

# Round bounds inward to representable Float32 values
evaluation_lower_bounds_f32 = np.vectorize(
    ceil_float32
)(raw_lower).astype(np.float32)

evaluation_upper_bounds_f32 = np.vectorize(
    floor_float32
)(raw_upper).astype(np.float32)

evaluation_samples_f32 = evaluation_samples.astype(np.float32)

# Verify bounds
bounds_valid = bool(np.all(
    evaluation_lower_bounds_f32 <= evaluation_upper_bounds_f32
))

samples_inside = bool(
    np.all(evaluation_samples_f32 >= evaluation_lower_bounds_f32) and
    np.all(evaluation_samples_f32 <= evaluation_upper_bounds_f32)
)

# Recompute reachable leaves for every sample
evaluation_reachable_leaves = []

for sample_index in range(NUM_EVAL_SAMPLES):

    sample_reachable = []

    for tree_id, paths in enumerate(leaf_paths):

        reachable = []

        for leaf in paths:

            if is_leaf_reachable_f32(leaf["path"], sample_index):
                reachable.append(leaf)

        sample_reachable.append(reachable)

    evaluation_reachable_leaves.append(sample_reachable)

# Check every tree has at least one reachable leaf
all_trees_reachable = all(
    len(tree_leaves) > 0
    for sample in evaluation_reachable_leaves
    for tree_leaves in sample
)

print("Full test-set preparation complete.")
print("Evaluation samples:", NUM_EVAL_SAMPLES)
print("Features:", evaluation_samples_f32.shape[1])
print("Trees:", len(leaf_paths))
print("Epsilon:", EPSILON)
print("Bounds valid:", bounds_valid)
print("Original samples inside bounds:", samples_inside)
print("Every tree has reachable leaves:", all_trees_reachable)
print("Pilot results preserved:", len(pilot_robustness_df))


# CELL NUMBER: 72
# Step 65: Full Test Set - Max Margin Optimization

import time

full_max_results = []

for sample_index in range(NUM_EVAL_SAMPLES):

    start_time = time.perf_counter()

    solver, scaled_vars, leaf_vars = build_scaled_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    runtime = time.perf_counter() - start_time

    if status != pywraplp.Solver.OPTIMAL:
        full_max_results.append({
            "sample": sample_index,
            "status": status_names.get(status, "UNKNOWN"),
            "milp_margin": np.nan,
            "runtime_seconds": runtime
        })
        continue

    milp_margin = float(solver.Objective().Value())

    full_max_results.append({
        "sample": sample_index,
        "status": "OPTIMAL",
        "milp_margin": milp_margin,
        "runtime_seconds": runtime
    })

    if (sample_index + 1) % 10 == 0:
        print(
            f"Completed {sample_index + 1}/{NUM_EVAL_SAMPLES}"
        )

full_max_df = pd.DataFrame(full_max_results)

display(full_max_df.head(15))

print("\nMax optimization summary:")
print(full_max_df["status"].value_counts())
print("Total runtime (seconds):",
      round(full_max_df["runtime_seconds"].sum(), 3))
print("Mean runtime (seconds):",
      round(full_max_df["runtime_seconds"].mean(), 4))


# CELL NUMBER: 73
# Step 65 (Corrected): Full Test Set - Max Margin Optimization

import time

# Rebuild scaled bounds for all 114 samples
scaled_lower = (
    evaluation_lower_bounds_f32.astype(np.float64) - feature_means
) / feature_stds

scaled_upper = (
    evaluation_upper_bounds_f32.astype(np.float64) - feature_means
) / feature_stds

assert scaled_lower.shape == (NUM_EVAL_SAMPLES, len(X.columns))
assert scaled_upper.shape == (NUM_EVAL_SAMPLES, len(X.columns))

print("Scaled bounds rebuilt:", scaled_lower.shape)

# Restart the full experiment
full_max_results = []

for sample_index in range(NUM_EVAL_SAMPLES):

    start_time = time.perf_counter()

    solver, scaled_vars, leaf_vars = build_scaled_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    runtime = time.perf_counter() - start_time

    if status != pywraplp.Solver.OPTIMAL:
        full_max_results.append({
            "sample": sample_index,
            "status": status_names.get(status, "UNKNOWN"),
            "milp_margin": np.nan,
            "runtime_seconds": runtime
        })
    else:
        full_max_results.append({
            "sample": sample_index,
            "status": "OPTIMAL",
            "milp_margin": float(solver.Objective().Value()),
            "runtime_seconds": runtime
        })

    if (sample_index + 1) % 10 == 0:
        print(f"Completed {sample_index + 1}/{NUM_EVAL_SAMPLES}")

full_max_df = pd.DataFrame(full_max_results)

display(full_max_df.head(15))

print("\nMax optimization summary:")
print(full_max_df["status"].value_counts())
print("Total runtime (seconds):",
      round(full_max_df["runtime_seconds"].sum(), 3))
print("Mean runtime (seconds):",
      round(full_max_df["runtime_seconds"].mean(), 4))


# CELL NUMBER: 74
# Step 66: Full Test Set - Min Margin Optimization

import time

full_min_results = []
full_min_inputs = []
full_min_selected_leaves = []

for sample_index in range(NUM_EVAL_SAMPLES):

    start_time = time.perf_counter()

    solver, scaled_vars, leaf_vars = build_scaled_robustness_milp(
        sample_index=sample_index,
        objective="min"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    runtime = time.perf_counter() - start_time

    if status != pywraplp.Solver.OPTIMAL:

        full_min_results.append({
            "sample": sample_index,
            "status": status_names.get(status, "UNKNOWN"),
            "milp_margin": np.nan,
            "runtime_seconds": runtime
        })

        full_min_inputs.append(None)
        full_min_selected_leaves.append(None)
        continue

    # Store optimal objective
    milp_margin = float(solver.Objective().Value())

    # Convert scaled solution back to original feature coordinates
    scaled_solution = np.array([
        var.solution_value() for var in scaled_vars
    ], dtype=np.float64)

    original_solution = (
        scaled_solution * feature_stds + feature_means
    )

    # Store selected leaf IDs
    selected = {}

    for (tree_id, leaf_id), variable in leaf_vars.items():
        if variable.solution_value() > 0.5:
            selected[tree_id] = leaf_id

    full_min_results.append({
        "sample": sample_index,
        "status": "OPTIMAL",
        "milp_margin": milp_margin,
        "runtime_seconds": runtime
    })

    full_min_inputs.append(original_solution)
    full_min_selected_leaves.append(selected)

    if (sample_index + 1) % 10 == 0:
        print(f"Completed {sample_index + 1}/{NUM_EVAL_SAMPLES}")

full_min_df = pd.DataFrame(full_min_results)

print("\nMin optimization summary:")
print(full_min_df["status"].value_counts())

print("Total runtime (seconds):",
      round(full_min_df["runtime_seconds"].sum(), 3))

print("Mean runtime (seconds):",
      round(full_min_df["runtime_seconds"].mean(), 4))

display(full_min_df.head(15))

print("Stored optimal input points:",
      sum(x is not None for x in full_min_inputs))

print("Stored selected-leaf assignments:",
      sum(x is not None for x in full_min_selected_leaves))


# CELL NUMBER: 75
# Step 67: Validate All Min-Margin Solutions Against Original XGBoost

min_validation_results = []

for sample_index in range(NUM_EVAL_SAMPLES):

    x64 = full_min_inputs[sample_index]
    selected = full_min_selected_leaves[sample_index]

    if x64 is None or selected is None:
        min_validation_results.append({
            "sample": sample_index,
            "bounds_valid": False,
            "leaf_mismatches": np.nan,
            "margin_error": np.nan,
            "validation_pass": False
        })
        continue

    x32 = x64.astype(np.float32)

    # Check bounds in Float32 representation
    bounds_valid = bool(
        np.all(x32 >= evaluation_lower_bounds_f32[sample_index]) and
        np.all(x32 <= evaluation_upper_bounds_f32[sample_index])
    )

    # Predict with original XGBoost
    input_df = pd.DataFrame([x32], columns=X.columns)
    dmatrix = xgb.DMatrix(input_df)

    actual_margin = float(
        booster.predict(dmatrix, output_margin=True)[0]
    )

    actual_leaves = booster.predict(dmatrix, pred_leaf=True)[0]
    actual_leaves = np.asarray(actual_leaves).astype(int)

    # Compare selected MILP leaves with XGBoost leaves
    mismatches = sum(
        selected.get(tree_id) != int(actual_leaves[tree_id])
        for tree_id in range(len(leaf_paths))
    )

    margin_error = abs(
        float(full_min_df.loc[sample_index, "milp_margin"])
        - actual_margin
    )

    validation_pass = (
        bounds_valid and
        mismatches == 0 and
        margin_error < 1e-5
    )

    min_validation_results.append({
        "sample": sample_index,
        "bounds_valid": bounds_valid,
        "leaf_mismatches": mismatches,
        "milp_margin": float(
            full_min_df.loc[sample_index, "milp_margin"]
        ),
        "actual_margin": actual_margin,
        "margin_error": margin_error,
        "validation_pass": validation_pass
    })

min_validation_df = pd.DataFrame(min_validation_results)

display(min_validation_df.head(15))

print("\nMin validation summary:")
print("Validated:",
      int(min_validation_df["validation_pass"].sum()),
      "/", NUM_EVAL_SAMPLES)

print("Total leaf mismatches:",
      int(min_validation_df["leaf_mismatches"].fillna(0).sum()))

print("Maximum margin error:",
      min_validation_df["margin_error"].max())

print("All bounds valid:",
      bool(min_validation_df["bounds_valid"].all()))

print("All validations passed:",
      bool(min_validation_df["validation_pass"].all()))


# CELL NUMBER: 76
# Step 68: Re-run Max and Store Optimal Inputs and Leaves

full_max_inputs = []
full_max_selected_leaves = []
full_max_results_stored = []

for sample_index in range(NUM_EVAL_SAMPLES):

    solver, scaled_vars, leaf_vars = build_scaled_robustness_milp(
        sample_index=sample_index,
        objective="max"
    )

    solver.SetTimeLimit(60000)
    status = solver.Solve()

    if status != pywraplp.Solver.OPTIMAL:
        full_max_inputs.append(None)
        full_max_selected_leaves.append(None)
        full_max_results_stored.append({
            "sample": sample_index,
            "status": status_names.get(status, "UNKNOWN"),
            "milp_margin": np.nan
        })
        continue

    scaled_solution = np.array([
        var.solution_value() for var in scaled_vars
    ], dtype=np.float64)

    original_solution = (
        scaled_solution * feature_stds + feature_means
    )

    selected = {}

    for (tree_id, leaf_id), variable in leaf_vars.items():
        if variable.solution_value() > 0.5:
            selected[tree_id] = leaf_id

    full_max_inputs.append(original_solution)
    full_max_selected_leaves.append(selected)

    full_max_results_stored.append({
        "sample": sample_index,
        "status": "OPTIMAL",
        "milp_margin": float(solver.Objective().Value())
    })

    if (sample_index + 1) % 10 == 0:
        print(f"Completed {sample_index + 1}/{NUM_EVAL_SAMPLES}")

full_max_stored_df = pd.DataFrame(full_max_results_stored)

print("\nStored Max solutions:",
      sum(x is not None for x in full_max_inputs))

print("Stored leaf assignments:",
      sum(x is not None for x in full_max_selected_leaves))

print("\nSolver summary:")
print(full_max_stored_df["status"].value_counts())


# CELL NUMBER: 77
# Step 69: Validate All Max-Margin Solutions Against Original XGBoost

max_validation_results = []

for sample_index in range(NUM_EVAL_SAMPLES):

    x64 = full_max_inputs[sample_index]
    selected = full_max_selected_leaves[sample_index]

    if x64 is None or selected is None:
        max_validation_results.append({
            "sample": sample_index,
            "bounds_valid": False,
            "leaf_mismatches": np.nan,
            "margin_error": np.nan,
            "validation_pass": False
        })
        continue

    x32 = x64.astype(np.float32)

    bounds_valid = bool(
        np.all(x32 >= evaluation_lower_bounds_f32[sample_index]) and
        np.all(x32 <= evaluation_upper_bounds_f32[sample_index])
    )

    input_df = pd.DataFrame([x32], columns=X.columns)
    dmatrix = xgb.DMatrix(input_df)

    actual_margin = float(
        booster.predict(dmatrix, output_margin=True)[0]
    )

    actual_leaves = np.asarray(
        booster.predict(dmatrix, pred_leaf=True)[0]
    ).astype(int)

    mismatches = sum(
        selected.get(tree_id) != int(actual_leaves[tree_id])
        for tree_id in range(len(leaf_paths))
    )

    milp_margin = float(
        full_max_stored_df.loc[sample_index, "milp_margin"]
    )

    margin_error = abs(milp_margin - actual_margin)

    validation_pass = (
        bounds_valid and
        mismatches == 0 and
        margin_error < 1e-5
    )

    max_validation_results.append({
        "sample": sample_index,
        "bounds_valid": bounds_valid,
        "leaf_mismatches": mismatches,
        "milp_margin": milp_margin,
        "actual_margin": actual_margin,
        "margin_error": margin_error,
        "validation_pass": validation_pass
    })

max_validation_df = pd.DataFrame(max_validation_results)

display(max_validation_df.head(15))

print("\nMax validation summary:")
print("Validated:",
      int(max_validation_df["validation_pass"].sum()),
      "/", NUM_EVAL_SAMPLES)

print("Total leaf mismatches:",
      int(max_validation_df["leaf_mismatches"].fillna(0).sum()))

print("Maximum margin error:",
      max_validation_df["margin_error"].max())

print("All bounds valid:",
      bool(max_validation_df["bounds_valid"].all()))

print("All validations passed:",
      bool(max_validation_df["validation_pass"].all()))


# CELL NUMBER: 78
# Step 70: Aggregate Results and Classify Robustness

# Original margins for all test samples
original_test_df = pd.DataFrame(
    evaluation_samples_f32,
    columns=X.columns
)

original_margins = booster.predict(
    xgb.DMatrix(original_test_df),
    output_margin=True
)

original_margins = np.asarray(original_margins).reshape(-1)

robustness_results = []

for i in range(NUM_EVAL_SAMPLES):

    original_margin = float(original_margins[i])
    min_margin = float(min_validation_df.loc[i, "actual_margin"])
    max_margin = float(max_validation_df.loc[i, "actual_margin"])

    min_valid = bool(min_validation_df.loc[i, "validation_pass"])
    max_valid = bool(max_validation_df.loc[i, "validation_pass"])

    if original_margin < 0:
        robustness_status = (
            "ROBUST" if max_margin < 0 else "NON_ROBUST"
        )
    else:
        robustness_status = (
            "ROBUST" if min_margin >= 0 else "NON_ROBUST"
        )

    robustness_results.append({
        "sample": i,
        "original_margin": original_margin,
        "minimum_margin": min_margin,
        "maximum_margin": max_margin,
        "original_class": int(original_margin >= 0),
        "robustness_status": robustness_status,
        "min_validation": min_valid,
        "max_validation": max_valid,
        "validation_pass": min_valid and max_valid
    })

robustness_df = pd.DataFrame(robustness_results)

display(robustness_df)

print("\nRobustness summary:")
print(robustness_df["robustness_status"].value_counts())

print("\nValidation summary:")
print(robustness_df["validation_pass"].value_counts())

print("\nRobust samples:",
      int((robustness_df["robustness_status"] == "ROBUST").sum()))

print("Non-robust samples:",
      int((robustness_df["robustness_status"] == "NON_ROBUST").sum()))

print("All samples validated:",
      bool(robustness_df["validation_pass"].all()))

print("\nMean Max runtime:",
      round(full_max_df["runtime_seconds"].mean(), 5))

print("Mean Min runtime:",
      round(full_min_df["runtime_seconds"].mean(), 5))

print("Total optimization runtime:",
      round(
          full_max_df["runtime_seconds"].sum()
          + full_min_df["runtime_seconds"].sum(),
          3
      ), "seconds")


# CELL NUMBER: 79
# Step 71: Save First Dataset Experimental Summary

import pandas as pd
import numpy as np

first_dataset_summary = pd.DataFrame([{
    "dataset": "Breast Cancer Wisconsin",
    "test_samples": NUM_EVAL_SAMPLES,
    "features": len(X.columns),
    "trees": len(leaf_paths),
    "max_depth": best_config["max_depth"],
    "epsilon": EPSILON,
    "robust_samples": int(
        (robustness_df["robustness_status"] == "ROBUST").sum()
    ),
    "non_robust_samples": int(
        (robustness_df["robustness_status"] == "NON_ROBUST").sum()
    ),
    "robust_percentage": (
        100 * (robustness_df["robustness_status"] == "ROBUST").mean()
    ),
    "min_solved": int((full_min_df["status"] == "OPTIMAL").sum()),
    "max_solved": int((full_max_df["status"] == "OPTIMAL").sum()),
    "min_validated": int(min_validation_df["validation_pass"].sum()),
    "max_validated": int(max_validation_df["validation_pass"].sum()),
    "min_leaf_mismatches": int(
        min_validation_df["leaf_mismatches"].sum()
    ),
    "max_leaf_mismatches": int(
        max_validation_df["leaf_mismatches"].sum()
    ),
    "max_min_margin_error": max(
        min_validation_df["margin_error"].max(),
        max_validation_df["margin_error"].max()
    ),
    "mean_min_runtime": full_min_df["runtime_seconds"].mean(),
    "mean_max_runtime": full_max_df["runtime_seconds"].mean(),
    "total_optimization_runtime": (
        full_min_df["runtime_seconds"].sum()
        + full_max_df["runtime_seconds"].sum()
    )
}])

display(first_dataset_summary.T)

first_dataset_summary.to_csv(
    "breast_cancer_robustness_summary.csv",
    index=False
)

print("Summary saved successfully.")


# CELL NUMBER: 80
# Step 71 (Corrected): Save First Dataset Experimental Summary

import pandas as pd
import numpy as np

best_n_estimators, best_max_depth = best_config

first_dataset_summary = pd.DataFrame([{
    "dataset": "Breast Cancer Wisconsin",
    "test_samples": NUM_EVAL_SAMPLES,
    "features": len(X.columns),
    "trees": len(leaf_paths),
    "n_estimators": best_n_estimators,
    "max_depth": best_max_depth,
    "epsilon": EPSILON,
    "robust_samples": int(
        (robustness_df["robustness_status"] == "ROBUST").sum()
    ),
    "non_robust_samples": int(
        (robustness_df["robustness_status"] == "NON_ROBUST").sum()
    ),
    "robust_percentage": (
        100 * (robustness_df["robustness_status"] == "ROBUST").mean()
    ),
    "min_solved": int((full_min_df["status"] == "OPTIMAL").sum()),
    "max_solved": int((full_max_df["status"] == "OPTIMAL").sum()),
    "min_validated": int(min_validation_df["validation_pass"].sum()),
    "max_validated": int(max_validation_df["validation_pass"].sum()),
    "min_leaf_mismatches": int(
        min_validation_df["leaf_mismatches"].sum()
    ),
    "max_leaf_mismatches": int(
        max_validation_df["leaf_mismatches"].sum()
    ),
    "max_min_margin_error": max(
        min_validation_df["margin_error"].max(),
        max_validation_df["margin_error"].max()
    ),
    "mean_min_runtime": full_min_df["runtime_seconds"].mean(),
    "mean_max_runtime": full_max_df["runtime_seconds"].mean(),
    "total_optimization_runtime": (
        full_min_df["runtime_seconds"].sum()
        + full_max_df["runtime_seconds"].sum()
    )
}])

display(first_dataset_summary.T)

first_dataset_summary.to_csv(
    "breast_cancer_robustness_summary.csv",
    index=False
)

print("Summary saved successfully.")


# CELL NUMBER: 81
# Step 72: Check Required Variables Before Basic MILP

required_variables = [
    "X_train", "X_test", "y_train", "y_test",
    "best_model", "booster", "tree_dumps",
    "leaf_paths", "feature_map",
    "evaluation_samples_f32",
    "evaluation_lower_bounds_f32",
    "evaluation_upper_bounds_f32",
    "corrected_base_margin",
    "feature_means", "feature_stds",
    "robustness_df", "first_dataset_summary"
]

missing_variables = [
    name for name in required_variables
    if name not in globals()
]

print("Required variables:", len(required_variables))
print("Missing variables:", missing_variables)

print("\nModel information:")
print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print("Trees:", len(leaf_paths))
print("Features:", len(X.columns))

print("\nPrevious experiment preserved:",
      len(robustness_df) == len(X_test))

if missing_variables:
    print("\nWARNING: Some required variables are missing.")
else:
    print("\nReady for Basic MILP baseline.")


# CELL NUMBER: 82
# Step 73: Basic MILP Baseline Builder (Unscaled, No Leaf Pruning)

from ortools.linear_solver import pywraplp
import numpy as np

def build_basic_milp(sample_index, objective="max"):

    lb = evaluation_lower_bounds_f32[sample_index].astype(np.float64)
    ub = evaluation_upper_bounds_f32[sample_index].astype(np.float64)

    solver = pywraplp.Solver.CreateSolver("SCIP")

    if solver is None:
        raise RuntimeError("SCIP solver is unavailable.")

    solver.SetSolverSpecificParametersAsString(
        "numerics/feastol = 1e-12"
    )

    x_vars = [
        solver.NumVar(lb[j], ub[j], f"basic_x_{j}")
        for j in range(len(X.columns))
    ]

    leaf_vars = {}
    total_tree_constraints = 0

    for tree_id, paths in enumerate(leaf_paths):

        tree_vars = []

        for leaf in paths:

            leaf_id = leaf["leaf_id"]

            z = solver.BoolVar(
                f"basic_leaf_{tree_id}_{leaf_id}"
            )

            leaf_vars[(tree_id, leaf_id)] = z
            tree_vars.append(z)

            for condition in leaf["path"]:

                j = condition["feature_index"]
                threshold = float(np.float32(condition["threshold"]))

                if condition["direction"] == "less":

                    previous_value = float(
                        np.nextafter(
                            np.float32(threshold),
                            np.float32(-np.inf)
                        )
                    )

                    big_m = max(
                        0.0,
                        ub[j] - previous_value
                    )

                    solver.Add(
                        x_vars[j] <=
                        previous_value + big_m * (1 - z)
                    )

                else:

                    big_m = max(
                        0.0,
                        threshold - lb[j]
                    )

                    solver.Add(
                        x_vars[j] >=
                        threshold - big_m * (1 - z)
                    )

        # Exactly one leaf per tree
        solver.Add(
            solver.Sum(tree_vars) == 1
        )

        total_tree_constraints += 1

    objective_function = solver.Objective()

    for (tree_id, leaf_id), z in leaf_vars.items():

        leaf = next(
            item for item in leaf_paths[tree_id]
            if item["leaf_id"] == leaf_id
        )

        objective_function.SetCoefficient(
            z,
            leaf["leaf_value"]
        )

    objective_function.SetOffset(
        float(corrected_base_margin)
    )

    if objective == "max":
        objective_function.SetMaximization()
    elif objective == "min":
        objective_function.SetMinimization()
    else:
        raise ValueError("Objective must be 'min' or 'max'.")

    return solver, x_vars, leaf_vars


# Structural test on sample 0
basic_test_solver, basic_test_x, basic_test_leaves = (
    build_basic_milp(0, objective="max")
)

print("Basic MILP builder created successfully.")
print("Input variables:", len(basic_test_x))
print("Binary leaf variables:", len(basic_test_leaves))
print("Tree constraints:", len(leaf_paths))
print("Total leaves:", sum(len(paths) for paths in leaf_paths))
print("Scaling: Disabled")
print("Reachability pruning: Disabled")


# CELL NUMBER: 83
# Step 74: Run and Validate Basic MILP on Sample 0

import time
import numpy as np
import pandas as pd
import xgboost as xgb

sample_index = 0

start_time = time.perf_counter()

basic_test_solver, basic_test_x, basic_test_leaves = (
    build_basic_milp(sample_index, objective="max")
)

basic_status = basic_test_solver.Solve()
basic_runtime = time.perf_counter() - start_time

status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

print("Solver status:", status_names.get(basic_status, str(basic_status)))
print("Runtime:", round(basic_runtime, 6), "seconds")

if basic_status in [pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE]:

    basic_input = np.array(
        [v.solution_value() for v in basic_test_x],
        dtype=np.float64
    )

    basic_input_f32 = basic_input.astype(np.float32)

    selected_basic_leaves = {
        tree_id: max(
            [
                leaf_id
                for (tid, leaf_id), var in basic_test_leaves.items()
                if tid == tree_id and var.solution_value() > 0.5
            ],
            default=None
        )
        for tree_id in range(len(leaf_paths))
    }

    selected_count = sum(
        leaf_id is not None
        for leaf_id in selected_basic_leaves.values()
    )

    basic_leaf_sum = sum(
        next(
            item["leaf_value"]
            for item in leaf_paths[tree_id]
            if item["leaf_id"] == leaf_id
        )
        for tree_id, leaf_id in selected_basic_leaves.items()
        if leaf_id is not None
    )

    basic_milp_margin = (
        basic_leaf_sum + float(corrected_base_margin)
    )

    basic_input_df = pd.DataFrame(
        [basic_input_f32],
        columns=X.columns
    )

    basic_actual_margin = float(
        best_model.get_booster().predict(
            xgb.DMatrix(basic_input_df),
            output_margin=True
        )[0]
    )

    basic_actual_leaves = best_model.get_booster().predict(
        xgb.DMatrix(basic_input_df),
        pred_leaf=True
    )[0]

    basic_mismatches = sum(
        int(basic_actual_leaves[tree_id]) != selected_basic_leaves[tree_id]
        for tree_id in range(len(leaf_paths))
    )

    basic_bounds_valid = bool(
        np.all(basic_input >= evaluation_lower_bounds_f32[sample_index]) and
        np.all(basic_input <= evaluation_upper_bounds_f32[sample_index]) and
        np.all(basic_input_f32 >= evaluation_lower_bounds_f32[sample_index]) and
        np.all(basic_input_f32 <= evaluation_upper_bounds_f32[sample_index])
    )

    basic_margin_error = abs(
        basic_milp_margin - basic_actual_margin
    )

    print("\nValidation:")
    print("Selected leaves:", selected_count)
    print("Expected leaves:", len(leaf_paths))
    print("Leaf mismatches:", basic_mismatches)
    print("Bounds valid:", basic_bounds_valid)
    print("MILP margin:", basic_milp_margin)
    print("Actual XGBoost margin:", basic_actual_margin)
    print("Margin error:", basic_margin_error)

    basic_sample0_validation = (
        selected_count == len(leaf_paths)
        and basic_mismatches == 0
        and basic_bounds_valid
        and basic_margin_error < 1e-5
    )

    print("Validation PASS:", basic_sample0_validation)

else:
    print("No feasible solution available for validation.")


# CELL NUMBER: 84
# Step 75: Run Basic MILP Min/Max on All 114 Samples

import time
import numpy as np
import pandas as pd

basic_min_results = []
basic_max_results = []

basic_min_inputs = []
basic_max_inputs = []

basic_min_selected_leaves = []
basic_max_selected_leaves = []

for sample_index in range(NUM_EVAL_SAMPLES):

    sample_results = {}

    for objective in ["min", "max"]:

        start_time = time.perf_counter()

        solver, x_vars, leaf_vars = build_basic_milp(
            sample_index,
            objective=objective
        )

        status = solver.Solve()
        runtime = time.perf_counter() - start_time

        result = {
            "sample": sample_index,
            "status": status_names.get(status, str(status)),
            "runtime_seconds": runtime,
            "milp_margin": np.nan
        }

        if status in [
            pywraplp.Solver.OPTIMAL,
            pywraplp.Solver.FEASIBLE
        ]:

            input_values = np.array(
                [v.solution_value() for v in x_vars],
                dtype=np.float64
            )

            selected = {
                tree_id: next(
                    (
                        leaf_id
                        for (tid, leaf_id), var in leaf_vars.items()
                        if tid == tree_id and var.solution_value() > 0.5
                    ),
                    None
                )
                for tree_id in range(len(leaf_paths))
            }

            result["milp_margin"] = solver.Objective().Value()

            if objective == "min":
                basic_min_inputs.append(input_values)
                basic_min_selected_leaves.append(selected)
            else:
                basic_max_inputs.append(input_values)
                basic_max_selected_leaves.append(selected)

        else:
            if objective == "min":
                basic_min_inputs.append(None)
                basic_min_selected_leaves.append(None)
            else:
                basic_max_inputs.append(None)
                basic_max_selected_leaves.append(None)

        sample_results[objective] = result

    basic_min_results.append(sample_results["min"])
    basic_max_results.append(sample_results["max"])

    if (sample_index + 1) % 10 == 0:
        print(
            f"Completed {sample_index + 1}/{NUM_EVAL_SAMPLES} samples"
        )

basic_min_df = pd.DataFrame(basic_min_results)
basic_max_df = pd.DataFrame(basic_max_results)

print("\nBasic MILP execution completed.")
print("Min OPTIMAL:", (basic_min_df["status"] == "OPTIMAL").sum())
print("Max OPTIMAL:", (basic_max_df["status"] == "OPTIMAL").sum())
print("Min total runtime:", round(
    basic_min_df["runtime_seconds"].sum(), 4
), "seconds")
print("Max total runtime:", round(
    basic_max_df["runtime_seconds"].sum(), 4
), "seconds")
print("Min mean runtime:", round(
    basic_min_df["runtime_seconds"].mean(), 6
), "seconds")
print("Max mean runtime:", round(
    basic_max_df["runtime_seconds"].mean(), 6
), "seconds")


# CELL NUMBER: 85
# Step 76: Validate All Basic MILP Min/Max Solutions

import numpy as np
import pandas as pd
import xgboost as xgb

basic_booster = best_model.get_booster()

def validate_basic_solution(sample_index, input_values, selected_leaves, milp_margin):

    if input_values is None or selected_leaves is None:
        return {
            "sample": sample_index,
            "bounds_valid": False,
            "leaf_mismatches": np.nan,
            "margin_error": np.nan,
            "validation_pass": False
        }

    input_f32 = np.asarray(input_values, dtype=np.float32)

    lb = evaluation_lower_bounds_f32[sample_index]
    ub = evaluation_upper_bounds_f32[sample_index]

    bounds_valid = bool(
        np.all(input_values >= lb) and
        np.all(input_values <= ub) and
        np.all(input_f32 >= lb) and
        np.all(input_f32 <= ub)
    )

    input_df = pd.DataFrame([input_f32], columns=X.columns)
    dmatrix = xgb.DMatrix(input_df)

    actual_leaves = basic_booster.predict(
        dmatrix, pred_leaf=True
    )[0]

    actual_margin = float(
        basic_booster.predict(
            dmatrix, output_margin=True
        )[0]
    )

    mismatches = sum(
        int(actual_leaves[tree_id]) != selected_leaves[tree_id]
        for tree_id in range(len(leaf_paths))
    )

    margin_error = abs(float(milp_margin) - actual_margin)

    passed = (
        bounds_valid
        and mismatches == 0
        and margin_error < 1e-5
    )

    return {
        "sample": sample_index,
        "bounds_valid": bounds_valid,
        "leaf_mismatches": mismatches,
        "milp_margin": float(milp_margin),
        "actual_margin": actual_margin,
        "margin_error": margin_error,
        "validation_pass": passed
    }


basic_min_validation = []
basic_max_validation = []

for i in range(NUM_EVAL_SAMPLES):

    basic_min_validation.append(
        validate_basic_solution(
            i,
            basic_min_inputs[i],
            basic_min_selected_leaves[i],
            basic_min_df.loc[i, "milp_margin"]
        )
    )

    basic_max_validation.append(
        validate_basic_solution(
            i,
            basic_max_inputs[i],
            basic_max_selected_leaves[i],
            basic_max_df.loc[i, "milp_margin"]
        )
    )

basic_min_validation_df = pd.DataFrame(basic_min_validation)
basic_max_validation_df = pd.DataFrame(basic_max_validation)

print("BASIC MILP MIN VALIDATION")
print("Passed:", basic_min_validation_df["validation_pass"].sum(), "/", NUM_EVAL_SAMPLES)
print("Leaf mismatches:", basic_min_validation_df["leaf_mismatches"].sum())
print("Max margin error:", basic_min_validation_df["margin_error"].max())
print("All bounds valid:", basic_min_validation_df["bounds_valid"].all())

print("\nBASIC MILP MAX VALIDATION")
print("Passed:", basic_max_validation_df["validation_pass"].sum(), "/", NUM_EVAL_SAMPLES)
print("Leaf mismatches:", basic_max_validation_df["leaf_mismatches"].sum())
print("Max margin error:", basic_max_validation_df["margin_error"].max())
print("All bounds valid:", basic_max_validation_df["bounds_valid"].all())

print("\nOverall validation:",
      basic_min_validation_df["validation_pass"].all()
      and basic_max_validation_df["validation_pass"].all())


# CELL NUMBER: 86
# Step 77: Numerically Stable Basic MILP Builder
# All leaves retained; no reachability pruning.

def build_basic_milp(sample_index, objective="max"):

    lb = scaled_lower[sample_index].astype(np.float64)
    ub = scaled_upper[sample_index].astype(np.float64)

    solver = pywraplp.Solver.CreateSolver("SCIP")

    if solver is None:
        raise RuntimeError("SCIP solver is unavailable.")

    solver.SetSolverSpecificParametersAsString(
        "numerics/feastol = 1e-12"
    )

    x_vars = [
        solver.NumVar(lb[j], ub[j], f"basic_scaled_x_{j}")
        for j in range(len(X.columns))
    ]

    leaf_vars = {}

    for tree_id, paths in enumerate(leaf_paths):

        tree_vars = []

        for leaf in paths:

            leaf_id = leaf["leaf_id"]

            z = solver.BoolVar(
                f"basic_leaf_{tree_id}_{leaf_id}"
            )

            leaf_vars[(tree_id, leaf_id)] = z
            tree_vars.append(z)

            for condition in leaf["path"]:

                j = condition["feature_index"]

                threshold = float(
                    np.float32(condition["threshold"])
                )

                threshold_scaled = (
                    threshold - feature_means[j]
                ) / feature_stds[j]

                if condition["direction"] == "less":

                    previous_value = float(
                        np.nextafter(
                            np.float32(threshold),
                            np.float32(-np.inf)
                        )
                    )

                    previous_scaled = (
                        previous_value - feature_means[j]
                    ) / feature_stds[j]

                    big_m = max(
                        0.0,
                        ub[j] - previous_scaled
                    )

                    solver.Add(
                        x_vars[j] <=
                        previous_scaled + big_m * (1 - z)
                    )

                else:

                    big_m = max(
                        0.0,
                        threshold_scaled - lb[j]
                    )

                    solver.Add(
                        x_vars[j] >=
                        threshold_scaled - big_m * (1 - z)
                    )

        solver.Add(solver.Sum(tree_vars) == 1)

    objective_function = solver.Objective()

    for (tree_id, leaf_id), z in leaf_vars.items():

        leaf = next(
            item for item in leaf_paths[tree_id]
            if item["leaf_id"] == leaf_id
        )

        objective_function.SetCoefficient(
            z,
            leaf["leaf_value"]
        )

    objective_function.SetOffset(
        float(corrected_base_margin)
    )

    if objective == "max":
        objective_function.SetMaximization()
    elif objective == "min":
        objective_function.SetMinimization()
    else:
        raise ValueError("Objective must be 'min' or 'max'.")

    return solver, x_vars, leaf_vars


print("Stable Basic MILP builder created.")
print("All leaves:", sum(len(p) for p in leaf_paths))
print("Scaling: Enabled")
print("Reachability pruning: Disabled")


# CELL NUMBER: 87
# Step 78: Test Stable Basic MILP on Sample 1 (Max)

import time
import numpy as np
import pandas as pd
import xgboost as xgb

sample_index = 1

start_time = time.perf_counter()

test_solver, test_x, test_leaves = build_basic_milp(
    sample_index,
    objective="max"
)

test_status = test_solver.Solve()
test_runtime = time.perf_counter() - start_time

print("Solver status:", status_names.get(test_status, str(test_status)))
print("Runtime:", round(test_runtime, 6), "seconds")

if test_status in [
    pywraplp.Solver.OPTIMAL,
    pywraplp.Solver.FEASIBLE
]:

    test_scaled_input = np.array(
        [v.solution_value() for v in test_x],
        dtype=np.float64
    )

    test_input = (
        test_scaled_input * feature_stds + feature_means
    )

    test_input_f32 = test_input.astype(np.float32)

    selected = {
        tree_id: next(
            (
                leaf_id
                for (tid, leaf_id), var in test_leaves.items()
                if tid == tree_id and var.solution_value() > 0.5
            ),
            None
        )
        for tree_id in range(len(leaf_paths))
    }

    test_margin = test_solver.Objective().Value()

    test_df = pd.DataFrame(
        [test_input_f32],
        columns=X.columns
    )

    dmatrix = xgb.DMatrix(test_df)

    actual_margin = float(
        best_model.get_booster().predict(
            dmatrix,
            output_margin=True
        )[0]
    )

    actual_leaves = best_model.get_booster().predict(
        dmatrix,
        pred_leaf=True
    )[0]

    mismatches = sum(
        int(actual_leaves[t]) != selected[t]
        for t in range(len(leaf_paths))
    )

    bounds_valid = bool(
        np.all(test_input >= evaluation_lower_bounds_f32[sample_index])
        and np.all(test_input <= evaluation_upper_bounds_f32[sample_index])
        and np.all(test_input_f32 >= evaluation_lower_bounds_f32[sample_index])
        and np.all(test_input_f32 <= evaluation_upper_bounds_f32[sample_index])
    )

    margin_error = abs(test_margin - actual_margin)

    print("\nValidation:")
    print("Selected leaves:", sum(v is not None for v in selected.values()))
    print("Leaf mismatches:", mismatches)
    print("Bounds valid:", bounds_valid)
    print("MILP margin:", test_margin)
    print("Actual margin:", actual_margin)
    print("Margin error:", margin_error)

    print(
        "Validation PASS:",
        mismatches == 0 and bounds_valid and margin_error < 1e-5
    )


# CELL NUMBER: 88
# Step 79: Diagnose Basic MILP Bound Violations

lb64 = evaluation_lower_bounds_f32[1].astype(np.float64)
ub64 = evaluation_upper_bounds_f32[1].astype(np.float64)

below = test_input < lb64
above = test_input > ub64

below_f32 = test_input_f32 < evaluation_lower_bounds_f32[1]
above_f32 = test_input_f32 > evaluation_upper_bounds_f32[1]

print("Float64 violations below:", int(below.sum()))
print("Float64 violations above:", int(above.sum()))
print("Float32 violations below:", int(below_f32.sum()))
print("Float32 violations above:", int(above_f32.sum()))

print("\nMaximum float64 lower violation:",
      max(0.0, float(np.max(lb64 - test_input))))

print("Maximum float64 upper violation:",
      max(0.0, float(np.max(test_input - ub64))))

violation_indices = np.where(
    below | above | below_f32 | above_f32
)[0]

print("\nViolating feature details:")

for j in violation_indices:
    print({
        "feature": X.columns[j],
        "solution_float64": float(test_input[j]),
        "solution_float32": float(test_input_f32[j]),
        "lower_bound": float(lb64[j]),
        "upper_bound": float(ub64[j]),
        "below": bool(below[j] or below_f32[j]),
        "above": bool(above[j] or above_f32[j])
    })


# CELL NUMBER: 89
# Step 80: Numerically Tolerant Bounds Validation

BOUND_TOL = 1e-10

bounds_valid = bool(
    np.all(
        test_input >=
        evaluation_lower_bounds_f32[sample_index] - BOUND_TOL
    )
    and
    np.all(
        test_input <=
        evaluation_upper_bounds_f32[sample_index] + BOUND_TOL
    )
    and
    np.all(
        test_input_f32 >=
        evaluation_lower_bounds_f32[sample_index]
    )
    and
    np.all(
        test_input_f32 <=
        evaluation_upper_bounds_f32[sample_index]
    )
)

margin_error = abs(test_margin - actual_margin)

print("Leaf mismatches:", mismatches)
print("Bounds valid:", bounds_valid)
print("Margin error:", margin_error)

print(
    "Validation PASS:",
    mismatches == 0
    and bounds_valid
    and margin_error < 1e-5
)


# CELL NUMBER: 90
# Step 81: Detailed Bounds Recheck

lb = evaluation_lower_bounds_f32[1]
ub = evaluation_upper_bounds_f32[1]

print("Float64 lower check:",
      np.all(test_input >= lb.astype(np.float64) - 1e-10))

print("Float64 upper check:",
      np.all(test_input <= ub.astype(np.float64) + 1e-10))

print("Float32 lower check:",
      np.all(test_input_f32 >= lb))

print("Float32 upper check:",
      np.all(test_input_f32 <= ub))

print("\nFloat32 upper violations:",
      int(np.sum(test_input_f32 > ub)))

print("Float32 lower violations:",
      int(np.sum(test_input_f32 < lb)))

print("\nMaximum Float32 upper excess:",
      max(0.0, float(np.max(test_input_f32 - ub))))

print("Maximum Float32 lower excess:",
      max(0.0, float(np.max(lb - test_input_f32))))


# CELL NUMBER: 91
# Step 82: Final Sample 1 Validation

bounds_valid = bool(
    np.all(test_input >= lb.astype(np.float64) - 1e-10)
    and np.all(test_input <= ub.astype(np.float64) + 1e-10)
    and np.all(test_input_f32 >= lb)
    and np.all(test_input_f32 <= ub)
)

validation_pass = (
    bounds_valid
    and mismatches == 0
    and margin_error < 1e-5
)

print("Sample:", 1)
print("Solver: OPTIMAL")
print("Leaf mismatches:", mismatches)
print("Bounds valid:", bounds_valid)
print("Margin error:", margin_error)
print("Validation PASS:", validation_pass)


# CELL NUMBER: 92
# Step 83: Re-run Stable Basic MILP on All 114 Samples

import time
import numpy as np
import pandas as pd

stable_basic_min_results = []
stable_basic_max_results = []

stable_basic_min_inputs = []
stable_basic_max_inputs = []

stable_basic_min_selected = []
stable_basic_max_selected = []

for sample_index in range(NUM_EVAL_SAMPLES):

    sample_results = {}

    for objective in ["min", "max"]:

        start_time = time.perf_counter()

        solver, x_vars, leaf_vars = build_basic_milp(
            sample_index,
            objective=objective
        )

        status = solver.Solve()
        runtime = time.perf_counter() - start_time

        result = {
            "sample": sample_index,
            "status": status_names.get(status, str(status)),
            "runtime_seconds": runtime,
            "milp_margin": np.nan
        }

        input_values = None
        selected = None

        if status in [
            pywraplp.Solver.OPTIMAL,
            pywraplp.Solver.FEASIBLE
        ]:

            input_values = np.array(
                [v.solution_value() for v in x_vars],
                dtype=np.float64
            )

            selected = {
                tree_id: next(
                    (
                        leaf_id
                        for (tid, leaf_id), var in leaf_vars.items()
                        if tid == tree_id and var.solution_value() > 0.5
                    ),
                    None
                )
                for tree_id in range(len(leaf_paths))
            }

            result["milp_margin"] = solver.Objective().Value()

        if objective == "min":
            stable_basic_min_inputs.append(input_values)
            stable_basic_min_selected.append(selected)
        else:
            stable_basic_max_inputs.append(input_values)
            stable_basic_max_selected.append(selected)

        sample_results[objective] = result

    stable_basic_min_results.append(sample_results["min"])
    stable_basic_max_results.append(sample_results["max"])

    if (sample_index + 1) % 10 == 0:
        print(f"Completed {sample_index + 1}/{NUM_EVAL_SAMPLES} samples")

stable_basic_min_df = pd.DataFrame(stable_basic_min_results)
stable_basic_max_df = pd.DataFrame(stable_basic_max_results)

print("\nStable Basic MILP execution completed.")
print("Min OPTIMAL:",
      (stable_basic_min_df["status"] == "OPTIMAL").sum())
print("Max OPTIMAL:",
      (stable_basic_max_df["status"] == "OPTIMAL").sum())

print("Min total runtime:",
      round(stable_basic_min_df["runtime_seconds"].sum(), 4))
print("Max total runtime:",
      round(stable_basic_max_df["runtime_seconds"].sum(), 4))

print("Combined runtime:",
      round(
          stable_basic_min_df["runtime_seconds"].sum()
          + stable_basic_max_df["runtime_seconds"].sum(),
          4
      ))


# CELL NUMBER: 93
# Step 84: Validate Stable Basic MILP Results

stable_basic_min_validation = []
stable_basic_max_validation = []

for i in range(NUM_EVAL_SAMPLES):

    for objective, inputs, selected, results, output in [
        (
            "min",
            stable_basic_min_inputs,
            stable_basic_min_selected,
            stable_basic_min_df,
            stable_basic_min_validation
        ),
        (
            "max",
            stable_basic_max_inputs,
            stable_basic_max_selected,
            stable_basic_max_df,
            stable_basic_max_validation
        )
    ]:

        input_values = inputs[i]
        selected_leaves = selected[i]
        milp_margin = results.loc[i, "milp_margin"]

        if input_values is None or selected_leaves is None:
            output.append({
                "sample": i,
                "bounds_valid": False,
                "leaf_mismatches": np.nan,
                "margin_error": np.nan,
                "validation_pass": False
            })
            continue

        input_f32 = input_values.astype(np.float32)

        lb = evaluation_lower_bounds_f32[i]
        ub = evaluation_upper_bounds_f32[i]

        bounds_valid = bool(
            np.all(input_values >= lb.astype(np.float64) - 1e-10)
            and np.all(input_values <= ub.astype(np.float64) + 1e-10)
            and np.all(input_f32 >= lb)
            and np.all(input_f32 <= ub)
        )

        input_df = pd.DataFrame([input_f32], columns=X.columns)
        dmatrix = xgb.DMatrix(input_df)

        actual_leaves = basic_booster.predict(
            dmatrix, pred_leaf=True
        )[0]

        actual_margin = float(
            basic_booster.predict(
                dmatrix, output_margin=True
            )[0]
        )

        mismatches = sum(
            int(actual_leaves[t]) != selected_leaves[t]
            for t in range(len(leaf_paths))
        )

        margin_error = abs(
            float(milp_margin) - actual_margin
        )

        passed = (
            bounds_valid
            and mismatches == 0
            and margin_error < 1e-5
        )

        output.append({
            "sample": i,
            "bounds_valid": bounds_valid,
            "leaf_mismatches": mismatches,
            "milp_margin": float(milp_margin),
            "actual_margin": actual_margin,
            "margin_error": margin_error,
            "validation_pass": passed
        })

stable_basic_min_validation_df = pd.DataFrame(
    stable_basic_min_validation
)

stable_basic_max_validation_df = pd.DataFrame(
    stable_basic_max_validation
)

print("STABLE BASIC MILP MIN")
print("Validated:",
      stable_basic_min_validation_df["validation_pass"].sum(), "/114")
print("Leaf mismatches:",
      stable_basic_min_validation_df["leaf_mismatches"].sum())
print("Max margin error:",
      stable_basic_min_validation_df["margin_error"].max())

print("\nSTABLE BASIC MILP MAX")
print("Validated:",
      stable_basic_max_validation_df["validation_pass"].sum(), "/114")
print("Leaf mismatches:",
      stable_basic_max_validation_df["leaf_mismatches"].sum())
print("Max margin error:",
      stable_basic_max_validation_df["margin_error"].max())

overall_pass = (
    stable_basic_min_validation_df["validation_pass"].all()
    and stable_basic_max_validation_df["validation_pass"].all()
)

print("\nOverall validation PASS:", overall_pass)


# CELL NUMBER: 94
# Step 85: Diagnose Stable Basic MILP - Sample 0 Min

i = 0

input_scaled = np.array(stable_basic_min_inputs[i])
input_original = (
    input_scaled * feature_stds + feature_means
)
input_f32 = input_original.astype(np.float32)

selected = stable_basic_min_selected[i]

input_df = pd.DataFrame([input_f32], columns=X.columns)
dmatrix = xgb.DMatrix(input_df)

actual_leaves = basic_booster.predict(
    dmatrix, pred_leaf=True
)[0]

print("Sample:", i)
print("MILP objective:", stable_basic_min_df.loc[i, "milp_margin"])
print("Actual XGBoost margin:",
      basic_booster.predict(dmatrix, output_margin=True)[0])

print("\nFirst 15 tree comparisons:")

for tree_id in range(15):
    print({
        "tree": tree_id,
        "MILP_leaf": selected[tree_id],
        "XGBoost_leaf": int(actual_leaves[tree_id]),
        "match": selected[tree_id] == int(actual_leaves[tree_id])
    })

print("\nInput bounds valid:",
      np.all(input_original >= evaluation_lower_bounds_f32[i].astype(np.float64) - 1e-10)
      and np.all(input_original <= evaluation_upper_bounds_f32[i].astype(np.float64) + 1e-10))

print("Scaled input range:",
      float(input_scaled.min()),
      float(input_scaled.max()))


# CELL NUMBER: 95
# Step 86: Corrected Validation for Scaled Basic MILP

def validate_stable_basic(sample_index, scaled_input, selected_leaves, milp_margin):

    if scaled_input is None or selected_leaves is None:
        return {
            "sample": sample_index,
            "bounds_valid": False,
            "leaf_mismatches": np.nan,
            "margin_error": np.nan,
            "validation_pass": False
        }

    # Convert standardized coordinates to original feature coordinates
    original_input = (
        np.asarray(scaled_input, dtype=np.float64)
        * feature_stds + feature_means
    )

    input_f32 = original_input.astype(np.float32)

    lb = evaluation_lower_bounds_f32[sample_index]
    ub = evaluation_upper_bounds_f32[sample_index]

    bounds_valid = bool(
        np.all(original_input >= lb.astype(np.float64) - 1e-10)
        and np.all(original_input <= ub.astype(np.float64) + 1e-10)
        and np.all(input_f32 >= lb)
        and np.all(input_f32 <= ub)
    )

    input_df = pd.DataFrame([input_f32], columns=X.columns)
    dmatrix = xgb.DMatrix(input_df)

    actual_leaves = basic_booster.predict(
        dmatrix, pred_leaf=True
    )[0]

    actual_margin = float(
        basic_booster.predict(
            dmatrix, output_margin=True
        )[0]
    )

    mismatches = sum(
        int(actual_leaves[t]) != selected_leaves[t]
        for t in range(len(leaf_paths))
    )

    margin_error = abs(float(milp_margin) - actual_margin)

    passed = (
        bounds_valid
        and mismatches == 0
        and margin_error < 1e-5
    )

    return {
        "sample": sample_index,
        "bounds_valid": bounds_valid,
        "leaf_mismatches": mismatches,
        "milp_margin": float(milp_margin),
        "actual_margin": actual_margin,
        "margin_error": margin_error,
        "validation_pass": passed
    }


stable_basic_min_validation_df = pd.DataFrame([
    validate_stable_basic(
        i,
        stable_basic_min_inputs[i],
        stable_basic_min_selected[i],
        stable_basic_min_df.loc[i, "milp_margin"]
    )
    for i in range(NUM_EVAL_SAMPLES)
])

stable_basic_max_validation_df = pd.DataFrame([
    validate_stable_basic(
        i,
        stable_basic_max_inputs[i],
        stable_basic_max_selected[i],
        stable_basic_max_df.loc[i, "milp_margin"]
    )
    for i in range(NUM_EVAL_SAMPLES)
])

print("STABLE BASIC MILP MIN")
print("Validated:",
      stable_basic_min_validation_df["validation_pass"].sum(), "/114")
print("Leaf mismatches:",
      stable_basic_min_validation_df["leaf_mismatches"].sum())
print("Max margin error:",
      stable_basic_min_validation_df["margin_error"].max())

print("\nSTABLE BASIC MILP MAX")
print("Validated:",
      stable_basic_max_validation_df["validation_pass"].sum(), "/114")
print("Leaf mismatches:",
      stable_basic_max_validation_df["leaf_mismatches"].sum())
print("Max margin error:",
      stable_basic_max_validation_df["margin_error"].max())

overall_pass = (
    stable_basic_min_validation_df["validation_pass"].all()
    and stable_basic_max_validation_df["validation_pass"].all()
)

print("\nOverall validation PASS:", overall_pass)


# CELL NUMBER: 96
# Step 87: Quantitative Comparison - Basic vs Optimized MILP

import numpy as np
import pandas as pd

# Total reachable leaf variables across all samples
optimized_leaf_counts = [
    sum(
        len(evaluation_reachable_leaves[i][tree_id])
        for tree_id in range(len(leaf_paths))
    )
    for i in range(NUM_EVAL_SAMPLES)
]

basic_leaf_count = sum(len(paths) for paths in leaf_paths)

# Runtime comparison
basic_total_runtime = (
    stable_basic_min_df["runtime_seconds"].sum()
    + stable_basic_max_df["runtime_seconds"].sum()
)

optimized_total_runtime = (
    full_min_df["runtime_seconds"].sum()
    + full_max_df["runtime_seconds"].sum()
)

# Validation
basic_validated = (
    stable_basic_min_validation_df["validation_pass"].sum()
    + stable_basic_max_validation_df["validation_pass"].sum()
)

optimized_validated = (
    min_validation_df["validation_pass"].sum()
    + max_validation_df["validation_pass"].sum()
)

comparison_df = pd.DataFrame([
    {
        "method": "Basic MILP",
        "mean_leaf_variables": basic_leaf_count,
        "total_runtime_seconds": basic_total_runtime,
        "validated_solutions": basic_validated,
        "validation_percentage": 100 * basic_validated / (2 * NUM_EVAL_SAMPLES)
    },
    {
        "method": "Optimized MILP",
        "mean_leaf_variables": np.mean(optimized_leaf_counts),
        "total_runtime_seconds": optimized_total_runtime,
        "validated_solutions": optimized_validated,
        "validation_percentage": 100 * optimized_validated / (2 * NUM_EVAL_SAMPLES)
    }
])

speedup = basic_total_runtime / optimized_total_runtime

leaf_reduction = (
    1 - np.mean(optimized_leaf_counts) / basic_leaf_count
) * 100

print("COMPARISON RESULTS")
display(comparison_df)

print("\nSpeedup:", round(speedup, 3), "x")
print("Average leaf-variable reduction:", round(leaf_reduction, 2), "%")
print("Average optimized leaf variables:",
      round(np.mean(optimized_leaf_counts), 2))
print("Basic leaf variables:", basic_leaf_count)

comparison_df.to_csv(
    "basic_vs_optimized_milp_comparison.csv",
    index=False
)

print("\nComparison saved successfully.")


# CELL NUMBER: 97
# Step 88: Empirical Random Attack Baseline

import numpy as np
import pandas as pd
import time
import xgboost as xgb

ATTACK_BUDGET = 1000
ATTACK_SEED = 42

rng = np.random.default_rng(ATTACK_SEED)

attack_results = []

booster = best_model.get_booster()

attack_start = time.perf_counter()

for i in range(NUM_EVAL_SAMPLES):

    original = evaluation_samples_f32[i]
    lower = evaluation_lower_bounds_f32[i]
    upper = evaluation_upper_bounds_f32[i]

    original_df = pd.DataFrame([original], columns=X.columns)

    original_prediction = int(
        booster.predict(
            xgb.DMatrix(original_df)
        )[0] >= 0.5
    )

    # Generate random candidates inside the permitted box
    candidates = rng.uniform(
        lower.astype(np.float64),
        upper.astype(np.float64),
        size=(ATTACK_BUDGET, len(X.columns))
    ).astype(np.float32)

    candidates_df = pd.DataFrame(
        candidates,
        columns=X.columns
    )

    candidate_predictions = booster.predict(
        xgb.DMatrix(candidates_df)
    )

    changed_indices = np.where(
        (candidate_predictions >= 0.5).astype(int)
        != original_prediction
    )[0]

    attack_found = len(changed_indices) > 0

    if attack_found:
        first_found = int(changed_indices[0])
        queries_used = first_found + 1
        adversarial_margin = float(
            booster.predict(
                xgb.DMatrix(
                    candidates_df.iloc[[first_found]]
                ),
                output_margin=True
            )[0]
        )
    else:
        queries_used = ATTACK_BUDGET
        adversarial_margin = np.nan

    attack_results.append({
        "sample": i,
        "original_prediction": original_prediction,
        "attack_found": attack_found,
        "queries_used": queries_used,
        "attack_budget": ATTACK_BUDGET,
        "adversarial_margin": adversarial_margin
    })

    if (i + 1) % 10 == 0:
        print(f"Completed {i + 1}/{NUM_EVAL_SAMPLES} samples")

attack_runtime = time.perf_counter() - attack_start

attack_df = pd.DataFrame(attack_results)

print("\nRandom attack completed.")
print("Attack successes:", int(attack_df["attack_found"].sum()))
print("Attack failures:", int((~attack_df["attack_found"]).sum()))
print("Attack success rate (%):",
      round(100 * attack_df["attack_found"].mean(), 2))
print("Total queries:",
      int(attack_df["queries_used"].sum()))
print("Total runtime:",
      round(attack_runtime, 4), "seconds")
print("Mean queries per sample:",
      round(attack_df["queries_used"].mean(), 2))

attack_df.to_csv("random_attack_results.csv", index=False)
print("Attack results saved.")


# CELL NUMBER: 98
# Step 89: Compare Random Attack with MILP Results

comparison_attack_df = robustness_df[
    ["sample", "robustness_status", "validation_pass"]
].merge(
    attack_df[
        ["sample", "attack_found", "queries_used"]
    ],
    on="sample",
    how="inner"
)

print("MILP vs RANDOM ATTACK")
print("\nContingency table:")
display(pd.crosstab(
    comparison_attack_df["robustness_status"],
    comparison_attack_df["attack_found"],
    rownames=["MILP status"],
    colnames=["Random attack found"]
))

# Check consistency
attack_on_robust = comparison_attack_df[
    (comparison_attack_df["robustness_status"] == "ROBUST")
    & (comparison_attack_df["attack_found"])
]

missed_non_robust = comparison_attack_df[
    (comparison_attack_df["robustness_status"] == "NON_ROBUST")
    & (~comparison_attack_df["attack_found"])
]

print("\nAttack found on MILP-ROBUST samples:",
      len(attack_on_robust))

print("Attacks missed on MILP-NON_ROBUST samples:",
      len(missed_non_robust))

print("\nMILP robust samples:",
      (comparison_attack_df["robustness_status"] == "ROBUST").sum())

print("MILP non-robust samples:",
      (comparison_attack_df["robustness_status"] == "NON_ROBUST").sum())

print("Random attack successes:",
      comparison_attack_df["attack_found"].sum())

print("Random attack failures:",
      (~comparison_attack_df["attack_found"]).sum())

if len(attack_on_robust) == 0:
    print("\nConsistency check: PASS")
else:
    print("\nConsistency check: REVIEW REQUIRED")

comparison_attack_df.to_csv(
    "milp_vs_random_attack_comparison.csv",
    index=False
)

print("\nComparison saved successfully.")


# CELL NUMBER: 99
# Step 90: Analyze Random Attack Missed Counterexamples

missed_samples = comparison_attack_df[
    (comparison_attack_df["robustness_status"] == "NON_ROBUST")
    & (~comparison_attack_df["attack_found"])
]["sample"].tolist()

missed_analysis = robustness_df[
    robustness_df["sample"].isin(missed_samples)
][[
    "sample",
    "original_margin",
    "minimum_margin",
    "maximum_margin",
    "robustness_status"
]].copy()

missed_analysis["distance_to_boundary_after_optimization"] = np.where(
    missed_analysis["original_margin"] < 0,
    missed_analysis["maximum_margin"].abs(),
    missed_analysis["minimum_margin"].abs()
)

print("Missed counterexample samples:", missed_samples)
print("\nDetailed analysis:")
display(missed_analysis)

print("\nAll missed samples cross the decision boundary:",
      bool(
          (
              (missed_analysis["minimum_margin"] < 0)
              & (missed_analysis["maximum_margin"] >= 0)
          ).all()
          or
          (
              (missed_analysis["minimum_margin"] <= 0)
              & (missed_analysis["maximum_margin"] > 0)
          ).all()
      )
)

missed_analysis.to_csv(
    "random_attack_missed_samples_analysis.csv",
    index=False
)


# CELL NUMBER: 100
# Step 91: Initial Tree-wise Abstraction

abstraction_results = []

for i in range(NUM_EVAL_SAMPLES):

    tree_lower_sum = 0.0
    tree_upper_sum = 0.0
    total_reachable = 0

    for tree_id, paths in enumerate(leaf_paths):

        reachable = evaluation_reachable_leaves[i][tree_id]

        leaf_values = [
            float(leaf["leaf_value"])
            for leaf in reachable
        ]

        if not leaf_values:
            raise RuntimeError(
                f"No reachable leaves: sample={i}, tree={tree_id}"
            )

        tree_lower_sum += min(leaf_values)
        tree_upper_sum += max(leaf_values)
        total_reachable += len(reachable)

    abstract_min_margin = (
        float(corrected_base_margin) + tree_lower_sum
    )

    abstract_max_margin = (
        float(corrected_base_margin) + tree_upper_sum
    )

    if abstract_max_margin < 0:
        abstract_status = "ROBUST"
    elif abstract_min_margin >= 0:
        abstract_status = "ROBUST"
    else:
        abstract_status = "UNKNOWN"

    abstraction_results.append({
        "sample": i,
        "abstract_min_margin": abstract_min_margin,
        "abstract_max_margin": abstract_max_margin,
        "abstract_status": abstract_status,
        "reachable_leaf_count": total_reachable
    })

abstraction_df = pd.DataFrame(abstraction_results)

print("INITIAL ABSTRACTION RESULTS")
print("\nStatus counts:")
display(abstraction_df["abstract_status"].value_counts().to_frame("samples"))

print("\nComparison with exact MILP:")
display(pd.crosstab(
    robustness_df["robustness_status"],
    abstraction_df["abstract_status"],
    rownames=["MILP"],
    colnames=["Abstraction"]
))

abstraction_df.to_csv(
    "initial_abstraction_results.csv",
    index=False
)

print("\nInitial abstraction results saved.")


# CELL NUMBER: 101
# Step 92: Abstraction Refinement using Optimized MILP

import time

unknown_samples = abstraction_df[
    abstraction_df["abstract_status"] == "UNKNOWN"
]["sample"].astype(int).tolist()

refinement_results = []

refinement_start = time.perf_counter()

for position, i in enumerate(unknown_samples, start=1):

    # Solve exact minimum and maximum margins
    sample_start = time.perf_counter()

    min_solver, min_x, min_leaves = build_scaled_robustness_milp(
        i, objective="min"
    )
    min_status = min_solver.Solve()

    max_solver, max_x, max_leaves = build_scaled_robustness_milp(
        i, objective="max"
    )
    max_status = max_solver.Solve()

    if (
        min_status != pywraplp.Solver.OPTIMAL
        or max_status != pywraplp.Solver.OPTIMAL
    ):
        refinement_results.append({
            "sample": i,
            "refinement_status": "SOLVER_FAILURE",
            "minimum_margin": np.nan,
            "maximum_margin": np.nan,
            "refinement_runtime": time.perf_counter() - sample_start
        })
        continue

    min_margin = float(min_solver.Objective().Value())
    max_margin = float(max_solver.Objective().Value())

    if max_margin < 0 or min_margin >= 0:
        refined_status = "ROBUST"
    else:
        refined_status = "NON_ROBUST"

    refinement_results.append({
        "sample": i,
        "refinement_status": refined_status,
        "minimum_margin": min_margin,
        "maximum_margin": max_margin,
        "refinement_runtime": time.perf_counter() - sample_start
    })

    if position % 10 == 0:
        print(f"Refined {position}/{len(unknown_samples)} samples")

refinement_runtime = time.perf_counter() - refinement_start

refinement_df = pd.DataFrame(refinement_results)

print("\nABSTRACTION REFINEMENT COMPLETED")
print("Unknown samples:", len(unknown_samples))
print("Successfully refined:",
      (refinement_df["refinement_status"] != "SOLVER_FAILURE").sum())
print("Solver failures:",
      (refinement_df["refinement_status"] == "SOLVER_FAILURE").sum())
print("Total refinement runtime:",
      round(refinement_runtime, 4), "seconds")

print("\nRefinement status counts:")
display(refinement_df["refinement_status"].value_counts().to_frame("samples"))

refinement_df.to_csv(
    "abstraction_refinement_results.csv",
    index=False
)
print("\nRefinement results saved.")


# CELL NUMBER: 102
# Step 93: Final Abstraction-Refinement Validation

final_ar_df = abstraction_df[
    ["sample", "abstract_status"]
].copy()

final_ar_df["final_ar_status"] = final_ar_df["abstract_status"]

refinement_map = refinement_df.set_index("sample")["refinement_status"]

for idx, row in final_ar_df.iterrows():
    if row["abstract_status"] == "UNKNOWN":
        sample_id = int(row["sample"])
        refined_status = refinement_map.get(
            sample_id, "SOLVER_FAILURE"
        )
        final_ar_df.at[idx, "final_ar_status"] = refined_status

final_ar_df = final_ar_df.merge(
    robustness_df[["sample", "robustness_status"]],
    on="sample",
    how="left"
)

final_ar_df["status_match"] = (
    final_ar_df["final_ar_status"]
    == final_ar_df["robustness_status"]
)

print("FINAL ABSTRACTION-REFINEMENT VALIDATION")
print("\nFinal status counts:")
display(
    final_ar_df["final_ar_status"]
    .value_counts()
    .to_frame("samples")
)

print("\nAgreement with optimized MILP:")
print(
    final_ar_df["status_match"].sum(),
    "/",
    len(final_ar_df)
)

print("Agreement percentage:",
      round(100 * final_ar_df["status_match"].mean(), 2), "%")

print("\nConfusion matrix:")
display(pd.crosstab(
    final_ar_df["robustness_status"],
    final_ar_df["final_ar_status"],
    rownames=["Optimized MILP"],
    colnames=["Abstraction Refinement"]
))

print("\nSolver failures:",
      (final_ar_df["final_ar_status"] == "SOLVER_FAILURE").sum())

print("\nFinal validation PASS:",
      bool(
          final_ar_df["status_match"].all()
          and len(final_ar_df) == NUM_EVAL_SAMPLES
          and (final_ar_df["final_ar_status"] != "SOLVER_FAILURE").all()
      )
)

final_ar_df.to_csv(
    "final_abstraction_refinement_validation.csv",
    index=False
)

print("\nFinal validation saved.")


# CELL NUMBER: 103
# Step 94: Abstraction-Refinement Runtime Analysis

import time

# Re-measure abstraction runtime
abstraction_start = time.perf_counter()

for i in range(NUM_EVAL_SAMPLES):
    for tree_id in range(len(leaf_paths)):
        reachable = evaluation_reachable_leaves[i][tree_id]
        values = [leaf["leaf_value"] for leaf in reachable]

        _ = min(values)
        _ = max(values)

abstraction_runtime = time.perf_counter() - abstraction_start

# Refinement runtime measured in Step 92
total_ar_runtime = abstraction_runtime + refinement_runtime

# Optimized full MILP runtime
optimized_runtime = (
    full_min_df["runtime_seconds"].sum()
    + full_max_df["runtime_seconds"].sum()
)

runtime_comparison_df = pd.DataFrame([
    {
        "method": "Optimized MILP",
        "runtime_seconds": optimized_runtime,
        "samples_processed": NUM_EVAL_SAMPLES
    },
    {
        "method": "Abstraction + Refinement",
        "runtime_seconds": total_ar_runtime,
        "samples_processed": NUM_EVAL_SAMPLES
    }
])

print("RUNTIME COMPARISON")
display(runtime_comparison_df)

print("\nAbstraction runtime:",
      round(abstraction_runtime, 6), "seconds")

print("Refinement runtime:",
      round(refinement_runtime, 6), "seconds")

print("Total AR runtime:",
      round(total_ar_runtime, 6), "seconds")

print("Optimized MILP runtime:",
      round(optimized_runtime, 6), "seconds")

if total_ar_runtime > 0:
    print("Runtime speedup:",
          round(optimized_runtime / total_ar_runtime, 3), "x")

runtime_comparison_df.to_csv(
    "abstraction_refinement_runtime_comparison.csv",
    index=False
)

print("\nRuntime comparison saved.")


# CELL NUMBER: 104
# Step 95: Ablation Study Summary

ablation_df = pd.DataFrame([
    {
        "configuration": "Basic MILP (No Pruning)",
        "mean_leaf_variables": 363.0,
        "runtime_seconds": basic_total_runtime,
        "validated_solutions": 228,
        "agreement_percentage": 100.0
    },
    {
        "configuration": "Optimized MILP (Reachability Pruning)",
        "mean_leaf_variables": float(np.mean(optimized_leaf_counts)),
        "runtime_seconds": optimized_runtime,
        "validated_solutions": 228,
        "agreement_percentage": 100.0
    },
    {
        "configuration": "Abstraction + Refinement",
        "mean_leaf_variables": np.nan,
        "runtime_seconds": total_ar_runtime,
        "validated_solutions": 114,
        "agreement_percentage": 100.0
    }
])

print("ABLATION STUDY SUMMARY")
display(ablation_df)

print("\nLeaf reduction:",
      round(leaf_reduction, 2), "%")

print("Optimized MILP speedup over Basic:",
      round(basic_total_runtime / optimized_runtime, 3), "x")

print("Abstraction-Refinement speedup over Optimized MILP:",
      round(optimized_runtime / total_ar_runtime, 3), "x")

ablation_df.to_csv("ablation_study_summary.csv", index=False)

print("\nAblation summary saved.")


# CELL NUMBER: 105
# Step 96: PySAT Environment Check

try:
    from pysat.solvers import Solver
    from pysat.pb import PBEnc
    from pysat.card import CardEnc, EncType
    import pysat

    print("PySAT version:", pysat.__version__)
    print("SAT Solver available:", True)
    print("Pseudo-Boolean encoding available:", True)
    print("Cardinality encoding available:", True)

    with Solver(name="g3") as test_solver:
        test_solver.add_clause([1])
        test_solver.add_clause([-1, 2])
        sat_status = test_solver.solve()

    print("SAT test result:", sat_status)
    print("\nSAT environment check: PASS")

except Exception as e:
    print("SAT environment check: FAILED")
    print(type(e).__name__, str(e))


# CELL NUMBER: 106
# Step 97: SAT Baseline - Single Sample Pilot

import numpy as np
from pysat.solvers import Solver
from pysat.pb import PBEnc

SAMPLE_ID = 0
SCALE = 1_000_000

lb = evaluation_lower_bounds_f32[SAMPLE_ID]
ub = evaluation_upper_bounds_f32[SAMPLE_ID]

# Original prediction and margin
sample_df = pd.DataFrame(
    evaluation_samples_f32[SAMPLE_ID:SAMPLE_ID+1],
    columns=X.columns
)
original_margin = float(
    basic_booster.predict(
        xgb.DMatrix(sample_df),
        output_margin=True
    )[0]
)

if original_margin >= 0:
    raise NotImplementedError(
        "This pilot cell currently encodes attacks from negative-margin samples only."
    )

# Build reachable leaf candidates and their feasible intervals
candidates = []
var_id = 0

for tree_id, paths in enumerate(leaf_paths):
    reachable_ids = {
        leaf["leaf_id"]
        for leaf in evaluation_reachable_leaves[SAMPLE_ID][tree_id]
    }

    tree_candidates = []

    for leaf in paths:
        if leaf["leaf_id"] not in reachable_ids:
            continue

        lower = lb.astype(np.float64).copy()
        upper = ub.astype(np.float64).copy()

        for condition in leaf["path"]:
            j = condition["feature_index"]
            threshold = np.float32(condition["threshold"])

            if condition["direction"] == "less":
                upper[j] = min(
                    upper[j],
                    float(np.nextafter(threshold, np.float32(-np.inf)))
                )
            else:
                lower[j] = max(lower[j], float(threshold))

        if np.any(lower > upper):
            continue

        var_id += 1
        tree_candidates.append({
            "var": var_id,
            "tree_id": tree_id,
            "leaf_id": leaf["leaf_id"],
            "leaf_value": float(leaf["leaf_value"]),
            "lower": lower,
            "upper": upper
        })

    if not tree_candidates:
        raise RuntimeError(f"No feasible leaf candidates for tree {tree_id}")

    candidates.append(tree_candidates)

# Create SAT clauses
clauses = []

# Exactly one leaf per tree
for tree_candidates in candidates:
    variables = [item["var"] for item in tree_candidates]

    # At least one
    clauses.append(variables)

    # At most one
    for i in range(len(variables)):
        for j in range(i + 1, len(variables)):
            clauses.append([-variables[i], -variables[j]])

# Forbid incompatible leaf pairs across different trees
incompatibility_count = 0

for tree_a in range(len(candidates)):
    for tree_b in range(tree_a + 1, len(candidates)):
        for a in candidates[tree_a]:
            for b in candidates[tree_b]:
                incompatible = (
                    np.any(np.maximum(a["lower"], b["lower"]) >
                           np.minimum(a["upper"], b["upper"]))
                )

                if incompatible:
                    clauses.append([-a["var"], -b["var"]])
                    incompatibility_count += 1

# Encode class-change condition: margin >= 0
# margin = base_margin + sum(leaf_value * selected_leaf)
weighted_literals = []
weighted_coefficients = []
constant_offset = int(round(corrected_base_margin * SCALE))

for tree_candidates in candidates:
    for item in tree_candidates:
        coefficient = int(round(item["leaf_value"] * SCALE))

        if coefficient > 0:
            weighted_literals.append(item["var"])
            weighted_coefficients.append(coefficient)

        elif coefficient < 0:
            weighted_literals.append(-item["var"])
            weighted_coefficients.append(-coefficient)
            constant_offset += coefficient

required_bound = int(np.ceil(-constant_offset))

pb_cnf = PBEnc.geq(
    lits=weighted_literals,
    weights=weighted_coefficients,
    bound=required_bound,
    top_id=var_id
)

clauses.extend(pb_cnf.clauses)

# Solve
with Solver(name="g3", bootstrap_with=clauses) as sat_solver:
    sat_status = sat_solver.solve()
    sat_model = sat_solver.get_model() if sat_status else None

print("SAT BASELINE PILOT")
print("------------------------------")
print("Sample:", SAMPLE_ID)
print("Trees:", len(candidates))
print("Reachable leaf variables:", var_id)
print("Incompatibility clauses:", incompatibility_count)
print("Total SAT clauses:", len(clauses))
print("Original margin:", original_margin)
print("SAT result:", "SAT" if sat_status else "UNSAT")

if sat_status:
    selected = set(lit for lit in sat_model if lit > 0)
    selected_count = sum(
        item["var"] in selected
        for tree_candidates in candidates
        for item in tree_candidates
    )
    print("Selected leaves:", selected_count)
    print("Expected selected leaves:", len(candidates))

print("\nSAT pilot completed.")


# CELL NUMBER: 107
# Step 97 - FIX: Explicit PB Encoding

import numpy as np
from pysat.solvers import Solver
from pysat.pb import PBEnc, EncType

# Keep the variables and clauses built in the previous cell's logic.
# Rebuild the PB encoding using the explicit BDD encoder.

weighted_literals = []
weighted_coefficients = []
constant_offset = int(round(corrected_base_margin * SCALE))

for tree_candidates in candidates:
    for item in tree_candidates:
        coefficient = int(round(item["leaf_value"] * SCALE))

        if coefficient > 0:
            weighted_literals.append(item["var"])
            weighted_coefficients.append(coefficient)

        elif coefficient < 0:
            weighted_literals.append(-item["var"])
            weighted_coefficients.append(-coefficient)
            constant_offset += coefficient

required_bound = int(np.ceil(-constant_offset))

if not weighted_literals:
    raise RuntimeError("No weighted literals available for PB encoding.")

pb_cnf = PBEnc.geq(
    lits=weighted_literals,
    weights=weighted_coefficients,
    bound=required_bound,
    top_id=var_id,
    encoding=EncType.bdd
)

# Rebuild the full clause list without duplicating old PB clauses
sat_clauses = list(clauses[:-(len(pb_cnf.clauses))]) if False else []

# Reconstruct structural clauses from the original clauses:
# The original clauses contain the PB clauses at the end only if
# the previous cell reached the PB encoding stage. It failed before
# extending clauses, so 'clauses' still contains structural clauses.
sat_clauses = list(clauses)
sat_clauses.extend(pb_cnf.clauses)

with Solver(name="g3", bootstrap_with=sat_clauses) as sat_solver:
    sat_status = sat_solver.solve()
    sat_model = sat_solver.get_model() if sat_status else None

print("SAT BASELINE PILOT")
print("------------------------------")
print("Sample:", SAMPLE_ID)
print("Trees:", len(candidates))
print("Leaf variables:", var_id)
print("Structural clauses:", len(clauses))
print("PB clauses:", len(pb_cnf.clauses))
print("Total clauses:", len(sat_clauses))
print("Original margin:", original_margin)
print("SAT result:", "SAT" if sat_status else "UNSAT")

if sat_status:
    selected = set(lit for lit in sat_model if lit > 0)
    selected_count = sum(
        item["var"] in selected
        for tree_candidates in candidates
        for item in tree_candidates
    )
    print("Selected leaves:", selected_count)
    print("Expected selected leaves:", len(candidates))

print("\nSAT pilot completed.")


# CELL NUMBER: 108
# Step 98: Diagnose PySAT PB Encoder Compatibility

import inspect
from pysat.pb import PBEnc, EncType

print("PBEnc.geq signature:")
print(inspect.signature(PBEnc.geq))

print("\nAvailable EncType constants:")
for name in dir(EncType):
    if not name.startswith("_"):
        value = getattr(EncType, name)
        if isinstance(value, int):
            print(name, "=", value)

print("\nPBEnc source location:")
print(inspect.getfile(PBEnc))

print("\nPySAT PB encoder compatibility check completed.")


# CELL NUMBER: 109
# Step 99: SAT State Check

required_vars = [
    "candidates",
    "clauses",
    "var_id",
    "SAMPLE_ID",
    "original_margin",
    "corrected_base_margin",
    "leaf_paths",
    "evaluation_reachable_leaves"
]

for name in required_vars:
    print(f"{name}: {'AVAILABLE' if name in globals() else 'MISSING'}")

print("\nPySAT solver test:")
from pysat.solvers import Solver

with Solver(name="g3") as solver:
    solver.add_clause([1, 2])
    solver.add_clause([-1])
    solver.add_clause([-2])
    print("Expected UNSAT:", not solver.solve())


# CELL NUMBER: 110
# Step 100: SAT Attack Encoding Without PBEnc

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
import numpy as np

# Convert signed weighted sum into a Boolean threshold circuit.
# Each selected leaf contributes its integer-scaled score.

SCALE = 1_000_000
offset = int(round(corrected_base_margin * SCALE))

positive_terms = []
negative_terms = []

for tree_candidates in candidates:
    for item in tree_candidates:
        weight = int(round(item["leaf_value"] * SCALE))
        if weight > 0:
            positive_terms.append((item["var"], weight))
        elif weight < 0:
            negative_terms.append((item["var"], -weight))
            offset += weight

# Build a unary threshold representation using repeated literals.
# This is a pilot encoding; reject excessively large instances.
terms = positive_terms + negative_terms
total_weight = sum(weight for _, weight in terms)

print("Positive weighted terms:", len(positive_terms))
print("Negative weighted terms:", len(negative_terms))
print("Total integer weight:", total_weight)
print("Required threshold:", -offset)

if total_weight > 200000:
    print("Unary encoding would be too large; use a binary adder circuit next.")
else:
    print("Unary encoding size is manageable.")


# CELL NUMBER: 111
# Step 101: Binary Weighted-Sum SAT Encoding

from pysat.solvers import Solver
from pysat.card import CardEnc, EncType
from pysat.formula import IDPool
from pysat.pb import PBEnc
import math

# Verify that the binary arithmetic encoding can be constructed
# without relying on PBEnc's incompatible backend.

vpool = IDPool(start_from=var_id + 1)

def make_and(a, b, clauses):
    z = vpool.id()
    clauses.extend([[-z, a], [-z, b], [z, -a, -b]])
    return z

def make_xor(a, b, clauses):
    z = vpool.id()
    clauses.extend([
        [-a, -b, -z],
        [a, b, -z],
        [a, -b, z],
        [-a, b, z]
    ])
    return z

def make_majority(a, b, c, clauses):
    z = vpool.id()
    clauses.extend([
        [-a, -b, z],
        [-a, -c, z],
        [-b, -c, z],
        [a, b, -z],
        [a, c, -z],
        [b, c, -z]
    ])
    return z

def add_binary_constant(bits, constant, clauses):
    carry = None
    result = []

    for i, bit in enumerate(bits):
        const_bit = (constant >> i) & 1

        if const_bit == 0:
            if carry is None:
                result.append(bit)
            else:
                result.append(make_xor(bit, carry, clauses))
                carry = make_and(bit, carry, clauses)
        else:
            if carry is None:
                result.append(-bit)
                carry = bit
            else:
                temp = make_xor(bit, carry, clauses)
                result.append(-temp)
                carry = make_majority(bit, carry, -bit, clauses)

    if carry is not None:
        result.append(carry)

    return result

print("Binary SAT circuit helpers created.")
print("Auxiliary variable pool starts at:", var_id + 1)
print("Ready for weighted-sum circuit construction.")


# CELL NUMBER: 112
# Step 102: Verify Binary Adder Logic

def add_binary_numbers(a, b):
    width = max(a.bit_length(), b.bit_length()) + 1
    result = []
    carry = 0

    for i in range(width):
        abit = (a >> i) & 1
        bbit = (b >> i) & 1

        total = abit + bbit + carry
        result.append(total & 1)
        carry = total >> 1

    return sum(bit << i for i, bit in enumerate(result))

test_cases = [
    (0, 0),
    (1, 1),
    (7, 9),
    (127, 129),
    (7864975, 7094144)
]

for a, b in test_cases:
    result = add_binary_numbers(a, b)
    print(f"{a} + {b} = {result} | PASS: {result == a+b}")

print("\nBinary arithmetic tests completed.")


# CELL NUMBER: 113
# Step 103: Full-Adder SAT Circuit

from pysat.formula import IDPool
from pysat.solvers import Solver

vpool = IDPool(start_from=var_id + 1)
sat_clauses = list(clauses)

def gate_xor(a, b, out, clauses):
    clauses.extend([
        [-a, -b, -out],
        [a, b, -out],
        [a, -b, out],
        [-a, b, out]
    ])

def gate_and(a, b, out, clauses):
    clauses.extend([
        [-out, a],
        [-out, b],
        [out, -a, -b]
    ])

def gate_or(a, b, out, clauses):
    clauses.extend([
        [a, b, -out],
        [-a, out],
        [-b, out]
    ])

def full_adder(a, b, carry_in, clauses):
    s1 = vpool.id()
    gate_xor(a, b, s1, clauses)

    sum_bit = vpool.id()
    gate_xor(s1, carry_in, sum_bit, clauses)

    c1 = vpool.id()
    gate_and(a, b, c1, clauses)

    c2 = vpool.id()
    gate_and(s1, carry_in, c2, clauses)

    carry_out = vpool.id()
    gate_or(c1, c2, carry_out, clauses)

    return sum_bit, carry_out

# Test the full adder truth table using a separate SAT solver.
truth_table_pass = True

for a in [0, 1]:
    for b in [0, 1]:
        for c in [0, 1]:
            test_pool = IDPool()
            test_clauses = []

            av, bv, cv = [test_pool.id() for _ in range(3)]
            s, carry = full_adder(av, bv, cv, test_clauses)

            assumptions = [
                av if a else -av,
                bv if b else -bv,
                cv if c else -cv
            ]

            with Solver(name="g3", bootstrap_with=test_clauses) as solver:
                solver.solve(assumptions=assumptions)
                model = set(solver.get_model())

            actual_sum = int(s in model)
            actual_carry = int(carry in model)

            if (actual_sum, actual_carry) != ((a+b+c) % 2, (a+b+c) // 2):
                truth_table_pass = False

print("Full-adder truth table PASS:", truth_table_pass)
print("SAT auxiliary variables:", vpool.top)
print("SAT circuit initialized:", truth_table_pass)


# CELL NUMBER: 114
# Step 104: Weighted Binary Sum Circuit

import math

# Rebuild the signed weighted terms
positive_terms = []
negative_terms = []
offset = int(round(corrected_base_margin * SCALE))

for tree_candidates in candidates:
    for item in tree_candidates:
        weight = int(round(item["leaf_value"] * SCALE))

        if weight > 0:
            positive_terms.append((item["var"], weight))
        elif weight < 0:
            negative_terms.append((item["var"], -weight))
            offset += weight

# Convert signed sum into positive weighted sum
# offset + positive_sum - negative_sum >= 0
# is equivalent to:
# positive_sum + (W - negative_sum) >= W
W = sum(weight for _, weight in negative_terms)
target = W - offset

terms = positive_terms + [
    (literal, weight)
    for literal, weight in negative_terms
]

print("Positive terms:", len(positive_terms))
print("Negative terms:", len(negative_terms))
print("Negative weight offset:", W)
print("Required positive threshold:", target)
print("Total weighted terms:", len(terms))

if target <= 0:
    print("Class-change condition is automatically satisfied.")
elif target > sum(weight for _, weight in terms):
    print("Class-change condition is impossible.")
else:
    print("Weighted threshold is feasible for SAT encoding.")

print("\nWeighted-sum formulation prepared.")


# CELL NUMBER: 115
# Step 105: Independent Weighted-Sum Check

positive_sum = sum(weight for _, weight in positive_terms)
negative_sum = sum(weight for _, weight in negative_terms)

min_possible = corrected_base_margin * SCALE - negative_sum
max_possible = corrected_base_margin * SCALE + positive_sum

print("Base margin (scaled):", corrected_base_margin * SCALE)
print("Positive leaf contribution:", positive_sum)
print("Negative leaf contribution:", negative_sum)

print("Theoretical lower bound:", min_possible)
print("Theoretical upper bound:", max_possible)

print("Required class boundary: 0")

print(
    "Can class change by independent bounds:",
    max_possible >= 0
)

print(
    "Original margin:",
    original_margin
)


# CELL NUMBER: 116
# Step 106: Correct Signed Weighted Threshold

base_scaled = int(round(corrected_base_margin * SCALE))

positive_terms = []
negative_terms = []

for tree_candidates in candidates:
    for item in tree_candidates:
        weight = int(round(item["leaf_value"] * SCALE))

        if weight > 0:
            positive_terms.append((item["var"], weight))
        elif weight < 0:
            negative_terms.append((item["var"], -weight))

positive_total = sum(w for _, w in positive_terms)
negative_total = sum(w for _, w in negative_terms)

# Correct inequality:
# positive_sum - negative_sum + base_scaled >= 0
# Therefore:
# positive_sum >= negative_sum - base_scaled

required_positive = negative_total - base_scaled

print("Positive contribution:", positive_total)
print("Negative contribution:", negative_total)
print("Base margin:", base_scaled)
print("Required positive contribution:", required_positive)

print(
    "Independent upper-bound feasibility:",
    positive_total >= required_positive
)

print("\nCorrected signed threshold prepared.")


# CELL NUMBER: 117
# Step 107: Per-Tree Maximum Margin Bound

tree_min_contributions = []
tree_max_contributions = []

for tree_candidates in candidates:
    values = [item["leaf_value"] for item in tree_candidates]

    tree_min_contributions.append(min(values))
    tree_max_contributions.append(max(values))

minimum_margin_bound = (
    corrected_base_margin + sum(tree_min_contributions)
)

maximum_margin_bound = (
    corrected_base_margin + sum(tree_max_contributions)
)

print("Minimum abstract margin:", minimum_margin_bound)
print("Maximum abstract margin:", maximum_margin_bound)
print("Class boundary: 0")

print(
    "Abstract class-change possible:",
    maximum_margin_bound >= 0
)

print(
    "MILP maximum margin:",
    float(full_max_df.loc[
        full_max_df["sample_index"] == SAMPLE_ID,
        "max_margin"
    ].iloc[0])
    if "sample_index" in full_max_df.columns else "Check column names"
)


# CELL NUMBER: 118
# Step 108: SAT Feasibility Pre-check

print("Sample:", SAMPLE_ID)
print("Original margin:", original_margin)
print("Maximum abstract margin:", maximum_margin_bound)

if maximum_margin_bound < 0:
    print("\nSAT class-change condition: UNSAT")
    print("Reason: Even the independent per-tree maximum is below zero.")
else:
    print("\nSAT encoding is required.")
    print("The abstract bound does not rule out a class change.")


# CELL NUMBER: 119
# Step 109: Select a Non-Robust Sample for SAT

non_robust_rows = robustness_results_df[
    robustness_results_df["robustness_status"] == "NON_ROBUST"
]

print("Available NON_ROBUST samples:", len(non_robust_rows))

print(non_robust_rows.head())

print("\nAvailable columns:")
print(robustness_results_df.columns.tolist())


# CELL NUMBER: 120
# Step 109: Locate Robustness Results

possible_names = [
    "full_results_df",
    "full_robustness_df",
    "robustness_df",
    "final_results_df",
    "final_robustness_df",
    "full_min_df",
    "full_max_df"
]

for name in possible_names:
    if name in globals():
        obj = globals()[name]
        print(f"\nFOUND: {name}")
        if hasattr(obj, "columns"):
            print("Columns:", obj.columns.tolist())
            print(obj.head(3))
        else:
            print(type(obj))

print("\nVariables containing 'robust' or 'result':")
print([
    name for name in globals()
    if "robust" in name.lower() or "result" in name.lower()
])


# CELL NUMBER: 121
# Step 110: Prepare First Non-Robust Sample

non_robust_rows = robustness_df[
    robustness_df["robustness_status"] == "NON_ROBUST"
]

SAMPLE_ID = int(non_robust_rows.iloc[0]["sample"])

print("Selected sample:", SAMPLE_ID)
print("Original margin:",
      robustness_df.loc[
          robustness_df["sample"] == SAMPLE_ID,
          "original_margin"
      ].iloc[0])

print("Minimum margin:",
      robustness_df.loc[
          robustness_df["sample"] == SAMPLE_ID,
          "minimum_margin"
      ].iloc[0])

print("Maximum margin:",
      robustness_df.loc[
          robustness_df["sample"] == SAMPLE_ID,
          "maximum_margin"
      ].iloc[0])

# Rebuild reachable leaf candidates for this sample
candidates = []
var_id = 0

lb = evaluation_lower_bounds_f32[SAMPLE_ID]
ub = evaluation_upper_bounds_f32[SAMPLE_ID]

for tree_id, paths in enumerate(leaf_paths):
    reachable_ids = {
        leaf["leaf_id"]
        for leaf in evaluation_reachable_leaves[SAMPLE_ID][tree_id]
    }

    tree_candidates = []

    for leaf in paths:
        if leaf["leaf_id"] not in reachable_ids:
            continue

        lower = lb.astype(np.float64).copy()
        upper = ub.astype(np.float64).copy()

        for condition in leaf["path"]:
            j = condition["feature_index"]
            threshold = np.float32(condition["threshold"])

            if condition["direction"] == "less":
                upper[j] = min(
                    upper[j],
                    float(np.nextafter(threshold, np.float32(-np.inf)))
                )
            else:
                lower[j] = max(lower[j], float(threshold))

        if np.any(lower > upper):
            continue

        var_id += 1
        tree_candidates.append({
            "var": var_id,
            "tree_id": tree_id,
            "leaf_id": leaf["leaf_id"],
            "leaf_value": float(leaf["leaf_value"]),
            "lower": lower,
            "upper": upper
        })

    candidates.append(tree_candidates)

print("\nTrees prepared:", len(candidates))
print("Reachable leaf variables:", var_id)
print("All trees have candidates:",
      all(len(items) > 0 for items in candidates))


# CELL NUMBER: 122
# Step 111: SAT Structural Clauses

from pysat.solvers import Solver
from pysat.formula import IDPool

sat_clauses = []
vpool = IDPool(start_from=var_id + 1)

# Exactly one selected leaf per tree
for tree_candidates in candidates:
    variables = [item["var"] for item in tree_candidates]

    # At least one
    sat_clauses.append(variables)

    # At most one
    for i in range(len(variables)):
        for j in range(i + 1, len(variables)):
            sat_clauses.append([-variables[i], -variables[j]])

# Exclude pairs of leaves with incompatible feature intervals
incompatibility_count = 0

for tree_a in range(len(candidates)):
    for tree_b in range(tree_a + 1, len(candidates)):
        for a in candidates[tree_a]:
            for b in candidates[tree_b]:
                if np.any(
                    np.maximum(a["lower"], b["lower"]) >
                    np.minimum(a["upper"], b["upper"])
                ):
                    sat_clauses.append([-a["var"], -b["var"]])
                    incompatibility_count += 1

print("Trees:", len(candidates))
print("Leaf variables:", var_id)
print("Structural clauses:", len(sat_clauses))
print("Incompatible pairs:", incompatibility_count)

with Solver(name="g3", bootstrap_with=sat_clauses) as solver:
    structural_sat = solver.solve()

print("Structural feasibility:", structural_sat)


# CELL NUMBER: 123
# Step 112: Prepare Correct SAT Margin Inequality

WEIGHT_SCALE = 1_000_000

base_scaled = int(round(corrected_base_margin * WEIGHT_SCALE))

positive_terms = []
negative_terms = []

for tree_candidates in candidates:
    for leaf in tree_candidates:
        weight = int(round(leaf["leaf_value"] * WEIGHT_SCALE))

        if weight > 0:
            positive_terms.append((leaf["var"], weight))
        elif weight < 0:
            # Negative contribution:
            # -weight * NOT(selected_leaf)
            negative_terms.append((leaf["var"], abs(weight)))

negative_offset = sum(weight for _, weight in negative_terms)
required_bound = negative_offset - base_scaled

print("Base margin:", base_scaled)
print("Positive terms:", len(positive_terms))
print("Negative terms:", len(negative_terms))
print("Negative offset:", negative_offset)
print("Required weighted threshold:", required_bound)

# Upper bound: choose the best possible leaf independently in each tree.
abstract_max = corrected_base_margin + sum(
    max(leaf["leaf_value"] for leaf in tree_candidates)
    for tree_candidates in candidates
)

print("Independent per-tree maximum margin:", abstract_max)
print("Class-change condition potentially feasible:", abstract_max >= 0)


# CELL NUMBER: 124
# Step 113: Build SAT Boolean Gates

from pysat.formula import IDPool
from pysat.solvers import Solver

sat_clauses = list(sat_clauses)
vpool = IDPool(start_from=var_id + 1)

def new_var():
    return vpool.id()

def add_xor(a, b, out, clauses):
    clauses.extend([
        [-a, -b, -out],
        [a, b, -out],
        [a, -b, out],
        [-a, b, out]
    ])

def add_and(a, b, out, clauses):
    clauses.extend([
        [-a, -b, out],
        [a, -out],
        [b, -out]
    ])

def add_or(a, b, out, clauses):
    clauses.extend([
        [a, b, -out],
        [-a, out],
        [-b, out]
    ])

def add_full_adder(a, b, carry_in, clauses):
    xor1 = new_var()
    sum_bit = new_var()
    and1 = new_var()
    and2 = new_var()
    carry_out = new_var()

    add_xor(a, b, xor1, clauses)
    add_xor(xor1, carry_in, sum_bit, clauses)
    add_and(a, b, and1, clauses)
    add_and(xor1, carry_in, and2, clauses)
    add_or(and1, and2, carry_out, clauses)

    return sum_bit, carry_out

print("Boolean gate definitions created.")
print("Initial auxiliary variable ID:", vpool.top)
print("Structural clauses:", len(sat_clauses))


# CELL NUMBER: 125
# Step 114: Exhaustive Full Adder Test

from itertools import product

test_passed = True

for a_val, b_val, c_val in product([0, 1], repeat=3):
    test_pool = IDPool()
    test_clauses = []

    a = test_pool.id()
    b = test_pool.id()
    c = test_pool.id()

    sum_bit, carry_out = add_full_adder(
        a, b, c, test_clauses
    )

    assumptions = [
        a if a_val else -a,
        b if b_val else -b,
        c if c_val else -c
    ]

    with Solver(name="g3", bootstrap_with=test_clauses) as solver:
        assert solver.solve(assumptions=assumptions)
        model = set(solver.get_model())

    actual_sum = int(sum_bit in model)
    actual_carry = int(carry_out in model)

    expected = a_val + b_val + c_val

    if actual_sum != expected % 2 or actual_carry != expected // 2:
        test_passed = False
        print("Mismatch:", a_val, b_val, c_val)

print("Full Adder exhaustive test:", test_passed)


# CELL NUMBER: 126
# Step 115: Multi-bit Adder Validation

def add_binary_vectors(bits_a, bits_b, clauses):
    max_len = max(len(bits_a), len(bits_b))
    a = bits_a + [None] * (max_len - len(bits_a))
    b = bits_b + [None] * (max_len - len(bits_b))

    carry = None
    output = []

    for i in range(max_len):
        av = a[i]
        bv = b[i]

        if av is None and bv is None:
            output.append(carry)
            carry = None
            continue

        if av is None:
            av = bv
            bv = None

        if bv is None:
            if carry is None:
                output.append(av)
            else:
                s, carry = add_full_adder(
                    av, new_var(), carry, clauses
                )
                output.append(s)
            continue

        if carry is None:
            carry = new_var()
            clauses.append([-carry])
        s, carry = add_full_adder(av, bv, carry, clauses)
        output.append(s)

    if carry is not None:
        output.append(carry)

    return output

print("Multi-bit adder helper defined.")
print("Next: validate weighted-sum circuit before solving.")


# CELL NUMBER: 127
# Step 115 - Corrected: Multi-bit Adder

def add_binary_vectors(bits_a, bits_b, clauses):
    max_len = max(len(bits_a), len(bits_b))
    a = bits_a + [None] * (max_len - len(bits_a))
    b = bits_b + [None] * (max_len - len(bits_b))

    carry = None
    output = []

    for i in range(max_len):
        av, bv = a[i], b[i]

        if av is None and bv is None:
            if carry is None:
                output.append(None)
            else:
                output.append(carry)
                carry = None
            continue

        if av is None:
            av = bv
            bv = None

        if bv is None:
            if carry is None:
                output.append(av)
            else:
                s, carry = add_full_adder(
                    av, new_var(), carry, clauses
                )
                output.append(s)
            continue

        if carry is None:
            xor_ab = new_var()
            add_xor(av, bv, xor_ab, clauses)

            carry = new_var()
            add_and(av, bv, carry, clauses)

            output.append(xor_ab)
        else:
            s, carry = add_full_adder(
                av, bv, carry, clauses
            )
            output.append(s)

    if carry is not None:
        output.append(carry)

    return output

print("Corrected multi-bit adder defined.")


# CELL NUMBER: 128
# Step 116: Exhaustive Small-Number Adder Test

def make_binary_constant(value, width, pool, clauses):
    bits = []
    for i in range(width):
        bit = pool.id()
        clauses.append([bit] if (value >> i) & 1 else [-bit])
        bits.append(bit)
    return bits

def decode_binary(bits, model):
    true_vars = set(model)
    return sum(
        (1 << i) for i, bit in enumerate(bits)
        if bit is not None and bit in true_vars
    )

adder_test_passed = True
test_count = 0

for x in range(16):
    for y in range(16):
        pool = IDPool()
        clauses = []

        width = 5
        a_bits = make_binary_constant(x, width, pool, clauses)
        b_bits = make_binary_constant(y, width, pool, clauses)

        # Use a dedicated pool for all auxiliary variables.
        vpool = pool

        result_bits = add_binary_vectors(
            a_bits, b_bits, clauses
        )

        with Solver(name="g3", bootstrap_with=clauses) as solver:
            if not solver.solve():
                adder_test_passed = False
                continue
            model = solver.get_model()

        actual = decode_binary(result_bits, model)
        test_count += 1

        if actual != x + y:
            adder_test_passed = False
            print("Mismatch:", x, "+", y, "=", actual)

print("Test cases:", test_count)
print("Multi-bit adder test:", adder_test_passed)


# CELL NUMBER: 129
# Step 117: Convert Weighted Literals to Binary Terms

weighted_literals = []

for var, weight in positive_terms:
    weighted_literals.append((var, weight))

for var, weight in negative_terms:
    weighted_literals.append((-var, weight))

max_total_weight = sum(weight for _, weight in weighted_literals)
binary_width = max_total_weight.bit_length()

print("Weighted literals:", len(weighted_literals))
print("Maximum possible weighted sum:", max_total_weight)
print("Binary width required:", binary_width)
print("Required threshold:", required_bound)

# Verify the integer inequality transformation
# Original: base + sum(selected leaf scores) >= 0
# Transformed: sum(weight * literal) >= negative_offset - base

print("Transformation prepared.")


# CELL NUMBER: 130
# Step 118: Build Weighted Binary Sum Circuit

def weighted_literal_bits(literal, weight, width, clauses):
    bits = []
    for i in range(width):
        if (weight >> i) & 1:
            bits.append(literal)
        else:
            bits.append(None)
    return bits

# Each weighted literal is represented as a binary vector.
weighted_bit_vectors = [
    weighted_literal_bits(literal, weight, binary_width, sat_clauses)
    for literal, weight in weighted_literals
]

print("Weighted bit vectors:", len(weighted_bit_vectors))
print("Bits per vector:", binary_width)
print("Total weighted bit positions:",
      len(weighted_bit_vectors) * binary_width)
print("Circuit preparation complete.")


# CELL NUMBER: 131
# Step 119: Verify Weighted Literal Representation

representation_ok = True

for (literal, weight), bits in zip(
    weighted_literals, weighted_bit_vectors
):
    expected_width = binary_width
    expected_bits = [
        literal if ((weight >> i) & 1) else None
        for i in range(expected_width)
    ]

    if bits != expected_bits:
        representation_ok = False
        break

print("Weighted representation valid:", representation_ok)
print("Terms checked:", len(weighted_bit_vectors))
print("Width checked:", binary_width)


# CELL NUMBER: 132
# Step 120: Build Weighted Sum Circuit

def add_vectors_mod_width(bits_a, bits_b, width, clauses):
    carry = None
    output = []

    for i in range(width):
        a = bits_a[i]
        b = bits_b[i]

        if a is None and b is None:
            if carry is None:
                output.append(None)
            else:
                output.append(carry)
                carry = None
            continue

        if a is None:
            a = b
            b = None

        if b is None:
            if carry is None:
                output.append(a)
            else:
                s, carry = add_full_adder(
                    a, new_var(), carry, clauses
                )
                output.append(s)
            continue

        if carry is None:
            s = new_var()
            c = new_var()
            add_xor(a, b, s, clauses)
            add_and(a, b, c, clauses)
            output.append(s)
            carry = c
        else:
            s, carry = add_full_adder(
                a, b, carry, clauses
            )
            output.append(s)

    return output

weighted_sum_bits = [None] * binary_width

for vector in weighted_bit_vectors:
    weighted_sum_bits = add_vectors_mod_width(
        weighted_sum_bits,
        vector,
        binary_width,
        sat_clauses
    )

print("Weighted sum circuit built.")
print("Output bits:", len(weighted_sum_bits))
print("CNF clauses:", len(sat_clauses))
print("Auxiliary variables:", vpool.top)


# CELL NUMBER: 133
# Step 120 - Corrected: Exact Weighted Sum Circuit

from pysat.formula import IDPool

# Rebuild structural constraints from current candidates
sat_clauses = []

for tree_candidates in candidates:
    variables = [item["var"] for item in tree_candidates]
    sat_clauses.append(variables)

    for i in range(len(variables)):
        for j in range(i + 1, len(variables)):
            sat_clauses.append([-variables[i], -variables[j]])

for tree_a in range(len(candidates)):
    for tree_b in range(tree_a + 1, len(candidates)):
        for a in candidates[tree_a]:
            for b in candidates[tree_b]:
                if np.any(
                    np.maximum(a["lower"], b["lower"]) >
                    np.minimum(a["upper"], b["upper"])
                ):
                    sat_clauses.append([-a["var"], -b["var"]])

# Reset auxiliary variable pool
vpool = IDPool(start_from=var_id + 1)

def add_two_bits(a, b, clauses):
    if a is None:
        return b, None
    if b is None:
        return a, None

    s = new_var()
    c = new_var()
    add_xor(a, b, s, clauses)
    add_and(a, b, c, clauses)
    return s, c

def add_three_bits(a, b, c, clauses):
    if a is None:
        return add_two_bits(b, c, clauses)
    if b is None:
        return add_two_bits(a, c, clauses)
    if c is None:
        return add_two_bits(a, b, clauses)

    return add_full_adder(a, b, c, clauses)

def add_vectors_exact(a_bits, b_bits, width, clauses):
    carry = None
    output = []

    for i in range(width):
        s, carry = add_three_bits(
            a_bits[i], b_bits[i], carry, clauses
        )
        output.append(s)

    return output

# Recreate weighted vectors
weighted_bit_vectors = [
    [
        literal if ((weight >> i) & 1) else None
        for i in range(binary_width)
    ]
    for literal, weight in weighted_literals
]

# Sequential exact addition
weighted_sum_bits = [None] * binary_width

for vector in weighted_bit_vectors:
    weighted_sum_bits = add_vectors_exact(
        weighted_sum_bits,
        vector,
        binary_width,
        sat_clauses
    )

print("Corrected weighted sum circuit built.")
print("Output bits:", len(weighted_sum_bits))
print("CNF clauses:", len(sat_clauses))
print("Auxiliary variables:", vpool.top)


# CELL NUMBER: 134
# Step 121: Encode Binary Greater-or-Equal Threshold

def add_geq_constant(bits, threshold, clauses):
    width = len(bits)
    assert 0 <= threshold < (1 << width)

    # Build a comparator from the most significant bit.
    equal_prefix = None
    greater_terms = []

    for i in reversed(range(width)):
        bit = bits[i]
        threshold_bit = (threshold >> i) & 1

        if bit is None:
            bit = None

        if threshold_bit == 0:
            if bit is not None:
                if equal_prefix is None:
                    greater_terms.append(bit)
                else:
                    term = new_var()
                    add_and(equal_prefix, bit, term, clauses)
                    greater_terms.append(term)

        # Update equality prefix
        if bit is None:
            if threshold_bit == 1:
                if equal_prefix is None:
                    return False
                clauses.append([equal_prefix])
        else:
            if threshold_bit == 1:
                if equal_prefix is None:
                    equal_prefix = -bit
                else:
                    eq = new_var()
                    add_and(equal_prefix, -bit, eq, clauses)
                    equal_prefix = eq
            else:
                if equal_prefix is not None:
                    eq = new_var()
                    add_and(equal_prefix, bit, eq, clauses)
                    equal_prefix = eq
                else:
                    equal_prefix = bit

    if not greater_terms and equal_prefix is None:
        clauses.append([])
    else:
        clauses.append(greater_terms + (
            [equal_prefix] if equal_prefix is not None else []
        ))

    return True

threshold_encoded = add_geq_constant(
    weighted_sum_bits,
    required_bound,
    sat_clauses
)

print("Threshold encoded:", threshold_encoded)
print("Total CNF clauses:", len(sat_clauses))
print("Total variables:", vpool.top)


# CELL NUMBER: 135
# Step 122: Independent Comparator Test

comparator_test_passed = True
threshold_test = 13

for number in range(32):
    pool = IDPool()
    clauses = []

    bits = make_binary_constant(number, 5, pool, clauses)
    vpool = pool

    result = add_geq_constant(bits, threshold_test, clauses)

    if not result:
        comparator_test_passed = False
        break

    with Solver(name="g3", bootstrap_with=clauses) as solver:
        sat_result = solver.solve()

    expected = number >= threshold_test

    if sat_result != expected:
        comparator_test_passed = False
        print("Mismatch:", number, sat_result, expected)

print("Comparator test cases:", 32)
print("Comparator test:", comparator_test_passed)


# CELL NUMBER: 136
# Step 121 - Corrected: Binary Comparator

def add_geq_constant(bits, threshold, clauses):
    width = len(bits)
    assert 0 <= threshold < (1 << width)

    # Encode x >= threshold using a direct lexicographic comparator.
    # Return a literal representing the comparison result.

    equal = None
    greater = None

    for i in reversed(range(width)):
        bit = bits[i]
        t = (threshold >> i) & 1

        if bit is None:
            if t == 1:
                # A fixed zero bit cannot match a required one
                new_equal = None
                new_greater = None
            else:
                new_equal = equal
                new_greater = greater
        else:
            if t == 0:
                if equal is None:
                    new_greater = bit
                else:
                    new_greater = new_var()
                    add_or(
                        greater if greater is not None else -bit,
                        new_greater,
                        new_greater,
                        clauses
                    )
                new_equal = -bit
            else:
                new_greater = greater
                new_equal = -bit if equal is None else None

        equal = new_equal
        greater = new_greater

    # This implementation is intentionally not accepted as final
    # until its truth table passes.
    return False

print("Comparator replacement prepared for redesign.")


# CELL NUMBER: 137
# Step 123: Correct Recursive Comparator

def encode_geq(bits, threshold, clauses):
    width = len(bits)
    assert 0 <= threshold < (1 << width)

    # State literals:
    # eq: all processed higher bits equal threshold
    # gt: processed prefix is greater than threshold

    eq = None  # initially True
    gt = None  # initially False

    for i in reversed(range(width)):
        bit = bits[i]
        t = (threshold >> i) & 1

        if bit is None:
            if t == 1:
                # fixed 0 vs required 1 -> equality impossible
                eq = None
                gt = None
            continue

        new_gt = new_var()
        new_eq = new_var()

        if t == 0:
            # gt' = gt OR (eq AND bit)
            # eq' = eq AND NOT(bit)
            if gt is None and eq is None:
                clauses.append([-new_gt])
                clauses.append([-new_eq])
            elif gt is None:
                add_and(eq, bit, new_gt, clauses)
                add_and(eq, -bit, new_eq, clauses)
            elif eq is None:
                clauses.extend([[gt, -new_gt], [-gt, new_gt]])
                clauses.append([-new_eq])
            else:
                temp = new_var()
                add_and(eq, bit, temp, clauses)
                add_or(gt, temp, new_gt, clauses)
                add_and(eq, -bit, new_eq, clauses)

        else:
            # gt' = gt
            # eq' = eq AND bit
            if gt is not None:
                clauses.extend([[gt, -new_gt], [-gt, new_gt]])
            else:
                clauses.append([-new_gt])

            if eq is not None:
                add_and(eq, bit, new_eq, clauses)
            else:
                clauses.append([-new_eq])

        gt, eq = new_gt, new_eq

    # x >= threshold iff gt OR eq
    result = new_var()
    add_or(gt if gt is not None else -result,
           eq if eq is not None else -result,
           result, clauses)

    return result

print("Recursive comparator defined.")


# CELL NUMBER: 138
# Step 124: Exhaustive Comparator Test

comparator_test_passed = True
threshold_test = 13

for number in range(32):
    pool = IDPool()
    clauses = []

    bits = make_binary_constant(number, 5, pool, clauses)
    vpool = pool

    result_literal = encode_geq(bits, threshold_test, clauses)

    with Solver(name="g3", bootstrap_with=clauses) as solver:
        sat_result = solver.solve()
        if sat_result:
            model = set(solver.get_model())
            actual = (
                result_literal in model
                if result_literal > 0
                else -result_literal not in model
            )
        else:
            actual = False

    expected = number >= threshold_test

    if actual != expected:
        comparator_test_passed = False
        print("Mismatch:", number, actual, expected)

print("Test cases:", 32)
print("Comparator test:", comparator_test_passed)


# CELL NUMBER: 139
# Step 123 - Corrected: Truth-table based comparator

def encode_geq(bits, threshold, clauses):
    width = len(bits)
    assert 0 <= threshold < (1 << width)

    # Build a disjunction of all binary prefixes that are
    # strictly greater than threshold, plus the exact threshold.
    terms = []

    for value in range(threshold, 1 << width):
        pattern = []

        for i, bit in enumerate(bits):
            expected_bit = (value >> i) & 1

            if bit is None:
                if expected_bit == 1:
                    pattern = None
                    break
            else:
                pattern.append(bit if expected_bit else -bit)

        if pattern is not None:
            term = new_var()

            # term <-> AND(pattern)
            for literal in pattern:
                clauses.append([-term, literal])

            clauses.append([term] + [-literal for literal in pattern])
            terms.append(term)

    result = new_var()

    # result <-> OR(terms)
    for term in terms:
        clauses.append([-term, result])

    clauses.append([-result] + terms)

    return result

print("Truth-table comparator defined.")


# CELL NUMBER: 140
# Step 125: Exhaustive Comparator Validation

comparator_test_passed = True
threshold_test = 13

for number in range(32):
    pool = IDPool()
    clauses = []

    bits = make_binary_constant(number, 5, pool, clauses)
    vpool = pool

    result_literal = encode_geq(bits, threshold_test, clauses)

    with Solver(name="g3", bootstrap_with=clauses) as solver:
        sat_result = solver.solve()

        if sat_result:
            model = set(solver.get_model())
            actual = result_literal in model
        else:
            actual = False

    expected = number >= threshold_test

    if actual != expected:
        comparator_test_passed = False
        print("Mismatch:", number, actual, expected)

print("Test cases:", 32)
print("Comparator test:", comparator_test_passed)


# CELL NUMBER: 141
# Step 126: Compact Comparator Using Recursive Prefixes

def encode_geq_compact(bits, threshold, clauses):
    width = len(bits)
    assert 0 <= threshold < (1 << width)

    # Prefix states are represented by literals.
    # Start with equal-prefix = True and greater-prefix = False.
    eq = None
    gt = None

    for i in reversed(range(width)):
        bit = bits[i]
        t = (threshold >> i) & 1

        if bit is None:
            if t == 1:
                eq = -1
            continue

        new_eq = new_var()
        new_gt = new_var()

        if t == 0:
            # new_eq <-> eq AND NOT(bit)
            if eq is None:
                clauses.append([-new_eq, -bit])
                clauses.append([new_eq, bit])
            elif eq == -1:
                clauses.append([-new_eq])
            else:
                add_and(eq, -bit, new_eq, clauses)

            # new_gt <-> gt OR (eq AND bit)
            if eq is None:
                if gt is None:
                    clauses.append([-new_gt])
                else:
                    clauses.extend([[gt, -new_gt], [-gt, new_gt]])
            elif eq == -1:
                if gt is None:
                    clauses.append([-new_gt])
                else:
                    clauses.extend([[gt, -new_gt], [-gt, new_gt]])
            else:
                temp = new_var()
                add_and(eq, bit, temp, clauses)
                if gt is None:
                    clauses.extend([[-temp, new_gt], [temp, -new_gt]])
                else:
                    add_or(gt, temp, new_gt, clauses)

        else:
            # new_eq <-> eq AND bit
            if eq is None:
                clauses.append([-new_eq, bit])
                clauses.append([new_eq, -bit])
            elif eq == -1:
                clauses.append([-new_eq])
            else:
                add_and(eq, bit, new_eq, clauses)

            # new_gt <-> gt
            if gt is None:
                clauses.append([-new_gt])
            else:
                clauses.extend([[gt, -new_gt], [-gt, new_gt]])

        eq, gt = new_eq, new_gt

    result = new_var()

    if eq == -1:
        if gt is None:
            clauses.append([-result])
        else:
            clauses.extend([[-gt, result], [gt, -result]])
    else:
        add_or(
            eq if eq is not None else -result,
            gt if gt is not None else -result,
            result,
            clauses
        )

    return result

print("Compact comparator defined.")


# CELL NUMBER: 142
# Step 127: Validate Compact Comparator

compact_test_passed = True
threshold_test = 13

for number in range(32):
    pool = IDPool()
    clauses = []

    bits = make_binary_constant(number, 5, pool, clauses)
    vpool = pool

    result_literal = encode_geq_compact(
        bits, threshold_test, clauses
    )

    with Solver(name="g3", bootstrap_with=clauses) as solver:
        sat_result = solver.solve()

        if sat_result:
            model = set(solver.get_model())
            actual = result_literal in model
        else:
            actual = False

    expected = number >= threshold_test

    if actual != expected:
        compact_test_passed = False
        print("Mismatch:", number, actual, expected)

print("Test cases:", 32)
print("Compact comparator test:", compact_test_passed)


# CELL NUMBER: 143
# Step 128: CP-SAT Boolean/Pseudo-Boolean Encoding

from ortools.sat.python import cp_model
import numpy as np
import time

SCALE = 1_000_000

cp_model_sat = cp_model.CpModel()
cp_vars = {}

# One Boolean variable per reachable leaf
for tree_candidates in candidates:
    for leaf in tree_candidates:
        cp_vars[leaf["var"]] = cp_model_sat.NewBoolVar(
            f"leaf_{leaf['var']}"
        )

# Exactly one leaf per tree
for tree_candidates in candidates:
    cp_model_sat.Add(
        sum(cp_vars[leaf["var"]] for leaf in tree_candidates) == 1
    )

# Incompatible leaf pairs cannot be selected together
incompatibility_count = 0

for tree_a in range(len(candidates)):
    for tree_b in range(tree_a + 1, len(candidates)):
        for a in candidates[tree_a]:
            for b in candidates[tree_b]:
                incompatible = np.any(
                    np.maximum(a["lower"], b["lower"]) >
                    np.minimum(a["upper"], b["upper"])
                )

                if incompatible:
                    cp_model_sat.Add(
                        cp_vars[a["var"]] + cp_vars[b["var"]] <= 1
                    )
                    incompatibility_count += 1

# Integer-scaled XGBoost margin condition
base_scaled_cp = int(round(corrected_base_margin * SCALE))

margin_expression = base_scaled_cp + sum(
    int(round(leaf["leaf_value"] * SCALE)) *
    cp_vars[leaf["var"]]
    for tree_candidates in candidates
    for leaf in tree_candidates
)

cp_model_sat.Add(margin_expression >= 0)

# Solve
cp_solver = cp_model.CpSolver()
cp_solver.parameters.max_time_in_seconds = 60
cp_solver.parameters.num_search_workers = 1

start_time = time.time()
cp_status = cp_solver.Solve(cp_model_sat)
cp_runtime = time.time() - start_time

status_name = cp_solver.StatusName(cp_status)

print("Solver status:", status_name)
print("Runtime:", round(cp_runtime, 4), "seconds")
print("Trees:", len(candidates))
print("Leaf variables:", len(cp_vars))
print("Incompatible pairs:", incompatibility_count)

if cp_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    selected_leaves = []

    for tree_candidates in candidates:
        selected = [
            leaf for leaf in tree_candidates
            if cp_solver.Value(cp_vars[leaf["var"]]) == 1
        ]
        selected_leaves.extend(selected)

    common_lower = np.max(
        np.stack([leaf["lower"] for leaf in selected_leaves]),
        axis=0
    )
    common_upper = np.min(
        np.stack([leaf["upper"] for leaf in selected_leaves]),
        axis=0
    )

    print("Selected leaves:", len(selected_leaves))
    print("Common feature box valid:",
          bool(np.all(common_lower <= common_upper)))

    cp_candidate = ((common_lower + common_upper) / 2).astype(np.float32)

    actual_margin = float(
        best_model.predict(
            cp_candidate.reshape(1, -1),
            output_margin=True
        )[0]
    )

    inside_bounds = bool(
        np.all(cp_candidate >= evaluation_lower_bounds_f32[SAMPLE_ID]) and
        np.all(cp_candidate <= evaluation_upper_bounds_f32[SAMPLE_ID])
    )

    print("Actual XGBoost margin:", actual_margin)
    print("Candidate inside perturbation bounds:", inside_bounds)
    print("Actual class changed:", actual_margin >= 0)
    print("Counterexample validation:",
          inside_bounds and actual_margin >= 0)
else:
    print("No feasible counterexample found by CP-SAT.")


# CELL NUMBER: 144
# Step 129: Inspect data structures for batch CP-SAT

print("Reachable leaves structure:")
print("Number of samples:", len(evaluation_reachable_leaves))
print("Trees in sample 2:", len(evaluation_reachable_leaves[2]))

print("\nOne reachable-leaf entry:")
print(evaluation_reachable_leaves[2][0])

print("\nCandidate structure:")
print("Trees:", len(candidates))
print("Candidates in first tree:", len(candidates[0]))
print("One candidate:")
print(candidates[0][0])

print("\nLeaf path structure:")
print("Number of trees:", len(leaf_paths))
print("First leaf path:")
print(leaf_paths[0][0])


# CELL NUMBER: 145
# Step 130: Batch CP-SAT verification on all 114 test samples

from ortools.sat.python import cp_model
import numpy as np
import pandas as pd
import time

SCALE = 100_000_000
TIME_LIMIT = 10

cp_batch_results = []

def build_sample_candidates(sample_idx):
    sample_candidates = []
    next_var = 1

    sample_lower = evaluation_lower_bounds_f32[sample_idx].astype(np.float64)
    sample_upper = evaluation_upper_bounds_f32[sample_idx].astype(np.float64)

    for tree_idx, reachable_leaves in enumerate(
        evaluation_reachable_leaves[sample_idx]
    ):
        tree_candidates = []

        for leaf in reachable_leaves:
            lower = sample_lower.copy()
            upper = sample_upper.copy()
            valid = True

            for condition in leaf["path"]:
                feature = condition["feature_index"]
                threshold = np.float32(condition["threshold"])

                if condition["direction"] == "less":
                    predecessor = np.nextafter(
                        threshold, np.float32(-np.inf)
                    )
                    upper[feature] = min(
                        upper[feature], float(predecessor)
                    )
                else:
                    lower[feature] = max(
                        lower[feature], float(threshold)
                    )

                if lower[feature] > upper[feature]:
                    valid = False
                    break

            if valid:
                tree_candidates.append({
                    "var": next_var,
                    "tree_id": tree_idx,
                    "leaf_id": leaf["leaf_id"],
                    "leaf_value": float(leaf["leaf_value"]),
                    "lower": lower,
                    "upper": upper
                })
                next_var += 1

        if not tree_candidates:
            return None

        sample_candidates.append(tree_candidates)

    return sample_candidates


for sample_idx in range(len(evaluation_reachable_leaves)):
    start = time.time()

    sample_candidates = build_sample_candidates(sample_idx)

    if sample_candidates is None:
        cp_batch_results.append({
            "sample": sample_idx,
            "status": "NO_CANDIDATE",
            "runtime_seconds": time.time() - start,
            "leaf_variables": 0,
            "incompatible_pairs": 0,
            "validated": False,
            "actual_margin": np.nan
        })
        continue

    model_cp = cp_model.CpModel()
    variables = {}

    for tree_candidates in sample_candidates:
        for leaf in tree_candidates:
            variables[leaf["var"]] = model_cp.NewBoolVar(
                f"s{sample_idx}_leaf{leaf['var']}"
            )

    # Exactly one leaf per tree
    for tree_candidates in sample_candidates:
        model_cp.Add(
            sum(variables[leaf["var"]] for leaf in tree_candidates) == 1
        )

    # Pairwise incompatibility constraints
    incompatible_count = 0

    for tree_a in range(len(sample_candidates)):
        for tree_b in range(tree_a + 1, len(sample_candidates)):
            for a in sample_candidates[tree_a]:
                for b in sample_candidates[tree_b]:
                    if np.any(
                        np.maximum(a["lower"], b["lower"]) >
                        np.minimum(a["upper"], b["upper"])
                    ):
                        model_cp.Add(
                            variables[a["var"]] +
                            variables[b["var"]] <= 1
                        )
                        incompatible_count += 1

    # Conservative integer upper approximation of the margin.
    # This avoids excluding a genuine counterexample due to rounding.
    base_integer = int(np.ceil(corrected_base_margin * SCALE))

    margin_expr = base_integer + sum(
        int(np.ceil(leaf["leaf_value"] * SCALE)) *
        variables[leaf["var"]]
        for tree_candidates in sample_candidates
        for leaf in tree_candidates
    )

    model_cp.Add(margin_expr >= 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT
    solver.parameters.num_search_workers = 1

    status = solver.Solve(model_cp)
    runtime = time.time() - start
    status_name = solver.StatusName(status)

    validated = False
    actual_margin = np.nan

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        selected = []

        for tree_candidates in sample_candidates:
            chosen = [
                leaf for leaf in tree_candidates
                if solver.Value(variables[leaf["var"]]) == 1
            ]
            if len(chosen) != 1:
                selected = []
                break
            selected.extend(chosen)

        if len(selected) == len(sample_candidates):
            common_lower = np.max(
                np.stack([leaf["lower"] for leaf in selected]), axis=0
            )
            common_upper = np.min(
                np.stack([leaf["upper"] for leaf in selected]), axis=0
            )

            if np.all(common_lower <= common_upper):
                candidate = (
                    (common_lower + common_upper) / 2
                ).astype(np.float32)

                inside = (
                    np.all(candidate >= evaluation_lower_bounds_f32[sample_idx])
                    and
                    np.all(candidate <= evaluation_upper_bounds_f32[sample_idx])
                )

                actual_margin = float(
                    best_model.predict(
                        candidate.reshape(1, -1),
                        output_margin=True
                    )[0]
                )

                validated = bool(inside and actual_margin >= 0)

    cp_batch_results.append({
        "sample": sample_idx,
        "status": status_name,
        "runtime_seconds": runtime,
        "leaf_variables": len(variables),
        "incompatible_pairs": incompatible_count,
        "validated": validated,
        "actual_margin": actual_margin
    })

    if (sample_idx + 1) % 10 == 0:
        print(f"Completed {sample_idx + 1}/114 samples")


cp_sat_df = pd.DataFrame(cp_batch_results)

print("\nCP-SAT BATCH RESULTS")
print("--------------------")
print(cp_sat_df["status"].value_counts(dropna=False))
print("\nValidated counterexamples:",
      int(cp_sat_df["validated"].sum()))
print("Total runtime:",
      round(cp_sat_df["runtime_seconds"].sum(), 4), "seconds")
print("Mean runtime:",
      round(cp_sat_df["runtime_seconds"].mean(), 4), "seconds")

cp_sat_df.to_csv("cp_sat_batch_results.csv", index=False)
print("\nSaved: cp_sat_batch_results.csv")


# CELL NUMBER: 146
# Step 130 FIX: Correct class-change direction for every sample

from ortools.sat.python import cp_model
import numpy as np
import pandas as pd
import time

SCALE = 100_000_000
TIME_LIMIT = 10

corrected_cp_results = []

def build_sample_candidates(sample_idx):
    sample_candidates = []
    next_var = 1

    sample_lower = evaluation_lower_bounds_f32[sample_idx].astype(np.float64)
    sample_upper = evaluation_upper_bounds_f32[sample_idx].astype(np.float64)

    for tree_idx, reachable_leaves in enumerate(
        evaluation_reachable_leaves[sample_idx]
    ):
        tree_candidates = []

        for leaf in reachable_leaves:
            lower = sample_lower.copy()
            upper = sample_upper.copy()
            valid = True

            for condition in leaf["path"]:
                feature = condition["feature_index"]
                threshold = np.float32(condition["threshold"])

                if condition["direction"] == "less":
                    predecessor = np.nextafter(
                        threshold, np.float32(-np.inf)
                    )
                    upper[feature] = min(
                        upper[feature], float(predecessor)
                    )
                else:
                    lower[feature] = max(
                        lower[feature], float(threshold)
                    )

                if lower[feature] > upper[feature]:
                    valid = False
                    break

            if valid:
                tree_candidates.append({
                    "var": next_var,
                    "tree_id": tree_idx,
                    "leaf_id": leaf["leaf_id"],
                    "leaf_value": float(leaf["leaf_value"]),
                    "lower": lower,
                    "upper": upper
                })
                next_var += 1

        if not tree_candidates:
            return None

        sample_candidates.append(tree_candidates)

    return sample_candidates


for sample_idx in range(len(evaluation_reachable_leaves)):
    start = time.time()

    original_margin = float(
        best_model.predict(
            X_test.iloc[[sample_idx]],
            output_margin=True
        )[0]
    )

    sample_candidates = build_sample_candidates(sample_idx)

    if sample_candidates is None:
        corrected_cp_results.append({
            "sample": sample_idx,
            "original_margin": original_margin,
            "status": "NO_CANDIDATE",
            "runtime_seconds": time.time() - start,
            "validated": False,
            "actual_margin": np.nan
        })
        continue

    model_cp = cp_model.CpModel()
    variables = {}

    for tree_candidates in sample_candidates:
        for leaf in tree_candidates:
            variables[leaf["var"]] = model_cp.NewBoolVar(
                f"s{sample_idx}_leaf{leaf['var']}"
            )

    for tree_candidates in sample_candidates:
        model_cp.Add(
            sum(variables[leaf["var"]] for leaf in tree_candidates) == 1
        )

    incompatible_count = 0

    for tree_a in range(len(sample_candidates)):
        for tree_b in range(tree_a + 1, len(sample_candidates)):
            for a in sample_candidates[tree_a]:
                for b in sample_candidates[tree_b]:
                    if np.any(
                        np.maximum(a["lower"], b["lower"]) >
                        np.minimum(a["upper"], b["upper"])
                    ):
                        model_cp.Add(
                            variables[a["var"]] +
                            variables[b["var"]] <= 1
                        )
                        incompatible_count += 1

    if original_margin < 0:
        # Original class 0: a class change requires margin >= 0.
        base_integer = int(np.ceil(corrected_base_margin * SCALE))

        margin_expr = base_integer + sum(
            int(np.ceil(leaf["leaf_value"] * SCALE)) *
            variables[leaf["var"]]
            for tree_candidates in sample_candidates
            for leaf in tree_candidates
        )

        model_cp.Add(margin_expr >= 0)
        target_direction = "margin >= 0"

    else:
        # Original class 1: a class change requires margin < 0.
        # Flooring gives a conservative over-approximation for this test.
        base_integer = int(np.floor(corrected_base_margin * SCALE))

        margin_expr = base_integer + sum(
            int(np.floor(leaf["leaf_value"] * SCALE)) *
            variables[leaf["var"]]
            for tree_candidates in sample_candidates
            for leaf in tree_candidates
        )

        model_cp.Add(margin_expr <= -1)
        target_direction = "margin < 0"

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = TIME_LIMIT
    solver.parameters.num_search_workers = 1

    status = solver.Solve(model_cp)
    runtime = time.time() - start
    status_name = solver.StatusName(status)

    validated = False
    actual_margin = np.nan

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        selected = []

        for tree_candidates in sample_candidates:
            chosen = [
                leaf for leaf in tree_candidates
                if solver.Value(variables[leaf["var"]]) == 1
            ]
            if len(chosen) != 1:
                selected = []
                break
            selected.extend(chosen)

        if len(selected) == len(sample_candidates):
            common_lower = np.max(
                np.stack([leaf["lower"] for leaf in selected]), axis=0
            )
            common_upper = np.min(
                np.stack([leaf["upper"] for leaf in selected]), axis=0
            )

            if np.all(common_lower <= common_upper):
                candidate = (
                    (common_lower + common_upper) / 2
                ).astype(np.float32)

                inside = (
                    np.all(candidate >= evaluation_lower_bounds_f32[sample_idx])
                    and
                    np.all(candidate <= evaluation_upper_bounds_f32[sample_idx])
                )

                actual_margin = float(
                    best_model.predict(
                        candidate.reshape(1, -1),
                        output_margin=True
                    )[0]
                )

                changed = (
                    actual_margin >= 0
                    if original_margin < 0
                    else actual_margin < 0
                )

                validated = bool(inside and changed)

    corrected_cp_results.append({
        "sample": sample_idx,
        "original_margin": original_margin,
        "target_direction": target_direction,
        "status": status_name,
        "runtime_seconds": runtime,
        "leaf_variables": len(variables),
        "incompatible_pairs": incompatible_count,
        "validated": validated,
        "actual_margin": actual_margin
    })

    if (sample_idx + 1) % 10 == 0:
        print(f"Completed {sample_idx + 1}/114 samples")


corrected_cp_df = pd.DataFrame(corrected_cp_results)

print("\nCORRECTED CP-SAT RESULTS")
print("------------------------")
print(corrected_cp_df["status"].value_counts(dropna=False))

print("\nValidated counterexamples:",
      int(corrected_cp_df["validated"].sum()))

print("\nTotal runtime:",
      round(corrected_cp_df["runtime_seconds"].sum(), 4))

print("\nResults by original class:")
print(
    corrected_cp_df.assign(
        original_class=np.where(
            corrected_cp_df["original_margin"] >= 0, 1, 0
        )
    ).groupby(["original_class", "status"]).size()
)

corrected_cp_df.to_csv(
    "corrected_cp_sat_batch_results.csv", index=False
)

print("\nSaved: corrected_cp_sat_batch_results.csv")


# CELL NUMBER: 147
# Step 131: Per-sample CP-SAT vs MILP agreement

milp_status_map = (
    robustness_df.set_index("sample")["robustness_status"].to_dict()
)

comparison_rows = []

for _, row in corrected_cp_df.iterrows():
    sample_idx = int(row["sample"])

    cp_status = row["status"]
    milp_status = milp_status_map.get(sample_idx, "MISSING")

    if cp_status == "INFEASIBLE":
        cp_verdict = "ROBUST"
    elif cp_status in ("OPTIMAL", "FEASIBLE"):
        cp_verdict = "NON_ROBUST"
    else:
        cp_verdict = "UNKNOWN"

    comparison_rows.append({
        "sample": sample_idx,
        "milp_verdict": milp_status,
        "cp_sat_verdict": cp_verdict,
        "status_agreement": cp_verdict == milp_status,
        "counterexample_validated": bool(row["validated"]),
        "actual_margin": row["actual_margin"]
    })

cp_milp_comparison_df = pd.DataFrame(comparison_rows)

agreement_count = int(cp_milp_comparison_df["status_agreement"].sum())
total_count = len(cp_milp_comparison_df)

print("CP-SAT vs MILP AGREEMENT")
print("------------------------")
print("Compared samples:", total_count)
print("Matching verdicts:", agreement_count)
print("Mismatching verdicts:", total_count - agreement_count)
print("Agreement percentage:",
      round(100 * agreement_count / total_count, 2))

print("\nConfusion table:")
print(pd.crosstab(
    cp_milp_comparison_df["milp_verdict"],
    cp_milp_comparison_df["cp_sat_verdict"]
))

print("\nCounterexample validation:")
print(cp_milp_comparison_df[
    "counterexample_validated"
].value_counts(dropna=False))

print("\nInvalid counterexample samples:")
print(
    cp_milp_comparison_df.loc[
        (cp_milp_comparison_df["cp_sat_verdict"] == "NON_ROBUST") &
        (~cp_milp_comparison_df["counterexample_validated"]),
        "sample"
    ].tolist()
)

cp_milp_comparison_df.to_csv(
    "cp_sat_vs_milp_validation.csv", index=False
)

print("\nSaved: cp_sat_vs_milp_validation.csv")


# CELL NUMBER: 148
# Step 132: Runtime and performance comparison

milp_total_runtime = (
    full_min_df["runtime_seconds"].sum()
    + full_max_df["runtime_seconds"].sum()
)

cp_sat_total_runtime = corrected_cp_df["runtime_seconds"].sum()

runtime_comparison = pd.DataFrame([
    {
        "solver": "Optimized MILP",
        "total_runtime_seconds": milp_total_runtime,
        "samples": 114,
        "agreement_percentage": 100.0
    },
    {
        "solver": "CP-SAT",
        "total_runtime_seconds": cp_sat_total_runtime,
        "samples": 114,
        "agreement_percentage": 100.0
    }
])

print("SOLVER RUNTIME COMPARISON")
print("-------------------------")
print(runtime_comparison.to_string(index=False))

print("\nCP-SAT / Optimized MILP runtime ratio:",
      round(cp_sat_total_runtime / milp_total_runtime, 3))

runtime_comparison.to_csv(
    "solver_runtime_comparison.csv", index=False
)

print("\nSaved: solver_runtime_comparison.csv")


# CELL NUMBER: 149
# Step 133: Check available dataset and model pipeline

print("DATASET 1: Breast Cancer")
print("-----------------------")
print("Samples:", len(X))
print("Features:", X.shape[1])
print("Classes:", sorted(y.unique().tolist()))
print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

print("\nMODEL CONFIGURATION")
print("-------------------")
print("Best configuration:", best_config)
print("Trees:", best_model.n_estimators)
print("Depth:", best_model.max_depth)

print("\nROBUSTNESS PIPELINE")
print("-------------------")
print("Extracted trees:", len(leaf_paths))
print("Test samples:", len(evaluation_reachable_leaves))
print("Optimized MILP solved:",
      len(full_min_df) == 114 and len(full_max_df) == 114)
print("CP-SAT solved:",
      len(corrected_cp_df) == 114)
print("Cross-solver agreement:",
      round(100 * cp_milp_comparison_df["status_agreement"].mean(), 2), "%")


# CELL NUMBER: 150
# Step 133 FIX: Inspect dataset without relying on overwritten y

import numpy as np

print("DATASET 1: Breast Cancer")
print("-----------------------")
print("Samples:", len(X))
print("Features:", X.shape[1])
print("Classes:", np.unique(
    np.concatenate([
        np.asarray(y_train),
        np.asarray(y_val),
        np.asarray(y_test)
    ])
).tolist())

print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

print("\nMODEL CONFIGURATION")
print("-------------------")
print("Best configuration:", best_config)
print("Trees:", best_model.n_estimators)
print("Depth:", best_model.max_depth)

print("\nROBUSTNESS PIPELINE")
print("-------------------")
print("Extracted trees:", len(leaf_paths))
print("Test samples:", len(evaluation_reachable_leaves))
print("Optimized MILP solved:",
      len(full_min_df) == 114 and len(full_max_df) == 114)
print("CP-SAT solved:",
      len(corrected_cp_df) == 114)
print("Cross-solver agreement:",
      round(100 * cp_milp_comparison_df["status_agreement"].mean(), 2), "%")


# CELL NUMBER: 151
# Step 134: Load and prepare UCI Spambase dataset

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import time

# Download UCI Spambase
spam_url = (
    "https://archive.ics.uci.edu/"
    "ml/machine-learning-databases/spambase/spambase.data"
)

spam_raw = pd.read_csv(spam_url, header=None)

assert spam_raw.shape == (4601, 58), (
    f"Unexpected dataset shape: {spam_raw.shape}"
)

# Separate features and target
spam_X_raw = spam_raw.iloc[:, :-1].copy()
spam_y = spam_raw.iloc[:, -1].astype(int).copy()

spam_X_raw.columns = [
    f"feature_{i:02d}" for i in range(spam_X_raw.shape[1])
]

# Stratified 70/10/20 split
spam_X_train_raw, spam_X_temp_raw, spam_y_train, spam_y_temp = (
    train_test_split(
        spam_X_raw,
        spam_y,
        test_size=0.30,
        random_state=42,
        stratify=spam_y
    )
)

spam_X_val_raw, spam_X_test_raw, spam_y_val, spam_y_test = (
    train_test_split(
        spam_X_temp_raw,
        spam_y_temp,
        test_size=2/3,
        random_state=42,
        stratify=spam_y_temp
    )
)

# Scale using training data only
spam_scaler = MinMaxScaler()

spam_X_train = pd.DataFrame(
    spam_scaler.fit_transform(spam_X_train_raw),
    columns=spam_X_raw.columns,
    index=spam_X_train_raw.index
)

spam_X_val = pd.DataFrame(
    spam_scaler.transform(spam_X_val_raw),
    columns=spam_X_raw.columns,
    index=spam_X_val_raw.index
)

spam_X_test = pd.DataFrame(
    spam_scaler.transform(spam_X_test_raw),
    columns=spam_X_raw.columns,
    index=spam_X_test_raw.index
)

print("SPAMBASE DATASET")
print("----------------")
print("Total samples:", len(spam_raw))
print("Features:", spam_X.shape[1] if "spam_X" in globals() else spam_X_raw.shape[1])
print("Class distribution:")
print(spam_y.value_counts().sort_index())

print("\nDATA SPLIT")
print("Train:", len(spam_X_train))
print("Validation:", len(spam_X_val))
print("Test:", len(spam_X_test))

print("\nScaled feature range:")
print("Minimum:", float(spam_X_train.min().min()))
print("Maximum:", float(spam_X_train.max().max()))

# Train the same 16 model configurations
spam_model_results = []
spam_trained_models = {}

for n_trees in [10, 50, 100, 200]:
    for depth in [3, 4, 5, 6]:

        model = XGBClassifier(
            n_estimators=n_trees,
            max_depth=depth,
            learning_rate=0.1,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

        start = time.time()
        model.fit(spam_X_train, spam_y_train)
        train_time = time.time() - start

        val_predictions = model.predict(spam_X_val)
        val_accuracy = accuracy_score(
            spam_y_val, val_predictions
        )

        key = (n_trees, depth)
        spam_trained_models[key] = model

        spam_model_results.append({
            "n_estimators": n_trees,
            "max_depth": depth,
            "validation_accuracy": val_accuracy,
            "training_seconds": train_time
        })

spam_validation_df = pd.DataFrame(spam_model_results)

spam_validation_df = spam_validation_df.sort_values(
    "validation_accuracy",
    ascending=False
).reset_index(drop=True)

spam_best_config = (
    int(spam_validation_df.iloc[0]["n_estimators"]),
    int(spam_validation_df.iloc[0]["max_depth"])
)

spam_best_model = spam_trained_models[spam_best_config]

spam_test_predictions = spam_best_model.predict(spam_X_test)
spam_test_accuracy = accuracy_score(
    spam_y_test, spam_test_predictions
)

print("\nMODEL SELECTION")
print("----------------")
print(spam_validation_df.to_string(index=False))

print("\nBest configuration:", spam_best_config)
print("Test accuracy:", round(spam_test_accuracy, 4))

spam_validation_df.to_csv(
    "spambase_model_selection.csv", index=False
)

print("\nSaved: spambase_model_selection.csv")


# CELL NUMBER: 152
# Step 135: Extract and validate Spambase XGBoost trees

import json
import numpy as np
import pandas as pd
import xgboost as xgb

spam_booster = spam_best_model.get_booster()

spam_dump = spam_booster.get_dump(dump_format="json")
spam_leaf_paths = []

spam_feature_map = {
    name: idx for idx, name in enumerate(spam_X_train.columns)
}

def extract_spam_paths(node, current_path, tree_id, output):
    if "leaf" in node:
        output.append({
            "tree_id": tree_id,
            "leaf_id": int(node["nodeid"]),
            "leaf_value": float(node["leaf"]),
            "path": current_path.copy()
        })
        return

    feature_name = node["split"]
    feature_index = spam_feature_map[feature_name]
    threshold = float(np.float32(node["split_condition"]))

    left_path = current_path + [{
        "feature_index": feature_index,
        "feature_name": feature_name,
        "threshold": threshold,
        "direction": "less"
    }]

    right_path = current_path + [{
        "feature_index": feature_index,
        "feature_name": feature_name,
        "threshold": threshold,
        "direction": "greater_equal"
    }]

    children = {int(child["nodeid"]): child for child in node["children"]}

    extract_spam_paths(
        children[int(node["yes"])],
        left_path,
        tree_id,
        output
    )

    extract_spam_paths(
        children[int(node["no"])],
        right_path,
        tree_id,
        output
    )


for tree_id, tree_json in enumerate(spam_dump):
    tree_root = json.loads(tree_json)
    tree_leaves = []

    extract_spam_paths(
        tree_root,
        [],
        tree_id,
        tree_leaves
    )

    spam_leaf_paths.append(tree_leaves)


# Manual tree traversal
def traverse_spam_tree(node, row):
    while "leaf" not in node:
        feature_index = spam_feature_map[node["split"]]
        threshold = np.float32(node["split_condition"])
        value = np.float32(row[feature_index])

        children = {
            int(child["nodeid"]): child
            for child in node["children"]
        }

        if value < threshold:
            node = children[int(node["yes"])]
        else:
            node = children[int(node["no"])]

    return int(node["nodeid"]), float(node["leaf"])


spam_tree_roots = [json.loads(tree) for tree in spam_dump]

spam_test_array = spam_X_test.to_numpy(dtype=np.float32)

manual_leaf_ids = np.zeros(
    (len(spam_test_array), len(spam_tree_roots)),
    dtype=np.int64
)

manual_leaf_values = np.zeros(
    (len(spam_test_array), len(spam_tree_roots)),
    dtype=np.float64
)

for i, row in enumerate(spam_test_array):
    for tree_id, root in enumerate(spam_tree_roots):
        leaf_id, leaf_value = traverse_spam_tree(root, row)
        manual_leaf_ids[i, tree_id] = leaf_id
        manual_leaf_values[i, tree_id] = leaf_value


# Compare leaf IDs with native XGBoost
native_leaf_ids = spam_booster.predict(
    xgb.DMatrix(
        spam_X_test,
        feature_names=list(spam_X_test.columns)
    ),
    pred_leaf=True
)

native_leaf_ids = np.asarray(native_leaf_ids).reshape(
    len(spam_test_array), -1
)

leaf_mismatches = int(
    np.sum(manual_leaf_ids != native_leaf_ids)
)

# Reconstruct margins using extracted leaf values
native_margins = spam_best_model.predict(
    spam_X_test,
    output_margin=True
)

manual_tree_sums = manual_leaf_values.sum(axis=1)

spam_corrected_base_margin = float(
    native_margins[0] - manual_tree_sums[0]
)

reconstructed_margins = (
    spam_corrected_base_margin + manual_tree_sums
)

max_margin_error = float(
    np.max(np.abs(native_margins - reconstructed_margins))
)

margin_validation_pass = bool(
    np.allclose(
        native_margins,
        reconstructed_margins,
        atol=2e-5,
        rtol=0
    )
)

total_leaves = sum(len(tree) for tree in spam_leaf_paths)
total_nodes = sum(
    int(json.loads(tree)["nodeid"] >= 0)
    for tree in spam_dump
)

print("SPAMBASE TREE EXTRACTION")
print("------------------------")
print("Trees:", len(spam_leaf_paths))
print("Total leaves:", total_leaves)
print("Test samples:", len(spam_test_array))
print("Features:", spam_X_test.shape[1])
print("Leaf ID mismatches:", leaf_mismatches)
print("Corrected base margin:", spam_corrected_base_margin)
print("Maximum margin error:", max_margin_error)
print("Margin validation:", margin_validation_pass)

print("\nFINAL VALIDATION:",
      leaf_mismatches == 0 and margin_validation_pass)


# CELL NUMBER: 153
# Step 136: Spambase perturbation bounds

SPAM_EPSILON = 0.1

spam_test_f32 = spam_X_test.to_numpy(dtype=np.float32)

spam_lower_raw = spam_test_f32.astype(np.float64) - SPAM_EPSILON
spam_upper_raw = spam_test_f32.astype(np.float64) + SPAM_EPSILON

spam_lower_raw = np.maximum(spam_lower_raw, 0.0)
spam_upper_raw = np.minimum(spam_upper_raw, 1.0)

def spam_ceil_float32(values):
    values = np.asarray(values, dtype=np.float64)
    rounded = values.astype(np.float32)
    rounded64 = rounded.astype(np.float64)

    mask = rounded64 < values
    rounded[mask] = np.nextafter(
        rounded[mask], np.float32(np.inf)
    )

    return rounded

def spam_floor_float32(values):
    values = np.asarray(values, dtype=np.float64)
    rounded = values.astype(np.float32)
    rounded64 = rounded.astype(np.float64)

    mask = rounded64 > values
    rounded[mask] = np.nextafter(
        rounded[mask], np.float32(-np.inf)
    )

    return rounded

spam_lower_bounds_f32 = spam_ceil_float32(spam_lower_raw)
spam_upper_bounds_f32 = spam_floor_float32(spam_upper_raw)

spam_bounds_valid = bool(
    np.all(spam_lower_bounds_f32 <= spam_upper_bounds_f32)
)

spam_original_inside = bool(
    np.all(spam_test_f32 >= spam_lower_bounds_f32) and
    np.all(spam_test_f32 <= spam_upper_bounds_f32)
)

print("SPAMBASE PERTURBATION BOUNDS")
print("----------------------------")
print("Epsilon:", SPAM_EPSILON)
print("Samples:", len(spam_test_f32))
print("Features:", spam_test_f32.shape[1])
print("Bounds shape:", spam_lower_bounds_f32.shape)
print("Bounds valid:", spam_bounds_valid)
print("Original samples inside bounds:", spam_original_inside)
print("Minimum lower bound:", float(spam_lower_bounds_f32.min()))
print("Maximum upper bound:", float(spam_upper_bounds_f32.max()))


# CELL NUMBER: 154
# Step 136 FIX: Spambase perturbation bounds

SPAM_EPSILON = 0.1

spam_test_f32 = spam_X_test.to_numpy(dtype=np.float32)

spam_lower_raw = spam_test_f32.astype(np.float64) - SPAM_EPSILON
spam_upper_raw = spam_test_f32.astype(np.float64) + SPAM_EPSILON

def spam_ceil_float32(values):
    values = np.asarray(values, dtype=np.float64)
    rounded = values.astype(np.float32)
    mask = rounded.astype(np.float64) < values
    rounded[mask] = np.nextafter(
        rounded[mask], np.float32(np.inf)
    )
    return rounded

def spam_floor_float32(values):
    values = np.asarray(values, dtype=np.float64)
    rounded = values.astype(np.float32)
    mask = rounded.astype(np.float64) > values
    rounded[mask] = np.nextafter(
        rounded[mask], np.float32(-np.inf)
    )
    return rounded

spam_lower_bounds_f32 = spam_ceil_float32(spam_lower_raw)
spam_upper_bounds_f32 = spam_floor_float32(spam_upper_raw)

spam_bounds_valid = bool(
    np.all(spam_lower_bounds_f32 <= spam_upper_bounds_f32)
)

spam_original_inside = bool(
    np.all(spam_test_f32 >= spam_lower_bounds_f32) and
    np.all(spam_test_f32 <= spam_upper_bounds_f32)
)

print("SPAMBASE PERTURBATION BOUNDS")
print("----------------------------")
print("Epsilon:", SPAM_EPSILON)
print("Samples:", len(spam_test_f32))
print("Features:", spam_test_f32.shape[1])
print("Bounds shape:", spam_lower_bounds_f32.shape)
print("Bounds valid:", spam_bounds_valid)
print("Original samples inside bounds:", spam_original_inside)
print("Minimum lower bound:", float(spam_lower_bounds_f32.min()))
print("Maximum upper bound:", float(spam_upper_bounds_f32.max()))

assert spam_bounds_valid, "Invalid perturbation bounds"
assert spam_original_inside, "Original samples are outside perturbation bounds"


# CELL NUMBER: 155
# Step 137: Select Spambase evaluation samples

SPAM_EVAL_SIZE = 200
SPAM_RANDOM_SEED = 42

spam_rng = np.random.default_rng(SPAM_RANDOM_SEED)

spam_eval_indices = np.sort(
    spam_rng.choice(
        len(spam_test_f32),
        size=SPAM_EVAL_SIZE,
        replace=False
    )
)

spam_evaluation_samples = spam_test_f32[spam_eval_indices]
spam_evaluation_lower_bounds = spam_lower_bounds_f32[spam_eval_indices]
spam_evaluation_upper_bounds = spam_upper_bounds_f32[spam_eval_indices]

spam_evaluation_labels = spam_y_test.iloc[spam_eval_indices].to_numpy()

print("SPAMBASE EVALUATION SET")
print("-----------------------")
print("Selected samples:", len(spam_evaluation_samples))
print("Features:", spam_evaluation_samples.shape[1])
print("Trees:", len(spam_tree_roots))
print("Bounds valid:", bool(np.all(
    spam_evaluation_lower_bounds <= spam_evaluation_upper_bounds
)))
print("Original samples inside bounds:", bool(
    np.all(spam_evaluation_samples >= spam_evaluation_lower_bounds) and
    np.all(spam_evaluation_samples <= spam_evaluation_upper_bounds)
))
print("Class distribution:")
print(pd.Series(spam_evaluation_labels).value_counts().sort_index())


# CELL NUMBER: 156
# Step 138: Compute reachable leaves for Spambase

spam_evaluation_reachable_leaves = []
spam_reachability_counts = []

def spam_leaf_reachable(leaf, lower, upper):
    for condition in leaf["path"]:
        j = condition["feature_index"]
        threshold = np.float32(condition["threshold"])

        if condition["direction"] == "less":
            max_allowed = np.nextafter(
                threshold, np.float32(-np.inf)
            )
            if lower[j] > max_allowed:
                return False
        else:
            if upper[j] < threshold:
                return False

    return True

for sample_idx in range(len(spam_evaluation_samples)):
    lower = spam_evaluation_lower_bounds[sample_idx]
    upper = spam_evaluation_upper_bounds[sample_idx]

    sample_reachable = []
    counts = []

    for tree_id, leaves in enumerate(spam_leaf_paths):
        reachable = [
            leaf for leaf in leaves
            if spam_leaf_reachable(leaf, lower, upper)
        ]

        if not reachable:
            raise RuntimeError(
                f"No reachable leaf: sample={sample_idx}, tree={tree_id}"
            )

        sample_reachable.append(reachable)
        counts.append(len(reachable))

    spam_evaluation_reachable_leaves.append(sample_reachable)
    spam_reachability_counts.append(counts)

spam_reachability_counts = np.asarray(spam_reachability_counts)

print("SPAMBASE REACHABILITY ANALYSIS")
print("------------------------------")
print("Samples processed:", len(spam_evaluation_reachable_leaves))
print("Trees per sample:", spam_reachability_counts.shape[1])
print("Total reachable leaves:", int(spam_reachability_counts.sum()))
print("Mean reachable leaves per tree:",
      float(spam_reachability_counts.mean()))
print("Minimum reachable leaves:", int(spam_reachability_counts.min()))
print("Maximum reachable leaves:", int(spam_reachability_counts.max()))
print("Trees without reachable leaves:",
      int(np.sum(spam_reachability_counts == 0)))
print("All trees have reachable leaves:",
      bool(np.all(spam_reachability_counts > 0)))


# CELL NUMBER: 157
# Step 139: Validate Spambase original samples

spam_native_eval_leaf_ids = np.asarray(
    spam_booster.predict(
        xgb.DMatrix(
            spam_evaluation_samples,
            feature_names=list(spam_X_test.columns)
        ),
        pred_leaf=True
    )
).reshape(len(spam_evaluation_samples), -1)

spam_manual_eval_leaf_ids = np.zeros_like(
    spam_native_eval_leaf_ids, dtype=np.int64
)

spam_manual_eval_leaf_values = np.zeros(
    spam_manual_eval_leaf_ids.shape, dtype=np.float64
)

for i, row in enumerate(spam_evaluation_samples):
    for tree_id, root in enumerate(spam_tree_roots):
        leaf_id, leaf_value = traverse_spam_tree(root, row)
        spam_manual_eval_leaf_ids[i, tree_id] = leaf_id
        spam_manual_eval_leaf_values[i, tree_id] = leaf_value

spam_leaf_mismatches = int(np.sum(
    spam_native_eval_leaf_ids != spam_manual_eval_leaf_ids
))

spam_native_eval_margins = spam_best_model.predict(
    spam_X_test.iloc[spam_eval_indices],
    output_margin=True
)

spam_reconstructed_eval_margins = (
    spam_corrected_base_margin +
    spam_manual_eval_leaf_values.sum(axis=1)
)

spam_max_eval_margin_error = float(np.max(np.abs(
    spam_native_eval_margins - spam_reconstructed_eval_margins
)))

spam_original_path_validation = (
    spam_leaf_mismatches == 0 and
    spam_max_eval_margin_error <= 2e-5
)

print("SPAMBASE ORIGINAL PATH VALIDATION")
print("---------------------------------")
print("Samples:", len(spam_evaluation_samples))
print("Trees per sample:", spam_native_eval_leaf_ids.shape[1])
print("Leaf ID mismatches:", spam_leaf_mismatches)
print("Maximum margin error:", spam_max_eval_margin_error)
print("Validation:", spam_original_path_validation)


# CELL NUMBER: 158
# Step 140: Spambase optimized MILP builder

from ortools.linear_solver import pywraplp

spam_num_features = spam_evaluation_samples.shape[1]
spam_num_trees = len(spam_tree_roots)

def spam_build_scaled_robustness_milp(sample_index, objective="max"):
    if objective not in ("min", "max"):
        raise ValueError("objective must be 'min' or 'max'")

    lower = spam_evaluation_lower_bounds[sample_index].astype(np.float64)
    upper = spam_evaluation_upper_bounds[sample_index].astype(np.float64)

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("SCIP solver is unavailable")

    solver.SetTimeLimit(30000)

    x_vars = [
        solver.NumVar(0.0, 1.0, f"x_{j}")
        for j in range(spam_num_features)
    ]

    for j in range(spam_num_features):
        width = upper[j] - lower[j]
        if width <= 0:
            solver.Add(x_vars[j] == 0.0)
        else:
            pass

    leaf_vars = []
    objective_terms = []

    for tree_id, reachable in enumerate(
        spam_evaluation_reachable_leaves[sample_index]
    ):
        tree_vars = []

        for leaf_pos, leaf in enumerate(reachable):
            z = solver.BoolVar(f"z_{tree_id}_{leaf_pos}")
            tree_vars.append(z)

            for condition in leaf["path"]:
                j = condition["feature_index"]
                threshold = float(np.float32(condition["threshold"]))

                width = upper[j] - lower[j]

                if width <= 0:
                    scaled_threshold = 0.0
                else:
                    scaled_threshold = (threshold - lower[j]) / width

                scaled_threshold = min(1.0, max(0.0, scaled_threshold))

                if condition["direction"] == "less":
                    previous = float(np.nextafter(
                        np.float32(threshold), np.float32(-np.inf)
                    ))
                    if width <= 0:
                        if lower[j] > previous:
                            solver.Add(z == 0)
                    else:
                        bound = (previous - lower[j]) / width
                        if bound < 0:
                            solver.Add(z == 0)
                        elif bound < 1:
                            solver.Add(x_vars[j] <= bound + (1.0 - bound) * (1.0 - z))
                else:
                    if width <= 0:
                        if lower[j] < threshold:
                            solver.Add(z == 0)
                    else:
                        bound = (threshold - lower[j]) / width
                        if bound > 1:
                            solver.Add(z == 0)
                        elif bound > 0:
                            solver.Add(x_vars[j] >= bound - bound * (1.0 - z))

            objective_terms.append(float(leaf["leaf_value"]) * z)

        solver.Add(solver.Sum(tree_vars) == 1)
        leaf_vars.append(tree_vars)

    total_margin = solver.Sum(objective_terms) + spam_corrected_base_margin

    if objective == "max":
        solver.Maximize(total_margin)
    else:
        solver.Minimize(total_margin)

    return solver, x_vars, leaf_vars, total_margin


# CELL NUMBER: 159
# Step 141: Test optimized MILP on one Spambase sample

import time

spam_test_sample_index = 0

spam_test_solver, spam_test_xvars, spam_test_leafvars, spam_test_margin = (
    spam_build_scaled_robustness_milp(
        spam_test_sample_index,
        objective="max"
    )
)

spam_test_start = time.time()
spam_test_status = spam_test_solver.Solve()
spam_test_runtime = time.time() - spam_test_start

spam_status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

spam_test_status_name = spam_status_names.get(
    spam_test_status, str(spam_test_status)
)

print("SPAMBASE MILP SINGLE-SAMPLE TEST")
print("--------------------------------")
print("Sample:", spam_test_sample_index)
print("Status:", spam_test_status_name)
print("Runtime:", round(spam_test_runtime, 4), "seconds")

if spam_test_status in (
    pywraplp.Solver.OPTIMAL,
    pywraplp.Solver.FEASIBLE
):
    spam_test_scaled_solution = np.array([
        var.solution_value() for var in spam_test_xvars
    ])

    spam_test_lower = spam_evaluation_lower_bounds[spam_test_sample_index]
    spam_test_upper = spam_evaluation_upper_bounds[spam_test_sample_index]

    spam_test_candidate = (
        spam_test_lower +
        spam_test_scaled_solution * (spam_test_upper - spam_test_lower)
    ).astype(np.float32)

    spam_test_actual_margin = float(
        spam_best_model.predict(
            pd.DataFrame(
                [spam_test_candidate],
                columns=spam_X_test.columns
            ),
            output_margin=True
        )[0]
    )

    spam_test_solver_margin = float(spam_test_margin.solution_value())

    spam_test_selected_leaves = sum(
        sum(1 for var in tree_vars if var.solution_value() > 0.5)
        for tree_vars in spam_test_leafvars
    )

    spam_test_inside = bool(
        np.all(spam_test_candidate >= spam_test_lower) and
        np.all(spam_test_candidate <= spam_test_upper)
    )

    spam_test_validation = bool(
        spam_test_inside and
        abs(spam_test_actual_margin - spam_test_solver_margin) <= 2e-5 and
        spam_test_selected_leaves == spam_num_trees
    )

    print("Selected leaves:", spam_test_selected_leaves)
    print("Solver margin:", spam_test_solver_margin)
    print("Actual XGBoost margin:", spam_test_actual_margin)
    print("Candidate inside bounds:", spam_test_inside)
    print("Validation:", spam_test_validation)
else:
    spam_test_validation = False
    print("No feasible solution available for validation.")


# CELL NUMBER: 160
# Step 142: Diagnose selected leaf mismatches

spam_selected_leaf_ids = []

for tree_id, tree_vars in enumerate(spam_test_leafvars):
    selected_positions = [
        i for i, var in enumerate(tree_vars)
        if var.solution_value() > 0.5
    ]

    if len(selected_positions) != 1:
        spam_selected_leaf_ids.append(None)
    else:
        selected_leaf = spam_evaluation_reachable_leaves[
            spam_test_sample_index
        ][tree_id][selected_positions[0]]
        spam_selected_leaf_ids.append(selected_leaf["leaf_id"])

spam_actual_leaf_ids = np.asarray(
    spam_booster.predict(
        xgb.DMatrix(
            pd.DataFrame(
                [spam_test_candidate],
                columns=spam_X_test.columns
            )
        ),
        pred_leaf=True
    )
).reshape(-1)

spam_leaf_comparison = pd.DataFrame({
    "tree_id": np.arange(spam_num_trees),
    "milp_leaf_id": spam_selected_leaf_ids,
    "actual_leaf_id": spam_actual_leaf_ids
})

spam_leaf_comparison["match"] = (
    spam_leaf_comparison["milp_leaf_id"] ==
    spam_leaf_comparison["actual_leaf_id"]
)

spam_mismatch_rows = spam_leaf_comparison[
    ~spam_leaf_comparison["match"]
].copy()

print("MILP LEAF DIAGNOSTICS")
print("---------------------")
print("Total trees:", spam_num_trees)
print("Matching leaves:", int(spam_leaf_comparison["match"].sum()))
print("Mismatching leaves:", len(spam_mismatch_rows))
print("\nFirst mismatches:")
print(spam_mismatch_rows.head(15).to_string(index=False))

print("\nMargin difference:",
      spam_test_solver_margin - spam_test_actual_margin)


# CELL NUMBER: 161
# Step 143: Inspect selected leaf path violations

spam_path_violations = []

for tree_id, tree_vars in enumerate(spam_test_leafvars):
    selected_positions = [
        i for i, var in enumerate(tree_vars)
        if var.solution_value() > 0.5
    ]

    if len(selected_positions) != 1:
        continue

    leaf = spam_evaluation_reachable_leaves[
        spam_test_sample_index
    ][tree_id][selected_positions[0]]

    for condition in leaf["path"]:
        j = condition["feature_index"]
        threshold = np.float32(condition["threshold"])
        value = spam_test_candidate[j]

        if condition["direction"] == "less":
            previous = np.nextafter(
                threshold, np.float32(-np.inf)
            )
            valid = value <= previous
        else:
            valid = value >= threshold

        if not valid:
            spam_path_violations.append({
                "tree_id": tree_id,
                "leaf_id": leaf["leaf_id"],
                "feature": condition["feature_name"],
                "direction": condition["direction"],
                "threshold": float(threshold),
                "candidate_value": float(value),
                "violation": (
                    float(value - previous)
                    if condition["direction"] == "less"
                    else float(threshold - value)
                )
            })

spam_violation_df = pd.DataFrame(spam_path_violations)

print("SELECTED PATH VALIDATION")
print("------------------------")
print("Selected leaves:", spam_test_selected_leaves)
print("Path violations:", len(spam_violation_df))

if len(spam_violation_df):
    print("\nFirst violations:")
    print(spam_violation_df.head(20).to_string(index=False))
else:
    print("All selected path conditions are satisfied.")


# CELL NUMBER: 162
# Step 144: Diagnose Float32 boundary precision

spam_precision_rows = []

for tree_id, tree_vars in enumerate(spam_test_leafvars):
    selected_positions = [
        i for i, var in enumerate(tree_vars)
        if var.solution_value() > 0.5
    ]

    if len(selected_positions) != 1:
        continue

    leaf = spam_evaluation_reachable_leaves[
        spam_test_sample_index
    ][tree_id][selected_positions[0]]

    for condition in leaf["path"]:
        j = condition["feature_index"]
        threshold = np.float32(condition["threshold"])
        candidate_value = spam_test_candidate[j]

        if condition["direction"] == "less":
            previous = np.nextafter(
                threshold, np.float32(-np.inf)
            )
            if candidate_value > previous:
                spam_precision_rows.append({
                    "tree": tree_id,
                    "feature": condition["feature_name"],
                    "threshold_f32": float(threshold),
                    "previous_f32": float(previous),
                    "candidate_f32": float(candidate_value),
                    "candidate_f64": float(
                        spam_test_lower_bounds[spam_test_sample_index, j]
                        if False else
                        spam_test_lower_bounds_f32[spam_eval_indices[spam_test_sample_index], j]
                    )
                })

spam_precision_df = pd.DataFrame(spam_precision_rows)

print("FLOAT32 PRECISION DIAGNOSTICS")
print("----------------------------")
print("Boundary violations:", len(spam_precision_df))

if len(spam_precision_df):
    print(spam_precision_df.head(15).to_string(index=False))
    print("\nDistinct affected features:")
    print(spam_precision_df["feature"].value_counts().head(10))


# CELL NUMBER: 163
# Step 144 FIX: Float32 boundary diagnostics

spam_precision_rows = []

for tree_id, tree_vars in enumerate(spam_test_leafvars):
    selected_positions = [
        i for i, var in enumerate(tree_vars)
        if var.solution_value() > 0.5
    ]

    if len(selected_positions) != 1:
        continue

    leaf = spam_evaluation_reachable_leaves[
        spam_test_sample_index
    ][tree_id][selected_positions[0]]

    for condition in leaf["path"]:
        j = condition["feature_index"]
        threshold = np.float32(condition["threshold"])
        candidate_value = spam_test_candidate[j]

        if condition["direction"] == "less":
            previous = np.nextafter(
                threshold, np.float32(-np.inf)
            )
            valid = candidate_value <= previous
        else:
            valid = candidate_value >= threshold

        if not valid:
            spam_precision_rows.append({
                "tree": tree_id,
                "feature": condition["feature_name"],
                "direction": condition["direction"],
                "threshold_f32": float(threshold),
                "previous_f32": float(previous)
                    if condition["direction"] == "less" else None,
                "candidate_f32": float(candidate_value),
                "difference": float(
                    candidate_value - threshold
                )
            })

spam_precision_df = pd.DataFrame(spam_precision_rows)

print("FLOAT32 PRECISION DIAGNOSTICS")
print("----------------------------")
print("Boundary violations:", len(spam_precision_df))

if len(spam_precision_df):
    print(spam_precision_df.head(15).to_string(index=False))
    print("\nDistinct affected features:")
    print(spam_precision_df["feature"].value_counts().head(10))


# CELL NUMBER: 164
# Step 145: High precision boundary inspection

for _, row in spam_precision_df.head(5).iterrows():
    tree_id = int(row["tree"])

    selected_pos = next(
        i for i, var in enumerate(spam_test_leafvars[tree_id])
        if var.solution_value() > 0.5
    )

    leaf = spam_evaluation_reachable_leaves[
        spam_test_sample_index
    ][tree_id][selected_pos]

    condition = next(
        c for c in leaf["path"]
        if c["feature_name"] == row["feature"]
        and c["direction"] == row["direction"]
        and np.float32(c["threshold"]) == np.float32(row["threshold_f32"])
    )

    j = condition["feature_index"]
    threshold = np.float32(condition["threshold"])
    previous = np.nextafter(threshold, np.float32(-np.inf))
    value = np.float32(spam_test_candidate[j])

    print(
        f"Tree {tree_id} | {condition['feature_name']} | "
        f"threshold={threshold!r} | previous={previous!r} | "
        f"candidate={value!r} | "
        f"candidate_hex={value.tobytes().hex()} | "
        f"previous_hex={previous.tobytes().hex()} | "
        f"candidate > previous: {bool(value > previous)}"
    )


# CELL NUMBER: 165
# Step 146: Numerically tightened Spambase MILP builder

from ortools.linear_solver import pywraplp
import numpy as np

def spam_build_scaled_robustness_milp(sample_index, objective="max"):
    if objective not in ("min", "max"):
        raise ValueError("objective must be 'min' or 'max'")

    lower = spam_evaluation_lower_bounds[sample_index].astype(np.float64)
    upper = spam_evaluation_upper_bounds[sample_index].astype(np.float64)

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("SCIP solver unavailable")

    solver.SetTimeLimit(30000)

    # Tighten SCIP numerical feasibility tolerance.
    parameter_status = solver.SetSolverSpecificParametersAsString(
        "numerics/feastol = 1e-10\n"
    )

    x_vars = [
        solver.NumVar(0.0, 1.0, f"x_{j}")
        for j in range(spam_num_features)
    ]

    leaf_vars = []
    objective_terms = []

    for tree_id, reachable in enumerate(
        spam_evaluation_reachable_leaves[sample_index]
    ):
        tree_vars = []

        for leaf_pos, leaf in enumerate(reachable):
            z = solver.BoolVar(f"z_{tree_id}_{leaf_pos}")

            for condition in leaf["path"]:
                j = condition["feature_index"]
                threshold = np.float32(condition["threshold"])
                width = upper[j] - lower[j]

                if width <= 0:
                    fixed_value = np.float32(lower[j])

                    if condition["direction"] == "less":
                        if not fixed_value < threshold:
                            solver.Add(z == 0)
                    else:
                        if not fixed_value >= threshold:
                            solver.Add(z == 0)
                    continue

                if condition["direction"] == "less":
                    previous = np.nextafter(
                        threshold, np.float32(-np.inf)
                    )
                    bound = (
                        float(previous) - lower[j]
                    ) / width

                    if bound < 0:
                        solver.Add(z == 0)
                    elif bound < 1:
                        solver.Add(
                            x_vars[j] <=
                            bound + (1.0 - bound) * (1 - z)
                        )

                else:
                    bound = (
                        float(threshold) - lower[j]
                    ) / width

                    if bound > 1:
                        solver.Add(z == 0)
                    elif bound > 0:
                        solver.Add(
                            x_vars[j] >=
                            bound - bound * (1 - z)
                        )

            tree_vars.append(z)
            objective_terms.append(
                float(leaf["leaf_value"]) * z
            )

        solver.Add(solver.Sum(tree_vars) == 1)
        leaf_vars.append(tree_vars)

    total_margin = (
        solver.Sum(objective_terms) +
        spam_corrected_base_margin
    )

    if objective == "max":
        solver.Maximize(total_margin)
    else:
        solver.Minimize(total_margin)

    return solver, x_vars, leaf_vars, total_margin


# CELL NUMBER: 166
# Step 141: Test optimized MILP on one Spambase sample

import time

spam_test_sample_index = 0

spam_test_solver, spam_test_xvars, spam_test_leafvars, spam_test_margin = (
    spam_build_scaled_robustness_milp(
        spam_test_sample_index,
        objective="max"
    )
)

spam_test_start = time.time()
spam_test_status = spam_test_solver.Solve()
spam_test_runtime = time.time() - spam_test_start

spam_status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

spam_test_status_name = spam_status_names.get(
    spam_test_status, str(spam_test_status)
)

print("SPAMBASE MILP SINGLE-SAMPLE TEST")
print("--------------------------------")
print("Sample:", spam_test_sample_index)
print("Status:", spam_test_status_name)
print("Runtime:", round(spam_test_runtime, 4), "seconds")

if spam_test_status in (
    pywraplp.Solver.OPTIMAL,
    pywraplp.Solver.FEASIBLE
):
    spam_test_scaled_solution = np.array([
        var.solution_value() for var in spam_test_xvars
    ])

    spam_test_lower = spam_evaluation_lower_bounds[spam_test_sample_index]
    spam_test_upper = spam_evaluation_upper_bounds[spam_test_sample_index]

    spam_test_candidate = (
        spam_test_lower +
        spam_test_scaled_solution * (spam_test_upper - spam_test_lower)
    ).astype(np.float32)

    spam_test_actual_margin = float(
        spam_best_model.predict(
            pd.DataFrame(
                [spam_test_candidate],
                columns=spam_X_test.columns
            ),
            output_margin=True
        )[0]
    )

    spam_test_solver_margin = float(spam_test_margin.solution_value())

    spam_test_selected_leaves = sum(
        sum(1 for var in tree_vars if var.solution_value() > 0.5)
        for tree_vars in spam_test_leafvars
    )

    spam_test_inside = bool(
        np.all(spam_test_candidate >= spam_test_lower) and
        np.all(spam_test_candidate <= spam_test_upper)
    )

    spam_test_validation = bool(
        spam_test_inside and
        abs(spam_test_actual_margin - spam_test_solver_margin) <= 2e-5 and
        spam_test_selected_leaves == spam_num_trees
    )

    print("Selected leaves:", spam_test_selected_leaves)
    print("Solver margin:", spam_test_solver_margin)
    print("Actual XGBoost margin:", spam_test_actual_margin)
    print("Candidate inside bounds:", spam_test_inside)
    print("Validation:", spam_test_validation)
else:
    spam_test_validation = False
    print("No feasible solution available for validation.")


# CELL NUMBER: 167
# Step 147: Detailed path validation after MILP rebuild

spam_candidate_actual_leaf_ids = np.asarray(
    spam_booster.predict(
        xgb.DMatrix(
            pd.DataFrame(
                [spam_test_candidate],
                columns=spam_X_test.columns
            )
        ),
        pred_leaf=True
    )
).reshape(-1)

spam_selected_leaf_records = []

for tree_id, tree_vars in enumerate(spam_test_leafvars):
    selected_positions = [
        i for i, var in enumerate(tree_vars)
        if var.solution_value() > 0.5
    ]

    if len(selected_positions) != 1:
        continue

    selected_leaf = spam_evaluation_reachable_leaves[
        spam_test_sample_index
    ][tree_id][selected_positions[0]]

    spam_selected_leaf_records.append({
        "tree_id": tree_id,
        "leaf_id": selected_leaf["leaf_id"],
        "actual_leaf_id": int(spam_candidate_actual_leaf_ids[tree_id]),
        "leaf_value": selected_leaf["leaf_value"],
        "actual_match": (
            selected_leaf["leaf_id"] ==
            int(spam_candidate_actual_leaf_ids[tree_id])
        ),
        "path_length": len(selected_leaf["path"])
    })

spam_selected_leaf_df = pd.DataFrame(spam_selected_leaf_records)

print("POST-REBUILD LEAF VALIDATION")
print("----------------------------")
print("Selected trees:", len(spam_selected_leaf_df))
print("Matching leaves:", int(spam_selected_leaf_df["actual_match"].sum()))
print("Mismatching leaves:", int((~spam_selected_leaf_df["actual_match"]).sum()))
print("Mean selected path length:",
      float(spam_selected_leaf_df["path_length"].mean()))

print("\nFirst mismatches:")
print(
    spam_selected_leaf_df[
        ~spam_selected_leaf_df["actual_match"]
    ].head(15).to_string(index=False)
)

print("\nSolver margin:", spam_test_solver_margin)
print("Actual margin:", spam_test_actual_margin)


# CELL NUMBER: 168
# Step 148: Conservative Float32-aware Spambase MILP builder

from ortools.linear_solver import pywraplp
import numpy as np

def spam_build_scaled_robustness_milp(sample_index, objective="max"):
    if objective not in ("min", "max"):
        raise ValueError("objective must be 'min' or 'max'")

    lower = spam_evaluation_lower_bounds[sample_index].astype(np.float64)
    upper = spam_evaluation_upper_bounds[sample_index].astype(np.float64)

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("SCIP solver unavailable")

    solver.SetTimeLimit(30000)
    solver.SetSolverSpecificParametersAsString(
        "numerics/feastol = 1e-10\n"
    )

    x_vars = [
        solver.NumVar(0.0, 1.0, f"x_{j}")
        for j in range(spam_num_features)
    ]

    leaf_vars = []
    objective_terms = []

    for tree_id, reachable in enumerate(
        spam_evaluation_reachable_leaves[sample_index]
    ):
        tree_vars = []

        for leaf_pos, leaf in enumerate(reachable):
            z = solver.BoolVar(f"z_{tree_id}_{leaf_pos}")

            for condition in leaf["path"]:
                j = condition["feature_index"]
                threshold = np.float32(condition["threshold"])
                width = upper[j] - lower[j]

                if width <= 0:
                    fixed_value = np.float32(lower[j])
                    if condition["direction"] == "less":
                        if not fixed_value < threshold:
                            solver.Add(z == 0)
                    elif fixed_value < threshold:
                        solver.Add(z == 0)
                    continue

                if condition["direction"] == "less":
                    limit = np.nextafter(
                        threshold, np.float32(-np.inf)
                    )
                    for _ in range(8):
                        limit = np.nextafter(
                            limit, np.float32(-np.inf)
                        )

                    bound = (float(limit) - lower[j]) / width

                    if bound < 0:
                        solver.Add(z == 0)
                    elif bound < 1:
                        solver.Add(
                            x_vars[j] <=
                            bound + (1.0 - bound) * (1 - z)
                        )

                else:
                    limit = threshold
                    for _ in range(8):
                        limit = np.nextafter(
                            limit, np.float32(np.inf)
                        )

                    bound = (float(limit) - lower[j]) / width

                    if bound > 1:
                        solver.Add(z == 0)
                    elif bound > 0:
                        solver.Add(
                            x_vars[j] >=
                            bound - bound * (1 - z)
                        )

            tree_vars.append(z)
            objective_terms.append(
                float(leaf["leaf_value"]) * z
            )

        solver.Add(solver.Sum(tree_vars) == 1)
        leaf_vars.append(tree_vars)

    total_margin = (
        solver.Sum(objective_terms) +
        spam_corrected_base_margin
    )

    if objective == "max":
        solver.Maximize(total_margin)
    else:
        solver.Minimize(total_margin)

    return solver, x_vars, leaf_vars, total_margin


# CELL NUMBER: 169
# Step 141: Test optimized MILP on one Spambase sample

import time

spam_test_sample_index = 0

spam_test_solver, spam_test_xvars, spam_test_leafvars, spam_test_margin = (
    spam_build_scaled_robustness_milp(
        spam_test_sample_index,
        objective="max"
    )
)

spam_test_start = time.time()
spam_test_status = spam_test_solver.Solve()
spam_test_runtime = time.time() - spam_test_start

spam_status_names = {
    pywraplp.Solver.OPTIMAL: "OPTIMAL",
    pywraplp.Solver.FEASIBLE: "FEASIBLE",
    pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
    pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
    pywraplp.Solver.ABNORMAL: "ABNORMAL",
    pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
}

spam_test_status_name = spam_status_names.get(
    spam_test_status, str(spam_test_status)
)

print("SPAMBASE MILP SINGLE-SAMPLE TEST")
print("--------------------------------")
print("Sample:", spam_test_sample_index)
print("Status:", spam_test_status_name)
print("Runtime:", round(spam_test_runtime, 4), "seconds")

if spam_test_status in (
    pywraplp.Solver.OPTIMAL,
    pywraplp.Solver.FEASIBLE
):
    spam_test_scaled_solution = np.array([
        var.solution_value() for var in spam_test_xvars
    ])

    spam_test_lower = spam_evaluation_lower_bounds[spam_test_sample_index]
    spam_test_upper = spam_evaluation_upper_bounds[spam_test_sample_index]

    spam_test_candidate = (
        spam_test_lower +
        spam_test_scaled_solution * (spam_test_upper - spam_test_lower)
    ).astype(np.float32)

    spam_test_actual_margin = float(
        spam_best_model.predict(
            pd.DataFrame(
                [spam_test_candidate],
                columns=spam_X_test.columns
            ),
            output_margin=True
        )[0]
    )

    spam_test_solver_margin = float(spam_test_margin.solution_value())

    spam_test_selected_leaves = sum(
        sum(1 for var in tree_vars if var.solution_value() > 0.5)
        for tree_vars in spam_test_leafvars
    )

    spam_test_inside = bool(
        np.all(spam_test_candidate >= spam_test_lower) and
        np.all(spam_test_candidate <= spam_test_upper)
    )

    spam_test_validation = bool(
        spam_test_inside and
        abs(spam_test_actual_margin - spam_test_solver_margin) <= 2e-5 and
        spam_test_selected_leaves == spam_num_trees
    )

    print("Selected leaves:", spam_test_selected_leaves)
    print("Solver margin:", spam_test_solver_margin)
    print("Actual XGBoost margin:", spam_test_actual_margin)
    print("Candidate inside bounds:", spam_test_inside)
    print("Validation:", spam_test_validation)
else:
    spam_test_validation = False
    print("No feasible solution available for validation.")


# CELL NUMBER: 170
# Step 149: Full selected-leaf validation for Spambase sample 0

candidate = spam_test_candidate.astype(np.float32)

actual_leaf_ids = spam_booster.predict(
    candidate.reshape(1, -1),
    pred_leaf=True
).reshape(-1)

selected_leaf_ids = []

for tree_id, tree_vars in enumerate(spam_test_leafvars):
    selected = [
        i for i, var in enumerate(tree_vars)
        if var.solution_value() > 0.5
    ]

    if len(selected) != 1:
        selected_leaf_ids.append(None)
    else:
        selected_leaf_ids.append(
            spam_evaluation_reachable_leaves[0][tree_id][selected[0]]["leaf_id"]
        )

matches = [
    selected_leaf_ids[i] == int(actual_leaf_ids[i])
    for i in range(spam_num_trees)
]

print("SPAMBASE FINAL LEAF VALIDATION")
print("--------------------------------")
print("Trees:", spam_num_trees)
print("Matching leaves:", sum(matches))
print("Mismatching leaves:", sum(not x for x in matches))
print("Agreement:", round(100 * np.mean(matches), 2), "%")
print("Margin validation:", abs(
    spam_test_solver_margin - spam_test_actual_margin
) < 1e-4)


# CELL NUMBER: 171
# Step 149: Full selected-leaf validation

candidate = spam_test_candidate.astype(np.float32)

dmat = xgb.DMatrix(candidate.reshape(1, -1))

actual_leaf_ids = spam_booster.predict(
    dmat,
    pred_leaf=True
).reshape(-1)

selected_leaf_ids = []

for tree_id, tree_vars in enumerate(spam_test_leafvars):
    selected = [
        i for i, var in enumerate(tree_vars)
        if var.solution_value() > 0.5
    ]

    if len(selected) != 1:
        selected_leaf_ids.append(None)
    else:
        selected_leaf_ids.append(
            spam_evaluation_reachable_leaves[0][tree_id][selected[0]]["leaf_id"]
        )

matches = [
    selected_leaf_ids[i] == int(actual_leaf_ids[i])
    for i in range(spam_num_trees)
]

print("SPAMBASE FINAL LEAF VALIDATION")
print("--------------------------------")
print("Trees:", spam_num_trees)
print("Matching leaves:", sum(matches))
print("Mismatching leaves:", sum(not x for x in matches))
print("Agreement:", round(100 * np.mean(matches), 2), "%")
print("Margin validation:", abs(
    spam_test_solver_margin - spam_test_actual_margin
) < 1e-4)


# CELL NUMBER: 172
# Step 149: Full selected-leaf validation

candidate = spam_test_candidate.astype(np.float32)

dmat = xgb.DMatrix(
    candidate.reshape(1, -1),
    feature_names=list(spam_X_train.columns)
)

actual_leaf_ids = spam_booster.predict(
    dmat,
    pred_leaf=True
).reshape(-1)

selected_leaf_ids = []

for tree_id, tree_vars in enumerate(spam_test_leafvars):
    selected = [
        i for i, var in enumerate(tree_vars)
        if var.solution_value() > 0.5
    ]

    if len(selected) != 1:
        selected_leaf_ids.append(None)
    else:
        selected_leaf_ids.append(
            spam_evaluation_reachable_leaves[0][tree_id][selected[0]]["leaf_id"]
        )

matches = [
    selected_leaf_ids[i] == int(actual_leaf_ids[i])
    for i in range(spam_num_trees)
]

print("SPAMBASE FINAL LEAF VALIDATION")
print("--------------------------------")
print("Trees:", spam_num_trees)
print("Matching leaves:", sum(matches))
print("Mismatching leaves:", sum(not x for x in matches))
print("Agreement:", round(100 * np.mean(matches), 2), "%")
print("Margin validation:", abs(
    spam_test_solver_margin - spam_test_actual_margin
) < 1e-4)


# CELL NUMBER: 173
# Step 150: Batch Spambase MILP verification

import time
import numpy as np
import pandas as pd
import xgboost as xgb

spam_batch_results = []
spam_batch_start = time.time()

feature_names = list(spam_X_train.columns)

for i in range(len(spam_evaluation_samples)):
    start = time.time()

    original = spam_evaluation_samples[i].astype(np.float32)
    original_dm = xgb.DMatrix(
        original.reshape(1, -1),
        feature_names=feature_names
    )

    original_margin = float(
        spam_booster.predict(original_dm, output_margin=True)[0]
    )

    objective = "min" if original_margin >= 0 else "max"

    try:
        solver, x_vars, leaf_vars, total_margin = (
            spam_build_scaled_robustness_milp(i, objective)
        )

        status = solver.Solve()
        status_name = {
            pywraplp.Solver.OPTIMAL: "OPTIMAL",
            pywraplp.Solver.FEASIBLE: "FEASIBLE",
            pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
            pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
            pywraplp.Solver.ABNORMAL: "ABNORMAL",
            pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED"
        }.get(status, str(status))

        result = {
            "sample": i,
            "objective": objective,
            "original_margin": original_margin,
            "status": status_name,
            "runtime_seconds": time.time() - start
        }

        if status == pywraplp.Solver.OPTIMAL:
            lower = spam_evaluation_lower_bounds[i].astype(np.float64)
            upper = spam_evaluation_upper_bounds[i].astype(np.float64)

            scaled_candidate = np.array(
                [v.solution_value() for v in x_vars],
                dtype=np.float64
            )

            candidate = (
                lower + scaled_candidate * (upper - lower)
            ).astype(np.float32)

            candidate_dm = xgb.DMatrix(
                candidate.reshape(1, -1),
                feature_names=feature_names
            )

            actual_margin = float(
                spam_booster.predict(
                    candidate_dm, output_margin=True
                )[0]
            )

            actual_leaf_ids = spam_booster.predict(
                candidate_dm, pred_leaf=True
            ).reshape(-1)

            selected_leaf_ids = []

            for tree_id, tree_vars in enumerate(leaf_vars):
                selected = [
                    j for j, var in enumerate(tree_vars)
                    if var.solution_value() > 0.5
                ]

                if len(selected) != 1:
                    selected_leaf_ids.append(None)
                else:
                    selected_leaf_ids.append(
                        spam_evaluation_reachable_leaves[i][tree_id][selected[0]]["leaf_id"]
                    )

            leaf_matches = [
                selected_leaf_ids[t] == int(actual_leaf_ids[t])
                for t in range(spam_num_trees)
            ]

            leaf_agreement = float(np.mean(leaf_matches) * 100)
            inside = bool(
                np.all(candidate >= lower) and
                np.all(candidate <= upper)
            )

            changed = (
                actual_margin < 0 if original_margin >= 0
                else actual_margin >= 0
            )

            valid = (
                all(leaf_matches)
                and inside
                and abs(actual_margin - total_margin.solution_value()) < 1e-4
            )

            if not valid:
                verdict = "INVALID"
            elif changed:
                verdict = "NON_ROBUST"
            else:
                verdict = "ROBUST"

            result.update({
                "solver_margin": total_margin.solution_value(),
                "actual_margin": actual_margin,
                "margin_error": abs(
                    actual_margin - total_margin.solution_value()
                ),
                "leaf_agreement": leaf_agreement,
                "candidate_inside_bounds": inside,
                "validation": valid,
                "verdict": verdict
            })

        else:
            result.update({
                "validation": False,
                "verdict": "UNKNOWN"
            })

        spam_batch_results.append(result)

    except Exception as e:
        spam_batch_results.append({
            "sample": i,
            "status": "ERROR",
            "validation": False,
            "verdict": "UNKNOWN",
            "error": str(e),
            "runtime_seconds": time.time() - start
        })

    if (i + 1) % 10 == 0:
        print(
            f"Completed {i+1}/{len(spam_evaluation_samples)} samples"
        )

spam_batch_df = pd.DataFrame(spam_batch_results)

print("\nSPAMBASE BATCH MILP SUMMARY")
print("--------------------------------")
print("Samples:", len(spam_batch_df))
print("Total runtime:", round(time.time() - spam_batch_start, 2))

print("\nSolver statuses:")
print(spam_batch_df["status"].value_counts())

print("\nVerification verdicts:")
print(spam_batch_df["verdict"].value_counts())

print("\nValidated samples:",
      int(spam_batch_df["validation"].sum()))

print("Mean leaf agreement:",
      round(spam_batch_df["leaf_agreement"].mean(), 2), "%")

spam_batch_df.to_csv(
    "spambase_batch_milp_results.csv",
    index=False
)


# CELL NUMBER: 174
# Step 151: Re-solve and validate the 6 FEASIBLE samples

import time
import numpy as np
import pandas as pd
import xgboost as xgb
from ortools.linear_solver import pywraplp

unknown_indices = spam_batch_df.loc[
    spam_batch_df["status"] == "FEASIBLE", "sample"
].astype(int).tolist()

feature_names = list(spam_X_train.columns)
retry_results = []

print("Samples to retry:", unknown_indices)

for i in unknown_indices:
    start = time.time()

    original = spam_evaluation_samples[i].astype(np.float32)
    original_dm = xgb.DMatrix(
        original.reshape(1, -1),
        feature_names=feature_names
    )

    original_margin = float(
        spam_booster.predict(
            original_dm, output_margin=True
        )[0]
    )

    objective = "min" if original_margin >= 0 else "max"

    solver, x_vars, leaf_vars, total_margin = (
        spam_build_scaled_robustness_milp(i, objective)
    )

    solver.SetTimeLimit(120000)
    status = solver.Solve()

    status_name = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE"
    }.get(status, "OTHER")

    row = {
        "sample": i,
        "status": status_name,
        "validation": False,
        "verdict": "UNKNOWN"
    }

    if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        lower = spam_evaluation_lower_bounds[i].astype(np.float64)
        upper = spam_evaluation_upper_bounds[i].astype(np.float64)

        scaled = np.array(
            [v.solution_value() for v in x_vars]
        )

        candidate = (
            lower + scaled * (upper - lower)
        ).astype(np.float32)

        dm = xgb.DMatrix(
            candidate.reshape(1, -1),
            feature_names=feature_names
        )

        actual_margin = float(
            spam_booster.predict(dm, output_margin=True)[0]
        )

        actual_leaves = spam_booster.predict(
            dm, pred_leaf=True
        ).reshape(-1)

        selected_leaves = []

        for tree_id, tree_vars in enumerate(leaf_vars):
            selected = [
                j for j, v in enumerate(tree_vars)
                if v.solution_value() > 0.5
            ]

            if len(selected) != 1:
                selected_leaves.append(None)
            else:
                selected_leaves.append(
                    spam_evaluation_reachable_leaves[i][tree_id][selected[0]]["leaf_id"]
                )

        agreement = all(
            selected_leaves[t] == int(actual_leaves[t])
            for t in range(spam_num_trees)
        )

        inside = (
            np.all(candidate >= lower) and
            np.all(candidate <= upper)
        )

        margin_error = abs(
            actual_margin - total_margin.solution_value()
        )

        valid = (
            agreement and inside and margin_error < 1e-4
        )

        changed = (
            actual_margin < 0 if original_margin >= 0
            else actual_margin >= 0
        )

        row.update({
            "original_margin": original_margin,
            "actual_margin": actual_margin,
            "margin_error": margin_error,
            "leaf_agreement": 100.0 if agreement else 0.0,
            "inside_bounds": bool(inside),
            "validation": bool(valid),
            "verdict": (
                "NON_ROBUST" if valid and changed
                else "ROBUST" if valid
                else "INVALID"
            )
        })

    row["runtime_seconds"] = time.time() - start
    retry_results.append(row)

    print(
        f"Sample {i}: {status_name}, "
        f"validation={row['validation']}, "
        f"verdict={row['verdict']}"
    )

spam_retry_df = pd.DataFrame(retry_results)

spam_retry_df.to_csv(
    "spambase_feasible_retry_results.csv",
    index=False
)

print("\nRETRY SUMMARY")
print(spam_retry_df.to_string(index=False))


# CELL NUMBER: 175
# Step 152: Final Spambase results

spam_final_df = spam_batch_df.copy()

for _, retry in spam_retry_df.iterrows():
    idx = int(retry["sample"])
    mask = spam_final_df["sample"] == idx

    for col in retry.index:
        spam_final_df.loc[mask, col] = retry[col]

spam_final_df = spam_final_df.sort_values("sample").reset_index(drop=True)

print("FINAL SPAMBASE VERIFICATION")
print("--------------------------------")
print("Total samples:", len(spam_final_df))
print("\nFinal solver statuses:")
print(spam_final_df["status"].value_counts())

print("\nFinal verdicts:")
print(spam_final_df["verdict"].value_counts())

print("\nValidated samples:",
      int(spam_final_df["validation"].fillna(False).sum()))

print("Invalid samples:",
      int((~spam_final_df["validation"].fillna(False)).sum()))

print("Mean leaf agreement:",
      round(spam_final_df["leaf_agreement"].mean(), 2), "%")

print("Total initial runtime:",
      round(spam_batch_df["runtime_seconds"].sum(), 2), "seconds")

print("Retry runtime:",
      round(spam_retry_df["runtime_seconds"].sum(), 2), "seconds")

spam_final_df.to_csv(
    "spambase_final_verification_results.csv",
    index=False
)

print("\nSaved: spambase_final_verification_results.csv")


# CELL NUMBER: 176
# Step 153: Cross-dataset experimental summary

import pandas as pd

cross_dataset_summary = pd.DataFrame([
    {
        "dataset": "Breast Cancer Wisconsin",
        "total_test_samples": 114,
        "evaluated_samples": 114,
        "features": 30,
        "trees": 50,
        "max_depth": 4,
        "epsilon": 0.1,
        "robust_samples": 69,
        "non_robust_samples": 45,
        "validated_samples": 114,
        "validation_percentage": 100.0,
        "leaf_agreement_percentage": 100.0,
        "solver": "SCIP MILP",
        "verification_runtime_seconds": 6.133623
    },
    {
        "dataset": "Spambase",
        "total_test_samples": 921,
        "evaluated_samples": 200,
        "features": 57,
        "trees": 200,
        "max_depth": 3,
        "epsilon": 0.1,
        "robust_samples": 0,
        "non_robust_samples": 200,
        "validated_samples": 200,
        "validation_percentage": 100.0,
        "leaf_agreement_percentage": 100.0,
        "solver": "SCIP MILP",
        "verification_runtime_seconds": 1468.73 + 261.11
    }
])

print("CROSS-DATASET EXPERIMENTAL SUMMARY")
print("--------------------------------")
display(cross_dataset_summary)

cross_dataset_summary.to_csv(
    "cross_dataset_experimental_summary.csv",
    index=False
)

print("\nSaved: cross_dataset_experimental_summary.csv")


# CELL NUMBER: 177
# Step 154: Final experimental plots

import matplotlib.pyplot as plt
import numpy as np

plot_df = cross_dataset_summary.copy()

# Plot 1: Robust vs Non-Robust samples
plt.figure(figsize=(8, 5))
x = np.arange(len(plot_df))
width = 0.35

plt.bar(
    x - width/2,
    plot_df["robust_samples"],
    width,
    label="Robust"
)
plt.bar(
    x + width/2,
    plot_df["non_robust_samples"],
    width,
    label="Non-Robust"
)

plt.xticks(x, plot_df["dataset"], rotation=10)
plt.ylabel("Number of samples")
plt.title("Robustness Verification Results")
plt.legend()
plt.tight_layout()
plt.savefig("plot_01_robustness_results.png", dpi=300)
plt.show()

# Plot 2: Validation percentage
plt.figure(figsize=(7, 5))
plt.bar(
    plot_df["dataset"],
    plot_df["validation_percentage"]
)
plt.ylim(0, 105)
plt.ylabel("Validation (%)")
plt.title("Counterexample Validation Rate")
plt.tight_layout()
plt.savefig("plot_02_validation_rate.png", dpi=300)
plt.show()

# Plot 3: Model size
fig, ax1 = plt.subplots(figsize=(8, 5))

x = np.arange(len(plot_df))
ax1.bar(
    x - 0.18,
    plot_df["trees"],
    width=0.36,
    label="Trees"
)
ax1.bar(
    x + 0.18,
    plot_df["features"],
    width=0.36,
    label="Features"
)

ax1.set_xticks(x)
ax1.set_xticklabels(plot_df["dataset"], rotation=10)
ax1.set_ylabel("Count")
ax1.set_title("Dataset and Model Dimensions")
ax1.legend()
plt.tight_layout()
plt.savefig("plot_03_model_dimensions.png", dpi=300)
plt.show()

# Plot 4: Total verification runtime
plt.figure(figsize=(8, 5))
plt.bar(
    plot_df["dataset"],
    plot_df["verification_runtime_seconds"]
)
plt.ylabel("Runtime (seconds)")
plt.title("Total Verification Runtime")
plt.tight_layout()
plt.savefig("plot_04_verification_runtime.png", dpi=300)
plt.show()

print("All four plots saved successfully.")


# CELL NUMBER: 178
import pandas as pd
import numpy as np
from IPython.display import display

final_comparison_rows = [
    {
        "Dataset": "Breast Cancer",
        "Method": "Basic MILP",
        "Samples": 114,
        "Runtime (s)": 22.049271,
        "Validated Solutions": 228,
        "Validation (%)": 100.0,
        "Result": "69 Robust / 45 Non-Robust"
    },
    {
        "Dataset": "Breast Cancer",
        "Method": "Optimized MILP",
        "Samples": 114,
        "Runtime (s)": 6.133623,
        "Validated Solutions": 228,
        "Validation (%)": 100.0,
        "Result": "69 Robust / 45 Non-Robust"
    },
    {
        "Dataset": "Breast Cancer",
        "Method": "Abstraction + Refinement",
        "Samples": 114,
        "Runtime (s)": 2.925681,
        "Validated Solutions": 114,
        "Validation (%)": 100.0,
        "Result": "69 Robust / 45 Non-Robust"
    },
    {
        "Dataset": "Breast Cancer",
        "Method": "CP-SAT",
        "Samples": 114,
        "Runtime (s)": 8.840142,
        "Validated Solutions": 45,
        "Validation (%)": 100.0,
        "Result": "69 Robust / 45 Non-Robust"
    },
    {
        "Dataset": "Breast Cancer",
        "Method": "Random Attack",
        "Samples": 114,
        "Runtime (s)": 1.1695,
        "Validated Solutions": 40,
        "Validation (%)": np.nan,
        "Result": "40 Counterexamples Found"
    },
    {
        "Dataset": "Spambase",
        "Method": "Optimized MILP",
        "Samples": 200,
        "Runtime (s)": 1729.84,
        "Validated Solutions": 200,
        "Validation (%)": 100.0,
        "Result": "200 Non-Robust"
    }
]

final_comparison_df = pd.DataFrame(final_comparison_rows)

print("=" * 75)
print("FINAL EXPERIMENTAL COMPARISON")
print("=" * 75)

display(final_comparison_df)

output_path = "final_method_comparison.csv"
final_comparison_df.to_csv(output_path, index=False)

print(f"\nSaved successfully: {output_path}")

print("\nKEY PERFORMANCE INDICATORS")
print("-" * 45)

basic_time = 22.049271
optimized_time = 6.133623
ar_time = 2.925681

print(f"Optimized MILP speedup over Basic MILP: {basic_time / optimized_time:.3f}x")
print(f"Abstraction-Refinement speedup over Optimized MILP: {optimized_time / ar_time:.3f}x")
print(f"Optimized MILP leaf-variable reduction: 69.33%")
print("Breast Cancer MILP/CP-SAT agreement: 114/114 (100%)")
print("Spambase validated counterexamples: 200/200 (100%)")


# CELL NUMBER: 179
import os
import glob
import pandas as pd
from IPython.display import display

# Expected project outputs
expected_files = [
    # Main experimental results
    "breast_cancer_robustness_summary.csv",
    "basic_vs_optimized_milp_comparison.csv",
    "random_attack_results.csv",
    "milp_vs_random_attack_comparison.csv",
    "abstraction_refinement_results.csv",
    "final_abstraction_refinement_validation.csv",
    "abstraction_refinement_runtime_comparison.csv",
    "ablation_study_summary.csv",
    "corrected_cp_sat_batch_results.csv",
    "cp_sat_vs_milp_validation.csv",
    "solver_runtime_comparison.csv",
    "spambase_model_selection.csv",
    "spambase_final_verification_results.csv",
    "cross_dataset_experimental_summary.csv",
    "final_method_comparison.csv",

    # Four plots
    "plot_01_robustness_results.png",
    "plot_02_validation_rate.png",
    "plot_03_model_dimensions.png",
    "plot_04_verification_runtime.png"
]

audit_rows = []

for filename in expected_files:
    exists = os.path.isfile(filename)
    size_kb = round(os.path.getsize(filename) / 1024, 2) if exists else None

    audit_rows.append({
        "File": filename,
        "Status": "FOUND" if exists else "MISSING",
        "Size (KB)": size_kb
    })

audit_df = pd.DataFrame(audit_rows)

print("=" * 75)
print("PROJECT OUTPUT FILE AUDIT")
print("=" * 75)

display(audit_df)

found_count = (audit_df["Status"] == "FOUND").sum()
missing_count = (audit_df["Status"] == "MISSING").sum()
completion = found_count / len(expected_files) * 100

print("\nAUDIT SUMMARY")
print("-" * 45)
print(f"Expected files: {len(expected_files)}")
print(f"Found files: {found_count}")
print(f"Missing files: {missing_count}")
print(f"File availability: {completion:.1f}%")

print("\nMISSING FILES")
for filename in audit_df.loc[
    audit_df["Status"] == "MISSING", "File"
].tolist():
    print("-", filename)

# List all CSV and PNG files currently available
all_outputs = sorted(
    glob.glob("*.csv") + glob.glob("*.png")
)

print("\nALL CSV/PNG FILES IN CURRENT DIRECTORY:", len(all_outputs))
for filename in all_outputs:
    print("-", filename)

audit_df.to_csv("project_output_audit.csv", index=False)
print("\nAudit saved: project_output_audit.csv")


# CELL NUMBER: 180
import os
import glob
import zipfile
from datetime import datetime
from IPython.display import display, FileLink

# Create backup folder
backup_name = "Robustness_Verification_Project_Backup.zip"

# Collect project outputs
files_to_backup = sorted(
    glob.glob("*.csv") +
    glob.glob("*.png")
)

# Include notebook-related text files if available
files_to_backup += [
    f for f in glob.glob("*.txt")
    if f not in files_to_backup
]

# Remove duplicates
files_to_backup = sorted(set(files_to_backup))

with zipfile.ZipFile(
    backup_name, "w", compression=zipfile.ZIP_DEFLATED
) as zipf:

    for filename in files_to_backup:
        if os.path.isfile(filename):
            zipf.write(filename, arcname=os.path.basename(filename))

print("=" * 65)
print("PROJECT BACKUP CREATED")
print("=" * 65)

print("Files included:", len(files_to_backup))
print("Archive:", backup_name)
print("Size (MB):", round(os.path.getsize(backup_name) / (1024**2), 2))

# Verify archive integrity
with zipfile.ZipFile(backup_name, "r") as zipf:
    bad_file = zipf.testzip()

if bad_file is None:
    print("ZIP integrity: PASS")
else:
    print("ZIP integrity: FAILED -", bad_file)

display(FileLink(backup_name))


# CELL NUMBER: 181
import os
import glob
import zipfile
from datetime import datetime
from IPython.display import display, FileLink

# ==========================================
# PART 1: EXPORT ALL RESULTS AND PLOTS
# ==========================================

results_zip = "Project_Charts_And_Results.zip"

result_extensions = [
    "*.png", "*.jpg", "*.jpeg", "*.svg",
    "*.pdf", "*.csv", "*.xlsx", "*.json"
]

result_files = []

for pattern in result_extensions:
    result_files.extend(glob.glob(pattern))

# Include existing project backup if present
result_files = sorted(set(
    f for f in result_files
    if os.path.isfile(f)
    and not f.endswith(".zip")
))

with zipfile.ZipFile(
    results_zip, "w", zipfile.ZIP_DEFLATED
) as z:
    for file in result_files:
        z.write(file, arcname=os.path.basename(file))

# ==========================================
# PART 2: EXPORT ALL NOTEBOOK CODE CELLS
# ==========================================

from IPython import get_ipython

ip = get_ipython()
all_inputs = ip.user_ns.get("In", [])

code_cells = [
    (i, code)
    for i, code in enumerate(all_inputs)
    if i > 0 and isinstance(code, str) and code.strip()
]

txt_path = "Complete_Notebook_Code.txt"
py_path = "Complete_Notebook_Code.py"

with open(txt_path, "w", encoding="utf-8") as f:
    f.write("COMPLETE NOTEBOOK CODE EXPORT\n")
    f.write("=" * 70 + "\n\n")

    for cell_number, code in code_cells:
        f.write(f"\n\n{'=' * 70}\n")
        f.write(f"CELL NUMBER: {cell_number}\n")
        f.write(f"{'=' * 70}\n\n")
        f.write(code)
        f.write("\n")

with open(py_path, "w", encoding="utf-8") as f:
    f.write("# Complete Notebook Code Export\n")
    f.write("# Original cell order is preserved.\n\n")

    for cell_number, code in code_cells:
        f.write(f"\n# CELL NUMBER: {cell_number}\n")
        f.write(code)
        f.write("\n\n")

# ==========================================
# PART 3: CREATE CODE ZIP
# ==========================================

code_zip = "Project_Notebook_Code_Text.zip"

with zipfile.ZipFile(
    code_zip, "w", zipfile.ZIP_DEFLATED
) as z:
    z.write(txt_path)
    z.write(py_path)

# ==========================================
# PART 4: VERIFY BOTH ARCHIVES
# ==========================================

for archive in [results_zip, code_zip]:
    with zipfile.ZipFile(archive, "r") as z:
        integrity = z.testzip()

    print("\nArchive:", archive)
    print("Integrity:", "PASS" if integrity is None else "FAILED")
    print("Size (MB):", round(os.path.getsize(archive) / (1024**2), 2))

print("\nRESULT FILES:", len(result_files))
print("EXPORTED CODE CELLS:", len(code_cells))

print("\nDOWNLOAD YOUR FILES:")

display(FileLink(results_zip))
display(FileLink(code_zip))

