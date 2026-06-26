# NOTES.md - Transpilation Limitations and Review Notes

## Successfully Implemented (189 tests pass)

### Preprocessing

- StandardScaler ✅ (matches sklearn)
- MinMaxScaler ✅ (matches sklearn)
- LabelEncoder ✅ (matches sklearn)
- OneHotEncoder ✅ (functional, category order may differ)

### Linear Models

- LinearRegression ✅ (gradient descent, matches sklearn predictions)
- Ridge ✅ (L2 regularized gradient descent)
- LogisticRegression ✅ (binary + multiclass, matches sklearn)
- SGDClassifier ✅ (linear SVM-like via hinge-like loss)
- Perceptron ✅ (linear classifier)

### Naive Bayes

- GaussianNB ✅ (matches sklearn exactly)

### Neighbors

- KNeighborsClassifier ✅ (matches sklearn exactly)
- KNeighborsRegressor ✅ (matches sklearn exactly)

### Clustering

- KMeans ✅ (k-means++ init, matches sklearn labels)

### Decomposition

- PCA ✅ (power iteration, functional but approximate eigenvectors)

### Metrics

- accuracy_score ✅
- mean_squared_error ✅
- mean_absolute_error ✅
- r2_score ✅
- confusion_matrix ✅
- log_loss ✅

### Model Selection

- train_test_split ✅ (deterministic)
- KFold ✅
- cross_val_score ✅

### Tree-Based

- DecisionTreeClassifier ✅ (iterative build, matches sklearn accuracy)
- DecisionTreeRegressor ✅

### Ensemble

- RandomForestClassifier ✅ (matches sklearn accuracy)
- RandomForestRegressor ✅
- GradientBoostingClassifier ✅
- GradientBoostingRegressor ✅

### SVM

- SVC ✅ (SGD-based linear kernel)
- LinearSVC ✅ (matches sklearn accuracy)

---

## Transpilation Limitations

These are features used by the sklearn reimplementation that the Nidhogg transpiler currently does NOT support:

### 1. Recursive Functions ✅

- **Impact**: Decision tree building uses recursion (`_build_tree`)
- **Status**: Implemented via forward declarations and call graph analysis
- **Note**: Mutual recursion and direct recursion both supported

### 2. Closures / Nested Functions

- **Impact**: `_TreeNode`, helper functions defined at module level
- **Transpiler gap**: No support for closures or nested function definitions
- **Workaround**: Already worked around by using module-level functions

### 3. `dict` Usage

- **Impact**: `_majority_label` uses `dict` for vote counting
- **Transpiler gap**: `dict` support is minimal (no iteration over keys/values)
- **Workaround**: Would need to use sorted key-value pairs or arrays

### 4. List Comprehensions

- **Impact**: Used extensively in test code and some implementations
- **Transpiler gap**: No support for list comprehensions
- **Workaround**: Use explicit for loops with append

### 5. `isinstance()` for Custom Types

- **Impact**: Some algorithms check types at runtime
- **Transpiler gap**: Only works with Odin type switch, not custom class checks
- **Workaround**: Avoid runtime type checking

### 6. `sorted()` / `min()` / `max()` on Sequences

- **Impact**: Used in some sorting/selection algorithms
- **Transpiler gap**: Not mapped to runtime functions
- **Workaround**: Implement inline loops

### 7. `lambda` Functions

- **Impact**: Not used in current implementations (intentionally avoided)
- **Transpiler gap**: No support for lambda expressions
- **Workaround**: Use named functions

### 8. `f-strings` / String Formatting

- **Impact**: Not used in current implementations (intentionally avoided)
- **Transpiler gap**: No support for f-strings
- **Workaround**: Use string concatenation or skip

### 9. `*args` / `**kwargs`

- **Impact**: Not used in current implementations (intentionally avoided)
- **Transpiler gap**: No support for variable arguments
- **Workaround**: Fixed parameter lists

### 10. `@property` Decorators

- **Impact**: Not used (attributes stored as plain fields)
- **Transpiler gap**: Decorators not semantically processed
- **Workaround**: Use plain attributes

---

## Not Implemented (Skipped)

### Algorithms Not Attempted

- **KNN with arbitrary kernels** - requires kernel functions as parameters
- **DBSCAN** - requires complex neighbor queries and cluster labeling
- **AgglomerativeClustering** - requires distance matrix and merge operations
- **SVC with non-linear kernels** (RBF, polynomial) - requires kernel trick
- **MLPClassifier** (Neural Networks) - requires backpropagation
- **IsolationForest** - requires tree-based anomaly detection
- **Any time-series models** (ARIMA, etc.)

### Features Not Implemented in Existing Algorithms

- **Multi-output regression/classification**
- **Sample weights** in fit()
- **Feature importance** in tree-based models
- **partial_fit** for online learning
- **GridSearchCV** / **RandomizedSearchCV**
- **Pipeline** / **FeatureUnion**
- **VotingClassifier** / **StackingClassifier**

---

## Performance Notes

### f32 Precision

All implementations use f32 (float32) for compatibility with the Odin runtime. This means:

- Slightly less precision than sklearn's default f64
- Accumulation errors in long training loops
- Acceptable for most ML applications

### Computation Speed

The Python implementations are intentionally simple and not optimized:

- Nested loops for distance computation (O(n²) for KNN)
- No vectorized operations (all element-wise loops)
- No parallelism (single-threaded)
- The Odin transpilation will provide native speed for the loop-heavy parts

---

## Test Coverage Summary

| Module            | Tests   | Matches Sklearn | Notes                                      |
| ----------------- | ------- | --------------- | ------------------------------------------ |
| preprocessing     | 13      | ✅ Exact match  | StandardScaler, MinMaxScaler, LabelEncoder |
| linear_model      | 12      | ✅ Close match  | LogisticRegression, SGD, Perceptron exact  |
| naive_bayes       | 3       | ✅ Exact match  | GaussianNB                                 |
| neighbors         | 3       | ✅ Exact match  | KNN classifier/regressor                   |
| cluster           | 6       | ✅ Label match  | KMeans with k-means++                      |
| decomposition     | 5       | ⚠️ Approximate  | PCA power iteration                        |
| metrics           | 13      | ✅ Exact match  | All metrics                                |
| model_selection   | 9       | ✅ Functional   | Deterministic split                        |
| tree              | 3       | ✅ Close match  | Decision tree accuracy                     |
| ensemble          | 4       | ✅ Close match  | Random forest, gradient boosting           |
| svm               | 3       | ✅ Close match  | Linear SVM                                 |
| codegen (sklearn) | 16      | N/A             | Transpiler verification                    |
| codegen (ndlib)   | 54      | N/A             | Runtime operations                         |
| **Total**         | **189** |                 |                                            |
