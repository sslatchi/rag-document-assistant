# Machine Learning Algorithms from Scratch

Classic classifiers and PCA written with nothing but **NumPy**, each one tested against **scikit-learn** for correctness. The goal is to understand what the library calls actually do: the math, the numerical tricks, and the edge cases.

| Algorithm | How it's implemented |
|---|---|
| k-nearest neighbors | Vectorized distance matrix (`‖a‖² + ‖b‖² − 2a·b`), `argpartition` to find the k nearest in linear time, uniform or distance weights |
| Decision tree (CART) | Gini or entropy. For each feature, samples are sorted once and every split is scored in one pass with cumulative class counts. Depth and leaf limits, feature importances |
| PCA | SVD of the centered data, deterministic component signs, keep k components or enough to explain a share of variance, optional whitening |
| Logistic regression | Multinomial softmax, L2 penalty, full-batch gradient descent with a numerically stable softmax |
| Linear SVM | Hinge loss solved in the dual with coordinate descent (the LIBLINEAR method), one-vs-rest for multiclass |

Plus `StandardScaler`, a stratified `train_test_split`, accuracy, confusion matrix, and macro/weighted precision, recall and F1.

## Results against scikit-learn

| Dataset | Model | Accuracy (ours) | Accuracy (scikit-learn) | Fit time (ours) |
|---|---|--:|--:|--:|
| Breast cancer | k-NN (k=5) | 0.971 | 0.971 | 0 ms |
| Breast cancer | Decision tree (depth 8) | 0.959 | 0.953 | 43 ms |
| Breast cancer | Logistic regression | 0.977 | 0.977 | 145 ms |
| Breast cancer | Linear SVM | 0.982 | 0.965 | 78 ms |
| Wine | k-NN (k=5) | 0.962 | 0.962 | 0 ms |
| Wine | Decision tree (depth 8) | 0.925 | 0.943 | 3 ms |
| Wine | Logistic regression | 1.000 | 1.000 | 42 ms |
| Wine | Linear SVM | 1.000 | 0.981 | 16 ms |
| Digits | k-NN (k=5) | 0.970 | 0.970 | 0 ms |
| Digits | Decision tree (depth 8) | 0.827 | 0.822 | 205 ms |
| Digits | Logistic regression | 0.961 | 0.965 | 710 ms |
| Digits | Linear SVM | 0.950 | 0.948 | 3558 ms |

Accuracy matches scikit-learn closely on every dataset. Run `python benchmarks/compare.py` to reproduce.

![Decision boundaries of each classifier on the two-moons dataset](docs/decision_boundaries.png)

![PCA of the handwritten digits dataset](docs/pca_digits.png)

## Usage

```python
from sklearn.datasets import load_wine
from mlscratch import DecisionTreeClassifier, PCA, StandardScaler, train_test_split

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
scaler = StandardScaler().fit(X_train)

tree = DecisionTreeClassifier(max_depth=4).fit(scaler.transform(X_train), y_train)
print(tree.score(scaler.transform(X_test), y_test))
print(tree.feature_importances_)

Z = PCA(n_components=0.95).fit_transform(scaler.transform(X_train))  # keep 95% of variance
```

The API mirrors scikit-learn (`fit`, `predict`, `predict_proba`, `score`, `transform`), so models can be swapped in and out.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # 34 tests
python benchmarks/compare.py    # accuracy and timing table
python examples/plots.py        # redraw the figures in docs/
```

## Tests

Every model is checked three ways:

- **Against scikit-learn** on the breast cancer, wine, iris and digits datasets: same predictions for k-NN, same explained variance and components (up to sign) for PCA, and accuracy within a small margin for the iterative models.
- **On hand-built cases** with a known answer: a tree must find the one informative feature and its threshold, an SVM must separate a clean margin, whitened PCA output must have identity covariance, distance-weighted k-NN must return an exact match.
- **On bad input**: NaNs, wrong shapes, empty data, unfitted models and invalid settings raise clear errors.

## Layout

```
mlscratch/
  knn.py            k-nearest neighbors
  tree.py           CART decision tree
  pca.py            principal component analysis
  linear.py         logistic regression and linear SVM
  preprocessing.py  scaling and splitting
  metrics.py        accuracy, confusion matrix, precision/recall/F1
tests/              pytest suite, compared against scikit-learn
benchmarks/         accuracy and timing comparison
examples/plots.py   figures in docs/
```
