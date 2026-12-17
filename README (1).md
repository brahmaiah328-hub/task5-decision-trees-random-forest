# Task 5: Decision Trees and Random Forests

## Objective
Learn tree-based models for classification: train a Decision Tree, analyze overfitting, compare it with a Random Forest, interpret feature importance and evaluate with cross-validation.

## Tools
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Graphviz

## Dataset
Titanic dataset (`titanic.csv`), already cleaned. Target column: `Survived` (1 = survived, 0 = died).

## Steps
1. Loaded the data and split it into 80% train and 20% test (stratified).
2. Trained a Decision Tree Classifier and visualized it (`decision_tree.png`, `decision_tree.dot`).
3. Analyzed overfitting by varying `max_depth` (`overfitting_depth.png`) and picked the best depth.
4. Trained a Random Forest (200 trees) and compared its accuracy with the single tree.
5. Interpreted feature importances (`feature_importance.png`).
6. Evaluated all models with 5-fold cross-validation.

## Results

| Model | Test Accuracy | 5-Fold CV Accuracy |
|---|---|---|
| Decision Tree (full depth) | ___ | 0.757 ± 0.024 |
| Decision Tree (tuned, max_depth=___) | ___ | 0.783 ± 0.037 |
| Random Forest (200 trees) | ___ | 0.795 ± 0.041 |

- The unrestricted tree reaches 100% training accuracy but scores lower on unseen data, which is overfitting. Limiting `max_depth` reduced this and improved accuracy.
- On a single small test split the models are close, so cross-validation is the more reliable comparison. In cross-validation the Random Forest was slightly better and more stable.
- The Random Forest predicts "Died" better than "Survived" because the data has about twice as many deaths as survivors.

### Feature importance (Random Forest)

| Feature | Importance |
|---|---|
| Fare | 0.288 |
| Sex_male | 0.274 |
| Age | 0.250 |
| Pclass | 0.054 |
| SibSp | 0.039 |
| Parch | 0.039 |
| Embarked_S | 0.038 |
| Embarked_Q | 0.016 |

Fare, Sex and Age are the most important features. Impurity-based importance can favor continuous features such as Fare and Age.

## Files
- `task5_titanic.ipynb`: notebook with code and outputs
- `titanic.csv`: dataset
- `decision_tree.png`, `overfitting_depth.png`, `feature_importance.png`: saved charts
- `decision_tree.dot`: Graphviz export of the tree

## How to run
```
pip install pandas numpy scikit-learn matplotlib
```
Put `titanic.csv` in the same folder and run all cells in the notebook.

## Interview questions

1. **How does a decision tree work?** It repeatedly splits the data on the feature and threshold that best separates the classes, until it reaches leaves that give a prediction.
2. **What is entropy and information gain?** Entropy measures how mixed the classes are in a node. Information gain is the drop in entropy after a split, and the tree picks the split with the highest gain.
3. **How is a random forest better than a single tree?** It averages many trees trained on different samples and feature subsets, which reduces variance and overfitting.
4. **What is overfitting and how do you prevent it?** Overfitting is when a model memorizes the training data and does poorly on new data. Prevent it by limiting `max_depth`, setting `min_samples_leaf`, pruning, using cross-validation or using an ensemble.
5. **What is bagging?** Bootstrap aggregating: train each model on a random sample drawn with replacement, then combine the predictions by voting or averaging.
6. **How do you visualize a decision tree?** With `plot_tree` from Scikit-learn or `export_graphviz` and Graphviz.
7. **How do you interpret feature importance?** It shows how much each feature reduces impurity across the trees. Higher means the feature is used more for decisions. The values sum to 1.
8. **What are the pros and cons of random forests?** Pros: accurate, robust to overfitting, handles many feature types. Cons: slower, less interpretable than a single tree, and impurity importance can be biased toward continuous features.
