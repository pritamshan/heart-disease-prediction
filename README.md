# Heart Disease Prediction

Predicting heart disease from the UCI Heart Disease dataset, using all four hospitals (Cleveland, Hungary, Switzerland, VA Long Beach). 920 patients in total.

The main goal was not to get the highest accuracy. Missing a sick patient is much worse than a false alarm, so most of the work goes into recall, precision and choosing the right decision threshold.

Methods follow *Hands-On Machine Learning with Scikit-Learn, Keras and TensorFlow* (Aurélien Géron), mainly chapters 2, 3 and 7.

## How to run

Open `heart_disease_student.ipynb` in Google Colab and run all cells. The data downloads automatically from the UCI repository, no Kaggle account needed.

To run locally:

```
pip install numpy pandas matplotlib scipy scikit-learn xgboost
jupyter notebook heart_disease_student.ipynb
```

## What's in the notebook

1. Load the 4 hospital files and tag each row with its hospital
2. Find fake zeros (cholesterol and blood pressure of 0) and turn them into missing values
3. Stratified train/test split on hospital + target together
4. Explore the training set (correlations, chest pain types, max heart rate vs age)
5. Check whether the missing values leak which hospital a patient came from
6. Preprocessing pipeline: imputing, scaling, one hot encoding, plus a heart rate ratio feature
7. Dummy baseline, then Logistic Regression, Random Forest and XGBoost
8. Hyperparameter tuning with `RandomizedSearchCV`
9. Precision/recall curves and picking a threshold for 95% recall
10. Training on 3 hospitals and testing on the 4th
11. Final evaluation on the test set, with a bootstrap confidence interval
12. Looking at the patients the model missed

## Things I found in the data

**Cholesterol = 0 means missing, not zero.** All 123 Swiss patients have cholesterol recorded as 0. Since 93% of Swiss patients are sick, "cholesterol = 0" ends up looking like a strong sign of heart disease (88% sick) when it really just means "this patient is from Switzerland".

**Missing values give away the hospital.** A random forest trained only on *which* values are missing guesses the hospital correctly 85% of the time (guessing the biggest hospital gets 33%). Because the hospitals have very different disease rates, a model could learn "which hospital" instead of "which patient". So I dropped `ca` and `thal`, which are over 50% missing and almost only recorded at Cleveland.

**Asymptomatic chest pain is the most dangerous type.** 79% of patients with no chest pain symptoms (`cp = 4`) have heart disease, the highest of any group.

**Accuracy is misleading here.** A dummy model that calls everyone sick gets 55% accuracy and 100% recall, so recall on its own means nothing.

## Results

Cross-validation on the training set, default threshold of 0.5:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Sick missed |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.789 | 0.803 | 0.821 | 0.812 | 0.872 | 73 |
| Random Forest | 0.789 | 0.790 | 0.843 | 0.816 | 0.861 | 64 |
| XGBoost | 0.773 | 0.786 | 0.811 | 0.798 | 0.844 | 77 |

At 0.5 the models miss 64 to 77 of the 407 sick patients, which is too many. After tuning, I moved each model's threshold down to where it catches 95% of sick patients:

| Model | Threshold | Precision | Recall | ROC AUC | Sick missed |
|---|---|---|---|---|---|
| Logistic Regression | 0.29 | 0.733 | 0.951 | 0.874 | 20 |
| Random Forest | 0.36 | 0.733 | 0.951 | 0.874 | 20 |
| XGBoost | 0.26 | 0.741 | 0.951 | 0.880 | 20 |

![precision and recall vs threshold](images/precision_recall_vs_threshold_plot.png)

The three models are basically tied. XGBoost was picked as the final model, but the gap is small enough that logistic regression would be a reasonable choice too.

**Test set (XGBoost, threshold 0.26):**

| | Predicted healthy | Predicted sick |
|---|---|---|
| **Actually healthy** | 47 | 35 |
| **Actually sick** | 5 | 97 |

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.783 | 0.735 | 0.951 | 0.829 |

It caught 97 of the 102 sick patients in the test set, the same recall as in cross-validation.

![test confusion matrix](images/confusion_matrix_test_plot.png)

### Testing on a hospital the model has never seen

To get an idea of how the model would do at a new hospital, I trained on three hospitals and tested on the fourth, for each hospital in turn (section 14 of the notebook). Hungary is the one to watch: only 36% of its patients are sick, so a low threshold flags more healthy people there than anywhere else. The threshold would probably need adjusting for each hospital.

### Who gets missed

Section 16 compares the sick patients the model missed with the ones it caught, to see what the hard cases have in common.

## Limitations

- Small dataset (736 training patients), so differences between models are mostly noise
- The 95% recall target is my own choice, not a clinical standard
- `ca` and `thal` are useful features but had to be dropped because they're mostly missing
- Not a medical tool, just a learning project

## Next steps

- SHAP values to explain individual predictions
- Check whether the predicted probabilities are calibrated
- Compare recall for men and women separately (only about 21% of patients are women)
- Try `KNNImputer` or `IterativeImputer` instead of the median
- Use the full 0 to 4 severity score instead of just sick / not sick
- Threshold adjusted per hospital
- Voting classifier combining all three models

## Data

[UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), collected by Janosi, Steinbrunn, Pfisterer and Detrano (1988).
