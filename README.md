# First ML Model: Iris Flower Classifier

A beginner machine learning project that uses scikit-learn to predict the species of an iris flower from its measurements.

This is my first attempt at building, training and testing a machine learning model.

## What it does

1. Loads the built-in Iris dataset into a pandas table (150 flowers, 4 measurements each)
2. Splits the data into inputs (the measurements) and the answer (the species)
3. Holds back 20% of the flowers (30) as a test set that the model never sees while learning
4. Trains a decision tree classifier on the other 80% (120 flowers)
5. Tests the model on the unseen flowers and prints its accuracy, plus 5 predictions next to the real answers

## Data

The Iris dataset comes built into scikit-learn. It contains 150 flowers. Each one has 4 measurements (sepal length, sepal width, petal length and petal width, in cm) and belongs to one of 3 species, labelled 0, 1 or 2.

## Results

The decision tree scored an accuracy of **1.0 (100%)** on the 30 test flowers, and the first 5 predictions all matched the real species.

Iris is a small, clean and easy dataset, so a very high score is normal. The point of this project was to learn the machine learning workflow, not to build something that beats a hard problem.

## Built with

- Python 3
- pandas
- scikit-learn

## How to run

1. Install [Python 3](https://www.python.org/downloads/) if you don't have it.
2. Install the libraries: `pip install pandas scikit-learn`
3. Run the program: `python first_model.py`

## Example output

```
   sepal length (cm)  sepal width (cm)  ...  petal width (cm)  target
0                5.1               3.5  ...               0.2       0
1                4.9               3.0  ...               0.2       0
2                4.7               3.2  ...               0.2       0
3                4.6               3.1  ...               0.2       0
4                5.0               3.6  ...               0.2       0

[5 rows x 5 columns]
(150, 5)
(120, 4) (30, 4)
Accuracy: 1.0
Predictions: [1 0 2 1 1]
Actual:      [1 0 2 1 1]
```

## What I learned

- The basic machine learning workflow: load data, split it into inputs and answers, train a model, test it
- Why you hold back test data that the model has never seen
- How to train and test a decision tree in scikit-learn using `fit`, `score` and `predict`

## Next steps

- Try other models, such as a random forest, and compare their accuracy
- Try a harder dataset, since Iris is easy
- Build a project on my own data, such as game stats
