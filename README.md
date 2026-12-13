[readme_md.md](https://github.com/user-attachments/files/36284792/readme_md.md)
# Content-Based Movie Recommender & Iris Classifier

This repository contains a Jupyter Notebook (`1_python_google.ipynb`) implementing two introductory machine learning workflows in Python with `scikit-learn` and `pandas`:

1. **Iris Flower Classification:** Trains a `DecisionTreeClassifier` on the Iris dataset and predicts species for new flower measurements.
2. **Content-Based Movie Recommender:** Uses `CountVectorizer` and `cosine_similarity` to recommend movies similar to a selected title based on metadata features.

---

## Project Contents

* `1_python_google.ipynb` — Main Jupyter Notebook containing both workflows and saved outputs.
* `movie_dataset.csv` — Movie metadata dataset used by the recommendation engine *(place in the same directory as the notebook)*.

---

## How It Works

### Part 1: Iris Classification (`DecisionTreeClassifier`)
* Loads the built-in Iris dataset via `sklearn.datasets.load_iris()`.
* Splits features (`x`) and labels (`y`) into training and test sets (`test_size=0.2`, `random_state=42`).
* Fits a `DecisionTreeClassifier(random_state=42)`, evaluates accuracy on the test split, and predicts the class for a sample input (`[15.1, 6.5, 1.4, 0.6]`).

### Part 2: Cosine Similarity & Movie Recommendation Engine
* **Vectorization Demo:** Demonstrates `CountVectorizer` and `cosine_similarity` on two short text strings (`"London Paris London"` and `"Paris Paris London"`).
* **Feature Selection & Cleaning:** Reads `movie_dataset.csv` with `pandas`, fills missing values in `keywords`, `cast`, `genres`, and `director` with empty strings, and combines them into a `combined_features` column.
* **Similarity Ranking:** Converts `combined_features` into a word-count matrix with `CountVectorizer`, computes the pairwise `cosine_similarity` matrix, looks up the index of `"Avatar"`, and prints the top matching movie titles in descending order of similarity.

---

## Requirements

Install the required Python libraries before running the notebook:

```bash
pip install pandas numpy scikit-learn jupyter
```

---

## How to Run

1. Clone or download this repository and ensure `movie_dataset.csv` is in the same folder as `1_python_google.ipynb`.
2. Launch Jupyter Notebook (or open the folder in VS Code):
   ```bash
   jupyter notebook 1_python_google.ipynb
   ```
3. Select **Kernel > Restart & Run All** to execute all cells in order.
