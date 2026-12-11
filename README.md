# Discriminant Analysis (Fisher) - Project Analyse

## Description
A from-scratch implementation of Linear Discriminant Analysis (Fisher) using numpy,
with SPSS-style output, plus a graphical interface built with Tkinter.

The program computes:
- Canonical discriminant functions (eigenvalues, % of variance, canonical correlation)
- Significance tests (Wilks' Lambda and chi-square)
- Standardized canonical coefficients and the structure matrix
- Fisher classification functions
- Confusion matrix, classification accuracy, and leave-one-out cross-validation

The interface lets you load a CSV file (or the built-in Iris example), choose the
group column, set the prior probabilities (equal or based on group sizes), view the
discriminant score plot, and predict new observations.

## Project Structure
- `discriminant.py`: the `DiscriminantAnalysis` class (all the computation logic)
- `app.py`: the Tkinter graphical interface

## Technologies
- Python 3.10+
- numpy, scipy, matplotlib
- scikit-learn (only used for the Iris example)
- Tkinter (included with Python)

## Installation and Usage

```bash
git clone https://github.com/fadi-dz/Analyse_Discriminante.git
cd Analyse_Discriminante

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python3 app.py
```

> On Linux, if Tkinter is missing: `sudo apt install python3-tk`

## Using the Module Directly

```python
from discriminant import DiscriminantAnalysis

model = DiscriminantAnalysis(priors="equal").fit(X, y)
model.summary(X, y, names=["x1", "x2", "x3"])
print(model.predict(X_new))
```

## Author
Name: Fadi Djouadi

specialty: RSD
