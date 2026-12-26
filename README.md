# Machine Learning Classifier Comparison

[View Live Demo on Render](https://ml-classifier-comparison.onrender.com/)

This project allows users to choose between dozens of combinations of classifiers, evaluation methods, and normalization techniques on specific datasets to compare performance. Combinations are ranked by accuracy, with computational cost used as a tiebreaker, and the user can visualize datasets with scatter plots.

This was originally a capstone project comparing these combinations manually. I then refactored it to let users interactively select combinations and automatically generate accuracy rankings.

## Datasets analyzed

Five datasets from sklearn:
- **Noisy circles**
- **Noisy moons**
- **Blobs**
- **Anisotropically distributed data**
- **Varied data**

## Technologies Used

- Back end: Python 3.14, Flask
- Machine learning: scikit-learn
- Numerical computing: NumPy
- Plot generation: Matplotlib
- Deployment: Render (via Gunicorn)
- Front end: HTML with Jinja2 templating, CSS, JavaScript

## Methods compared

**Classifiers**:
- Naive Bayes
- Decision tree
- Support vector machine (SVM)
- K-nearest neighbors (KNN) (k=3, 5, 7)
- Artificial neural networks (ANN)

**Evaluation methods**:
- Holdout (train/test split)
- Random subsampling
- Leave-one-out cross-validation
- K-fold cross-validation (k=3, 5, 10)

**Normalization techniques**:
- Min-max normalization
- Z-score normalization  
- Unnormalized

## Dataset plots

<img src="./ml_comparison/static/images/plots/noisy_circles_plot_light.png" width="500" height="360">
<img src="./ml_comparison/static/images/plots/noisy_moons_plot_light.png" width="500" height="360">
<img src="./ml_comparison/static/images/plots/blobs_plot_light.png" width="500" height="360">
<img src="./ml_comparison/static/images/plots/anisotropic_plot_light.png" width="500" height="360">
<img src="./ml_comparison/static/images/plots/varied_plot_light.png" width="500" height="360">

## Future Additions
- Stylize front end using Tailwind
- Allow user to display top half or top quarter of ranked combinations

## Run Locally
```bash
# Clone repository
git clone https://github.com/kendomi0/ml-classifier-comparison.git
cd ml-classifier-comparison

# Create virtual environment
python -m venv venv

# Activate virtual environment
venv\Scripts\activate # Windows
source venv/bin/activate # MacOS/Linux

# Install dependencies
pip install -r requirements.txt

# Run the flask app
python -m flask run

# View app at http://127.0.0.1:5000
```
