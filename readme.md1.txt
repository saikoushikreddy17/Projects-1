# 🎬 Movie Success Prediction Using Machine Learning

This project predicts whether a movie will be **Hit, Average, or Flop** using machine learning classification algorithms.  
The model uses features such as **budget, duration, genre, director popularity, actor popularity, critic rating, audience rating, and box-office collection**.

The project compares multiple ML models and automatically identifies the **best performing** one.

---

## 📁 Project Structure

```
movie-success-prediction/
│
├── dataset.csv
├── movie_success.py
├── Movie_Success_Prediction.ipynb
├── outputs/
│   ├── DecisionTree.joblib
│   ├── NaiveBayes.joblib
│   ├── KNN.joblib
│   ├── GradientBoosting.joblib
│   ├── results.txt
│   ├── predictions.csv
│   └── confusion_matrix_best.png
└── README.md
```

---

## 📊 Dataset Features

| Feature | Description |
|--------|-------------|
| budget | Production budget of the movie |
| duration | Movie runtime in minutes |
| genre | Movie genre |
| director_popularity | Popularity score of director |
| actor1_popularity | Popularity score of lead actor |
| critic_rating | Critic review score |
| audience_rating | Viewer rating |
| box_office_numeric | Numerical box-office earning |
| success | Target label: Hit / Average / Flop |

---

## 🤖 Machine Learning Models Used

- Decision Tree Classifier  
- Gaussian Naive Bayes  
- K-Nearest Neighbors (KNN)  
- Gradient Boosting Classifier  

All models are trained and evaluated. The best model is selected automatically.

---

## 🚀 How to Run

### Install dependencies:
```
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### Run the script:
```
python movie_success.py
```

### Output files will be saved in:
```
outputs/
```

---

## 📄 Output Files Explained

| File | Description |
|------|-------------|
| results.txt | Accuracy & classification reports for all models |
| predictions.csv | True vs Predicted labels for test set |
| confusion_matrix_best.png | Best model’s confusion matrix plot |
| *.joblib | Saved model files |

---

## 📈 Confusion Matrix Example
The confusion matrix image is saved at:
```
outputs/confusion_matrix_best.png
```

