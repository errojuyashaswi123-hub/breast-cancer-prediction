<<<<<<< HEAD
# 🎗️ Breast Cancer Prediction App

A machine learning web application that predicts whether a breast tumor is **Benign** or **Malignant** based on diagnostic cell nucleus measurements.

## 🚀 Live Demo
Deploy this app on **Streamlit Cloud** for free!

## 📊 Dataset
- **Source:** Wisconsin Breast Cancer Diagnostic Dataset (UCI ML Repository)
- **Samples:** 569 (357 Benign, 212 Malignant)
- **Features:** 30 numeric features (mean, error, worst values of 10 measurements)

## 🤖 Models Trained

| Model | Test Accuracy | CV Accuracy (5-fold) |
|---|---|---|
| Logistic Regression ⭐ | 98.25% | 98.02% |
| SVM | 98.25% | 97.14% |
| Random Forest | 95.61% | 96.04% |

Best model: **Logistic Regression** (selected automatically)

## 🏗️ Project Structure

```
breast-cancer-prediction/
├── app.py              # Streamlit web application
├── model.py            # Model training script
├── model.pkl           # Trained model + scaler (auto-generated)
├── requirements.txt    # Python dependencies
└── README.md
```

## 🛠️ Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/breast-cancer-prediction.git
cd breast-cancer-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (generates model.pkl)
python model.py

# 4. Run the app
streamlit run app.py
```

## ☁️ Deploy to Streamlit Cloud

1. Push this repo to **GitHub**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"** → select your repo
4. Set **Main file path** to `app.py`
5. Click **Deploy!** 🎉

> ⚠️ **Note:** `model.pkl` must be committed to your GitHub repo for deployment to work. Run `python model.py` locally first, then commit the generated `model.pkl`.

## ⚠️ Disclaimer
This tool is for **educational purposes only** and should NOT be used as a substitute for professional medical diagnosis.

## 📚 Features
- Interactive sliders for all 30 diagnostic measurements
- Real-time prediction with confidence score
- Gauge chart and donut chart visualization
- Radar chart for mean features
- Model performance comparison

---
Built with ❤️ using Streamlit, scikit-learn, and Plotly
=======
# breast-cancer-prediction
ML web app to predict breast cancer from diagnostic measurements
>>>>>>> 0ab79ceed4e6b0e06d3cd8a7271f44b4d7db60a7
