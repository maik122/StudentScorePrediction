# 🎓 Student Score Predictor — Streamlit App

A multi-page web app that lets you **explore** student data, **compare** ML models, and **predict** exam scores interactively.

---

## 📁 Files

```
student_score_app/
├── app.py                          ← Main Streamlit application
├── requirements.txt                ← Python dependencies
├── StudentPerformanceFactors.csv   ← (optional) place your CSV here
└── saved_models/                   ← auto-created when you run the app
```

---

## 🚀 Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

---

## ☁️ Deploy on Streamlit Cloud

1. Push all files to a **public GitHub repository**.
2. Go to https://share.streamlit.io → click **"New app"**.
3. Select your repo, set **Main file path** to `app.py`.
4. Click **Deploy** — done!

> **Tip:** If you want the CSV bundled (so users don't have to upload it), add  
> `StudentPerformanceFactors.csv` to the same GitHub repo next to `app.py`.

---

## 🖥️ App pages

| Page | What users can do |
|------|-------------------|
| 🏠 Home | Overview, dataset summary |
| 📊 Data Explorer | Histograms, scatter plots, correlation heatmap |
| 🤖 Model Performance | Compare R², RMSE, MAE · Actual vs Predicted · Feature importances |
| 🔮 Predict Score | Fill in a student's details → get an instant predicted exam score |

---

## 🤖 Models trained automatically

- **Linear Regression** (baseline)
- **Polynomial Regression** (degree=2, Ridge regularisation)
- **Random Forest** (200 trees)
- **Gradient Boosting** (200 trees, lr=0.1)

Models are cached in memory during the session and saved to `saved_models/` as `.pkl` files.

---

## 📌 Notes

- Missing values are imputed with the column mean automatically.
- Three derived features are engineered: `Study_Efficiency`, `Sleep_Study_Ratio`, `Hours_Extracurricular`.
- On Streamlit Cloud the `saved_models/` folder is ephemeral — models retrain on each new session (takes ~30 s on first visit).