
# Cinema Audience Forecasting – A Technical Exploration

This repository documents an ongoing experimental effort to forecast cinema audience attendance using a mixture of feature‑engineered time‑series models, per‑theater regressors, and sequential autoregressive forecasting.

The problem is intentionally challenging: the dataset is irregular, noisy, sparsely populated for many theaters, and shows significant differences between online booking behavior (BookNow) and on‑site POS sales (CinePOS).  
This repository serves as an open space for experimentation, iteration, and collaboration.

---

## 🔍 Problem Overview

The dataset comes from two different systems:

- **BookNow** – online ticket bookings  
- **CinePOS** – point‑of‑sale ticket sales inside theaters  

Each system has different coverage, different missingness patterns, and very different behavioral trends. The final task is to forecast audience attendance for thousands of theater–date combinations.

Challenges include:

- Massive **missing data** across both sources (bookings, visits, POS)
- Theaters with **very short histories** (sometimes <10 days)
- Some theaters not appearing in POS at all
- Long tail of theaters showing near‑flat zero patterns
- Highly irregular shifts in volume depending on festivals, weekends, movie releases
- Forecast horizon requires **sequential predictions**, not one‑shot regression

Despite these obstacles, several model families were tested.

---

## 📸 Dataset Visuals & Diagnostics

### Daily POS Sales (CinePOS)
![CinePOS Daily Sales](CinePOS_daily_sales.jpg)

### BookNow Daily Visits
![BookNow Daily Visits](Booknow_daily_visits.jpg)

### Visits vs Online Bookings
![Visits vs Online Bookings](Visits_vs_Online_bookings.jpg)

### Forecast vs Actual (Validation)
![Forecast vs Actual](Forecast_vs_actual.jpg)

### Diagnostics Panel
![Diagnostics](daignostics.jpg)

### Top 15 Most Important Features
![Top 15 Features](Top_15_features.jpg)

---

## 🧠 Approaches Attempted

A variety of methods were attempted throughout this project:

### **✓ Per‑Theater LightGBM Autoregressive Models**
- Each theater trains its own model.
- Uses lags, rolling windows, booking lags, day‑of‑week encodings.
- Sequentially forecasts future days using previous predictions.
- Performed consistently and produced stable outputs.

### **✓ Global LightGBM + Compact Top‑Feature Regime**
- Trained on the merged daily data across all theaters.
- Extracted feature importances.
- Built a fast compact model using only top N features.

### **✗ Pooled Models / Joint Per‑Theater + Global Models**
Initially promising but collapsed during prediction due to:
- mismatched feature spaces,
- missing POS data per theater,
- theaters with no historical overlap between systems.

### **✗ NeuralForecast (NHITS, NBEATS)**
Multiple attempts failed due to:
- incompatible library versions,
- missing PyTorch loss classes,
- dataset schema not aligning with the strict NeuralForecast requirements,
- GPU training instability in Kaggle’s environment.

### **✗ Hybrid Pooled + Local Blends**
The idea included:
- global pooled model for base signal,
- local models for per‑theater correction,
- weighted blending by recent activity.

However, numerous data consistency issues made this approach unreliable.

---

## ⚠️ Why This Dataset is Extremely Difficult

1. **High heterogeneity** between theaters  
2. **Sparse sequences** — many theaters have only a few days of real data  
3. **Frequent zeros** but not genuine zero‑inflation behavior  
4. **Major differences** between BookNow and POS trends  
5. **Non‑stationary booking behavior** around festivals & events  
6. **Irregular missingness**, not easily imputable  
7. **Forecasting horizon requires autoregression**, amplifying small modeling errors

This dataset is closer to real‑world messy forecasting than to a curated competition dataset.

---

## 🚧 What Worked Best (So Far)

The strongest and most reliable approach has been:

### **Per‑Theater Sequential LightGBM Pipeline**
- Train a model *inside each theater* on its own history.
- Use autoregressive loops for horizon forecasting.
- Fall back to medians when history is short.
- Use carefully engineered lag, roll, and calendar features.

This approach avoids contamination between theaters and handles noisy/irregular patterns gracefully.

---

## 🌱 Invitation to Collaborate

This repository is *intentionally open* for contributions.

If you:
- have novel ideas,
- can spot modeling or data‑cleaning mistakes,
- want to try deep learning or probabilistic forecasting,
- or simply want to improve stability and reproducibility,

you are warmly invited to join.

The goal is not just a competition score—but to meaningfully explore one of the most challenging real‑world forecasting datasets available.

---

## 📬 Contact / Contributions

Open an issue or pull request with:
- new model attempts  
- feature engineering ideas  
- error fixes  
- alternative interpretations of the dataset  

Every contribution is welcome.

---

## Author 
Abhishek Guru
Data Science and AI Enthusiast- IIT Madras

## 📄 License  
This project is open for research and experimentation.

