"""
============================================================
  TASK 3: Car Price Prediction with Machine Learning
  DecodeLabs AI Internship Program – Batch 2026
  Author : Ali Raza
  Models : Linear Regression | Random Forest | Gradient Boosting
  GUI    : Gradio
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import gradio as gr

# ─────────────────────────────────────────────────────────────
# 1. LOAD & CLEAN
# ─────────────────────────────────────────────────────────────
DATA = '/mnt/user-data/uploads/car_data.csv'
df_raw = pd.read_csv(DATA)

print("=" * 55)
print("DATASET OVERVIEW")
print("=" * 55)
print(f"Shape       : {df_raw.shape}")
print(f"Date Range  : {df_raw['Year'].min()} – {df_raw['Year'].max()}")
print(f"Cars        : {df_raw['Car_Name'].nunique()} unique models")
print(f"Missing     : {df_raw.isnull().sum().sum()} values")
print(df_raw[['Selling_Price','Present_Price','Driven_kms']].describe().round(2))

# ─────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
df = df_raw.copy()
df['Car_Age']      = 2024 - df['Year']                        # Age of car
df['Price_per_km'] = df['Present_Price'] / (df['Driven_kms'] + 1)  # Value efficiency
df['Age_x_KM']     = df['Car_Age'] * df['Driven_kms']        # Wear composite

# Label Encoders (fit on fixed vocabulary)
le_fuel   = LabelEncoder().fit(['CNG', 'Diesel', 'Petrol'])
le_seller = LabelEncoder().fit(['Dealer', 'Individual'])
le_trans  = LabelEncoder().fit(['Automatic', 'Manual'])

df['Fuel_Enc']   = le_fuel.transform(df['Fuel_Type'])
df['Seller_Enc'] = le_seller.transform(df['Selling_type'])
df['Trans_Enc']  = le_trans.transform(df['Transmission'])

FEATURES = ['Present_Price', 'Driven_kms', 'Car_Age', 'Owner',
            'Fuel_Enc', 'Seller_Enc', 'Trans_Enc',
            'Price_per_km', 'Age_x_KM']

X = df[FEATURES]
y = df['Selling_Price']

# ─────────────────────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT & SCALE
# ─────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler    = StandardScaler()
Xtr_s     = scaler.fit_transform(X_train)
Xte_s     = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────────────────────────
MODELS = {
    'Linear Regression':  LinearRegression(),
    'Random Forest':      RandomForestRegressor(n_estimators=200, random_state=42),
    'Gradient Boosting':  GradientBoostingRegressor(n_estimators=200, random_state=42),
}

results = {}
for name, m in MODELS.items():
    m.fit(Xtr_s, y_train)
    p = m.predict(Xte_s)
    results[name] = dict(
        model=m, preds=p,
        R2   = round(r2_score(y_test, p), 4),
        MAE  = round(mean_absolute_error(y_test, p), 3),
        RMSE = round(np.sqrt(mean_squared_error(y_test, p)), 3),
    )

# Best = highest R²
best_name  = max(results, key=lambda k: results[k]['R2'])
best_model = results[best_name]['model']
best_preds = results[best_name]['preds']
rf_model   = results['Random Forest']['model']

print("\n" + "=" * 55)
print("MODEL RESULTS")
print("=" * 55)
for n, r in results.items():
    star = " ← BEST" if n == best_name else ""
    print(f"  {n:<25}  R²={r['R2']}  MAE={r['MAE']}  RMSE={r['RMSE']}{star}")

# ─────────────────────────────────────────────────────────────
# 5. ANALYSIS DASHBOARD (saved as PNG)
# ─────────────────────────────────────────────────────────────
def dark_ax(ax, title):
    ax.set_facecolor('#1a1a2e')
    ax.set_title(title, fontsize=11, fontweight='bold', color='white', pad=8)
    ax.tick_params(colors='#aaaaaa', labelsize=8)
    ax.xaxis.label.set_color('#cccccc')
    ax.yaxis.label.set_color('#cccccc')
    for sp in ax.spines.values():
        sp.set_edgecolor('#333355')

fig, axes = plt.subplots(3, 2, figsize=(15, 17))
fig.patch.set_facecolor('#0f0f1a')

# Plot 1 – Actual vs Predicted
ax = axes[0, 0]
ax.scatter(y_test, best_preds, alpha=0.65, color='#00d4ff', s=50, edgecolors='none')
mn, mx = min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())
ax.plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect fit')
dark_ax(ax, f"✅ Actual vs Predicted  ({best_name})")
ax.set_xlabel("Actual Price (₹ Lakhs)"); ax.set_ylabel("Predicted Price (₹ Lakhs)")
ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=8)

# Plot 2 – Feature Importance (Random Forest)
ax = axes[0, 1]
imp = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values()
colors_imp = sns.color_palette("plasma", len(imp))
ax.barh(imp.index, imp.values, color=colors_imp)
dark_ax(ax, "🔑 Feature Importance (Random Forest)")
ax.set_xlabel("Importance Score")

# Plot 3 – Model Comparison (R²)
ax = axes[1, 0]
names_m = list(results.keys())
r2s     = [results[n]['R2'] for n in names_m]
bar_c   = ['#e74c3c' if n == best_name else '#3498db' for n in names_m]
bars    = ax.bar(names_m, r2s, color=bar_c, edgecolor='#333355')
for b, v in zip(bars, r2s):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.005,
            f'{v:.4f}', ha='center', fontsize=9, color='white', fontweight='bold')
dark_ax(ax, "📊 Model Comparison – R² Score")
ax.set_ylabel("R² Score"); ax.set_ylim(0, 1.15)
ax.tick_params(axis='x', labelsize=8)

# Plot 4 – Residuals
ax = axes[1, 1]
resid = y_test.values - best_preds
ax.hist(resid, bins=28, color='#9b59b6', edgecolor='#333355', alpha=0.85)
ax.axvline(0, color='#e74c3c', lw=2, linestyle='--', label='Zero error')
dark_ax(ax, "📉 Residuals Distribution")
ax.set_xlabel("Residual (Actual − Predicted)"); ax.set_ylabel("Count")
ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=8)

# Plot 5 – Price Distribution
ax = axes[2, 0]
ax.hist(df_raw['Selling_Price'], bins=30, color='#f39c12', edgecolor='#333355', alpha=0.85)
ax.axvline(df_raw['Selling_Price'].mean(), color='#e74c3c', lw=2, linestyle='--',
           label=f"Mean ₹{df_raw['Selling_Price'].mean():.1f}L")
dark_ax(ax, "💰 Selling Price Distribution")
ax.set_xlabel("Selling Price (₹ Lakhs)"); ax.set_ylabel("Count")
ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=8)

# Plot 6 – Price vs Car Age
ax = axes[2, 1]
sc = ax.scatter(df['Car_Age'], df_raw['Selling_Price'],
                c=df_raw['Present_Price'], cmap='plasma', alpha=0.65, s=45)
cb = plt.colorbar(sc, ax=ax)
cb.set_label('Present Price (L)', color='#cccccc')
cb.ax.yaxis.set_tick_params(color='#aaaaaa')
plt.setp(cb.ax.yaxis.get_ticklabels(), color='#aaaaaa')
dark_ax(ax, "🚗 Selling Price vs Car Age")
ax.set_xlabel("Car Age (Years)"); ax.set_ylabel("Selling Price (₹ Lakhs)")

fig.suptitle(
    "Car Price Prediction – Analysis Dashboard\n"
    "DecodeLabs AI Internship | Author: Ali Raza",
    fontsize=14, fontweight='bold', color='white', y=1.005)
plt.tight_layout()

CHART_PATH = '/tmp/car_dashboard.png'
plt.savefig(CHART_PATH, dpi=130, bbox_inches='tight', facecolor='#0f0f1a')
plt.close()
print(f"[✓] Dashboard chart saved")

# ─────────────────────────────────────────────────────────────
# 6. GRADIO PREDICTION FUNCTION
# ─────────────────────────────────────────────────────────────
CAR_NAMES = sorted(df_raw['Car_Name'].str.title().unique().tolist())

def predict_price(car_name, year, present_price, driven_kms,
                  fuel_type, selling_type, transmission, owner):
    car_age      = 2024 - int(year)
    price_per_km = present_price / (driven_kms + 1)
    age_x_km     = car_age * driven_kms
    fuel_enc     = le_fuel.transform([fuel_type])[0]
    seller_enc   = le_seller.transform([selling_type])[0]
    trans_enc    = le_trans.transform([transmission])[0]

    row = np.array([[present_price, driven_kms, car_age, owner,
                     fuel_enc, seller_enc, trans_enc,
                     price_per_km, age_x_km]])
    row_s = scaler.transform(row)

    all_preds = {n: max(0.1, round(r['model'].predict(row_s)[0], 2))
                 for n, r in results.items()}
    best_price = all_preds[best_name]
    low  = round(best_price * 0.90, 2)
    high = round(best_price * 1.10, 2)

    return f"""## 🚗 {car_name}  ({int(year)})

### 💰 Predicted Selling Price
# ₹ {best_price:.2f} Lakhs

**Confidence Band:** ₹ {low} L – ₹ {high} L &nbsp;*(±10%)*

---

### 🤖 All Model Estimates
| Model | Price |
|---|---|
| 📐 Linear Regression | ₹ {all_preds['Linear Regression']:.2f} L |
| 🌲 Random Forest | ₹ {all_preds['Random Forest']:.2f} L |
| 🚀 Gradient Boosting ⭐ | ₹ {all_preds['Gradient Boosting']:.2f} L |

---

### 📋 Your Car Details
| Feature | Value |
|---|---|
| Car Age | {car_age} years |
| KMs Driven | {int(driven_kms):,} km |
| Fuel Type | {fuel_type} |
| Transmission | {transmission} |
| Seller Type | {selling_type} |
| Previous Owners | {int(owner)} |

---
*Best model: **{best_name}** · R² = {results[best_name]['R2']}*
"""

def get_metrics_df():
    rows = []
    for n, r in results.items():
        rows.append({
            "Model": ("⭐ " if n == best_name else "   ") + n,
            "R² Score": r['R2'],
            "MAE (₹ Lakhs)": r['MAE'],
            "RMSE (₹ Lakhs)": r['RMSE'],
        })
    return pd.DataFrame(rows)

# ─────────────────────────────────────────────────────────────
# 7. GRADIO UI
# ─────────────────────────────────────────────────────────────
CSS = """
#predict-btn {
    background: linear-gradient(135deg, #6c63ff, #00d4ff) !important;
    color: white !important; font-size: 16px !important;
    font-weight: 700 !important; border-radius: 10px !important;
}
"""

with gr.Blocks(title="🚗 Car Price Predictor", css=CSS, theme=gr.themes.Soft()) as app:

    gr.Markdown("""
    # 🚗 Car Price Prediction – ML App
    ### DecodeLabs AI Internship · Batch 2026 · **Ali Raza**
    > Predicts the **resale price** of a used car using 3 ML models trained on real Kaggle data.
    """)

    with gr.Tabs():

        # Tab 1 – Predict
        with gr.Tab("🔮 Predict Price"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 🛠️ Enter Car Details")
                    i_car    = gr.Dropdown(choices=CAR_NAMES, value="Swift", label="Car Model")
                    i_year   = gr.Slider(2003, 2023, step=1, value=2016, label="Year of Purchase")
                    i_price  = gr.Number(value=6.5,   label="Showroom Price Today (₹ Lakhs)", precision=2)
                    i_kms    = gr.Number(value=30000, label="Kilometres Driven")
                    i_fuel   = gr.Radio(["Petrol","Diesel","CNG"],  value="Petrol", label="Fuel Type")
                    i_seller = gr.Radio(["Dealer","Individual"],    value="Dealer", label="Seller Type")
                    i_trans  = gr.Radio(["Manual","Automatic"],     value="Manual", label="Transmission")
                    i_owner  = gr.Slider(0, 3, step=1, value=0, label="Previous Owners")
                    btn = gr.Button("💡 Predict Selling Price", elem_id="predict-btn")

                with gr.Column(scale=1):
                    gr.Markdown("### 📊 Result")
                    out = gr.Markdown("*Fill in the left panel and click Predict →*")

            btn.click(fn=predict_price,
                      inputs=[i_car,i_year,i_price,i_kms,i_fuel,i_seller,i_trans,i_owner],
                      outputs=out)

        # Tab 2 – Dashboard
        with gr.Tab("📈 Analysis Dashboard"):
            gr.Markdown("### Full EDA & Model Performance Dashboard")
            gr.Image(value=CHART_PATH, show_label=False)

        # Tab 3 – Metrics
        with gr.Tab("🏆 Model Metrics"):
            gr.Markdown("### All Model Metrics on Test Set (20% hold-out)")
            gr.Dataframe(value=get_metrics_df(), interactive=False)
            gr.Markdown(f"""
**Dataset:** {len(df_raw)} cars · {df_raw['Car_Name'].nunique()} models · Years {df_raw['Year'].min()}–{df_raw['Year'].max()}

**Features:** Present Price · KMs Driven · Car Age · Owner · Fuel · Seller Type · Transmission · Price/KM · Age×KM

**Best Model:** {best_name} with **R² = {results[best_name]['R2']}** · MAE = ₹{results[best_name]['MAE']} L
            """)

        # Tab 4 – About
        with gr.Tab("ℹ️ About"):
            gr.Markdown(f"""
## Task 3 – Car Price Prediction with ML
*DecodeLabs AI Internship Program – Batch 2026*

### 🔧 Tech Stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Gradio

### 🧠 3 Models Compared
| | Model | Use |
|---|---|---|
| 📐 | Linear Regression | Baseline |
| 🌲 | Random Forest | Ensemble (bagging) |
| 🚀 | **Gradient Boosting** | **Best performer** |

### 🔬 Feature Engineering
| Feature | Formula |
|---|---|
| `Car_Age` | 2024 − Year |
| `Price_per_km` | Present Price ÷ KMs Driven |
| `Age_x_KM` | Car Age × KMs Driven |

### 📦 Dataset
- Source: Kaggle (Car Price Prediction Challenge)
- 301 records · 0 missing values · 3 fuel types · 2 transmission types

*Author: **Ali Raza** | DecodeLabs AI Internship Batch 2026*
            """)

if __name__ == "__main__":
    print("\n[✓] Launching Gradio app...")
    app.launch(share=True)
