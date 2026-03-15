import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .upload-box {
        border: 2px dashed #4C72B0;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        background: #f8faff;
    }
</style>
""", unsafe_allow_html=True)

# ── Mapping dictionaries ──────────────────────────────────────────────────────
QUALITY_MAP    = {"Low": 1, "Medium": 2, "High": 3}
EDUCATION_MAP  = {"High School": 1, "College": 2, "Postgraduate": 3}
DISTANCE_MAP   = {"Near": 1, "Moderate": 2, "Far": 3}
YESNO_MAP      = {"No": 0, "Yes": 1}
PEER_MAP       = {"Negative": 1, "Neutral": 2, "Positive": 3}
SCHOOL_MAP     = {"Public": 0, "Private": 1}
GENDER_MAP     = {"Male": 0, "Female": 1}
MOTIVATION_MAP = {"Low": 1, "Medium": 2, "High": 3}


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for col, mapping in [
        ("Teacher_Quality",          QUALITY_MAP),
        ("Parental_Education_Level", EDUCATION_MAP),
        ("Distance_from_Home",       DISTANCE_MAP),
        ("Motivation_Level",         MOTIVATION_MAP),
        ("Parental_Involvement",     QUALITY_MAP),
        ("Access_to_Resources",      QUALITY_MAP),
        ("Family_Income",            QUALITY_MAP),
        ("Peer_Influence",           PEER_MAP),
        ("School_Type",              SCHOOL_MAP),
        ("Gender",                   GENDER_MAP),
    ]:
        if col in d.columns:
            d[col] = d[col].map(mapping)

    for col in ["Extracurricular_Activities", "Internet_Access", "Learning_Disabilities"]:
        if col in d.columns:
            d[col] = d[col].map(YESNO_MAP)

    for col in d.select_dtypes(include=[np.number]).columns:
        d[col] = d[col].fillna(d[col].mean())

    # Derived features
    if {"Hours_Studied", "Attendance"}.issubset(d.columns):
        d["Study_Efficiency"] = d["Hours_Studied"] / (d["Attendance"] + 1)
    if {"Sleep_Hours", "Hours_Studied"}.issubset(d.columns):
        d["Sleep_Study_Ratio"] = d["Sleep_Hours"] / (d["Hours_Studied"] + 1)
    if {"Hours_Studied", "Extracurricular_Activities"}.issubset(d.columns):
        d["Hours_Extracurricular"] = d["Hours_Studied"] * d["Extracurricular_Activities"]

    return d


# ── Model training (cached per session) ──────────────────────────────────────
@st.cache_resource(show_spinner="🤖 Training models on your data — hang tight…")
def train_models(_df_clean: pd.DataFrame):
    TARGET   = "Exam_Score"
    features = [c for c in _df_clean.columns if c != TARGET]
    X        = _df_clean[features].values
    y        = _df_clean[TARGET].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    poly_pipe = Pipeline([
        ("poly",  PolynomialFeatures(degree=2, include_bias=False)),
        ("ridge", Ridge(alpha=10.0)),
    ])

    model_defs = {
        "Linear Regression":     LinearRegression(),
        "Polynomial Regression": poly_pipe,
        "Random Forest":         RandomForestRegressor(
                                     n_estimators=200, min_samples_split=5,
                                     random_state=42),
        "Gradient Boosting":     GradientBoostingRegressor(
                                     n_estimators=200, learning_rate=0.1,
                                     max_depth=3, random_state=42),
    }

    results = {}
    for name, model in model_defs.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            "model":  model,
            "R2":     r2_score(y_test, preds),
            "RMSE":   np.sqrt(mean_squared_error(y_test, preds)),
            "MAE":    mean_absolute_error(y_test, preds),
            "preds":  preds,
            "y_test": y_test,
        }

    return scaler, results, features


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Student Score App")
    st.markdown("---")
    st.markdown("### 📂 Upload dataset")
    uploaded = st.file_uploader(
        "StudentPerformanceFactors.csv",
        type="csv",
        help="Upload the CSV file to begin.",
    )
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Home", "📊 Data Explorer", "🤖 Model Performance", "🔮 Predict Score"],
    )
    st.markdown("---")
    st.caption("Built with Streamlit · scikit-learn")


# ── Load data ─────────────────────────────────────────────────────────────────
df_raw = None
if uploaded is not None:
    try:
        df_raw = pd.read_csv(uploaded)
    except Exception as e:
        st.sidebar.error(f"Could not read file: {e}")


def require_data():
    st.markdown("""
    <div class="upload-box">
        <h2>📂 No data loaded yet</h2>
        <p style="font-size:1.1rem">
            Please upload your <b>StudentPerformanceFactors.csv</b>
            using the sidebar on the left to get started.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ════════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("🎓 Student Exam Score Predictor")

    if df_raw is None:
        st.info("👈 Upload your CSV in the sidebar to begin.")
        st.markdown("""
        ### What this app does
        Upload a student performance dataset and unlock three tools:

        | Page | What you get |
        |---|---|
        | 📊 **Data Explorer** | Distributions, scatter plots, correlation heatmap |
        | 🤖 **Model Performance** | Compare 4 ML models · feature importances · residuals |
        | 🔮 **Predict Score** | Enter any student's details → get an instant predicted exam score |

        ### Expected CSV columns
        `Hours_Studied`, `Attendance`, `Parental_Involvement`, `Access_to_Resources`,
        `Extracurricular_Activities`, `Sleep_Hours`, `Previous_Scores`, `Motivation_Level`,
        `Internet_Access`, `Tutoring_Sessions`, `Family_Income`, `Teacher_Quality`,
        `School_Type`, `Peer_Influence`, `Physical_Activity`, `Learning_Disabilities`,
        `Parental_Education_Level`, `Distance_from_Home`, `Gender`, `Exam_Score`
        """)
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("👥 Students",  f"{len(df_raw):,}")
        c2.metric("📋 Features",  df_raw.shape[1] - 1)
        c3.metric("📈 Avg Score", f"{df_raw['Exam_Score'].mean():.1f}")
        c4.metric("🏆 Max Score", f"{df_raw['Exam_Score'].max()}")
        st.success("✅ Dataset loaded! Navigate with the sidebar.")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Score distribution")
            fig, ax = plt.subplots(figsize=(6, 3))
            sns.histplot(df_raw["Exam_Score"], bins=30, kde=True, ax=ax, color="#4C72B0")
            ax.set_xlabel("Exam Score")
            st.pyplot(fig)
        with col2:
            st.subheader("Missing values")
            missing = df_raw.isnull().sum()
            missing = missing[missing > 0]
            if missing.empty:
                st.success("🎉 No missing values!")
            else:
                fig2, ax2 = plt.subplots(figsize=(6, 3))
                missing.sort_values().plot(kind="barh", ax=ax2, color="#C44E52")
                ax2.set_xlabel("Count")
                st.pyplot(fig2)
                st.caption("Missing values are auto-filled with column means.")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: DATA EXPLORER
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.title("📊 Data Explorer")
    if df_raw is None:
        require_data()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📄 Raw Data", "📈 Distributions", "🔗 Relationships", "🌡️ Correlations"]
    )

    with tab1:
        st.subheader("Sample (first 50 rows)")
        st.dataframe(df_raw.head(50), use_container_width=True)
        st.subheader("Summary statistics")
        st.dataframe(df_raw.describe(), use_container_width=True)

    with tab2:
        col = st.selectbox(
            "Choose a column",
            df_raw.select_dtypes(include=[np.number]).columns.tolist(),
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(df_raw[col], bins=30, kde=True, ax=axes[0], color="#4C72B0")
        axes[0].set_title(f"Distribution of {col}")
        sns.boxplot(y=df_raw[col], ax=axes[1], color="#4C72B0")
        axes[1].set_title(f"Box plot of {col}")
        st.pyplot(fig)

    with tab3:
        num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
        x_col    = st.selectbox("X axis", [c for c in num_cols if c != "Exam_Score"])
        colour_by = st.selectbox(
            "Colour by (optional)",
            ["None"] + df_raw.select_dtypes(include="object").columns.tolist(),
        )
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        if colour_by == "None":
            ax2.scatter(df_raw[x_col], df_raw["Exam_Score"],
                        alpha=0.3, s=12, color="#4C72B0")
        else:
            for val, grp in df_raw.groupby(colour_by):
                ax2.scatter(grp[x_col], grp["Exam_Score"],
                            alpha=0.4, s=12, label=str(val))
            ax2.legend(title=colour_by, bbox_to_anchor=(1.05, 1))
        ax2.set_xlabel(x_col)
        ax2.set_ylabel("Exam Score")
        ax2.set_title(f"{x_col} vs Exam Score")
        st.pyplot(fig2)

    with tab4:
        st.subheader("Correlation heatmap")
        df_proc = preprocess(df_raw)
        fig3, ax3 = plt.subplots(figsize=(14, 11))
        sns.heatmap(
            df_proc.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax3, annot_kws={"size": 7}, vmin=-1, vmax=1,
        )
        st.pyplot(fig3)

        st.subheader("Top features correlated with Exam Score")
        corr_target = (
            df_proc.corr()["Exam_Score"].drop("Exam_Score")
            .abs().sort_values(ascending=False)
        )
        fig4, ax4 = plt.subplots(figsize=(8, 5))
        corr_target.head(12).plot(kind="barh", ax=ax4, color="#4C72B0")
        ax4.set_xlabel("|Correlation|")
        ax4.invert_yaxis()
        st.pyplot(fig4)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")
    if df_raw is None:
        require_data()

    df_clean = preprocess(df_raw)
    scaler, results, features = train_models(df_clean)

    # Metrics table
    st.subheader("Metrics comparison")
    metrics_df = pd.DataFrame(
        {n: {"R²": v["R2"], "RMSE": v["RMSE"], "MAE": v["MAE"]}
         for n, v in results.items()}
    ).T
    best_name = metrics_df["R²"].idxmax()
    st.dataframe(
        metrics_df.style
            .format("{:.4f}")
            .highlight_max(subset=["R²"],        color="#c6efce")
            .highlight_min(subset=["RMSE","MAE"], color="#c6efce"),
        use_container_width=True,
    )
    st.success(f"🏆 Best model: **{best_name}** (R² = {results[best_name]['R2']:.4f})")

    # R² and RMSE charts
    col1, col2 = st.columns(2)
    names = list(results.keys())

    with col1:
        st.subheader("R² by model")
        r2s    = [results[n]["R2"] for n in names]
        colors = ["#2ecc71" if n == best_name else "#4C72B0" for n in names]
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.barh(names, r2s, color=colors)
        ax.set_xlim(0, 1)
        for bar, val in zip(bars, r2s):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)
        st.pyplot(fig)

    with col2:
        st.subheader("RMSE by model")
        rmses     = [results[n]["RMSE"] for n in names]
        best_rmse = names[int(np.argmin(rmses))]
        colors2   = ["#2ecc71" if n == best_rmse else "#DD8452" for n in names]
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.barh(names, rmses, color=colors2)
        ax2.set_xlabel("RMSE (lower is better)")
        st.pyplot(fig2)

    # Actual vs Predicted + Residuals
    st.markdown("---")
    st.subheader("Actual vs Predicted · Residuals")
    chosen = st.selectbox("Select model", names)
    r = results[chosen]

    col3, col4 = st.columns(2)
    with col3:
        fig3, ax3 = plt.subplots(figsize=(5, 5))
        ax3.scatter(r["y_test"], r["preds"], alpha=0.4, s=12, color="#4C72B0")
        lim = [min(r["y_test"].min(), r["preds"].min()) - 1,
               max(r["y_test"].max(), r["preds"].max()) + 1]
        ax3.plot(lim, lim, "k--", linewidth=1, label="Perfect")
        ax3.set_xlabel("Actual")
        ax3.set_ylabel("Predicted")
        ax3.set_title(f"{chosen}")
        ax3.legend()
        st.pyplot(fig3)

    with col4:
        residuals = r["y_test"] - r["preds"]
        fig4, ax4 = plt.subplots(figsize=(5, 5))
        ax4.scatter(r["preds"], residuals, alpha=0.4, s=12, color="#DD8452")
        ax4.axhline(0, color="red", linestyle="--", linewidth=1)
        ax4.set_xlabel("Predicted")
        ax4.set_ylabel("Residuals")
        ax4.set_title("Residual Plot")
        st.pyplot(fig4)

    # Feature importances & linear coefficients
    st.markdown("---")
    fi_col, coef_col = st.columns(2)

    with fi_col:
        rf = results.get("Random Forest", {}).get("model")
        if rf and hasattr(rf, "feature_importances_"):
            st.subheader("Feature importances (Random Forest)")
            imp_df = pd.DataFrame({
                "Feature": features, "Importance": rf.feature_importances_,
            }).sort_values("Importance", ascending=False).head(15)
            fig5, ax5 = plt.subplots(figsize=(6, 6))
            sns.barplot(data=imp_df, x="Importance", y="Feature", ax=ax5, palette="viridis")
            st.pyplot(fig5)

    with coef_col:
        lin = results.get("Linear Regression", {}).get("model")
        if lin and hasattr(lin, "coef_"):
            st.subheader("Coefficients (Linear Regression)")
            coef_df = pd.DataFrame({
                "Feature": features, "Coefficient": lin.coef_,
            }).sort_values("Coefficient", key=np.abs, ascending=False).head(15)
            fig6, ax6 = plt.subplots(figsize=(6, 6))
            colors_c = ["#C44E52" if c < 0 else "#4C72B0" for c in coef_df["Coefficient"]]
            ax6.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors_c)
            ax6.axvline(0, color="black", linewidth=0.8)
            ax6.set_title("Top 15 Coefficients")
            st.pyplot(fig6)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT SCORE
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Score":
    st.title("🔮 Predict a Student's Exam Score")
    if df_raw is None:
        require_data()

    df_clean = preprocess(df_raw)
    scaler, results, features = train_models(df_clean)

    st.markdown("Fill in the student's details, then click **Predict**.")
    st.markdown("---")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**📚 Academic**")
            hours_studied = st.slider("Hours Studied / week", 1, 44, 20)
            attendance    = st.slider("Attendance (%)", 60, 100, 85)
            prev_scores   = st.slider("Previous Scores", 40, 100, 75)
            tutoring      = st.slider("Tutoring Sessions / month", 0, 8, 1)
            sleep_hours   = st.slider("Sleep Hours / night", 4, 10, 7)
            physical_act  = st.slider("Physical Activity (days/week)", 0, 6, 3)

        with c2:
            st.markdown("**🏠 Background**")
            parental_inv  = st.selectbox("Parental Involvement",  ["Low", "Medium", "High"])
            parental_edu  = st.selectbox("Parental Education", ["High School", "College", "Postgraduate"])
            family_income = st.selectbox("Family Income",          ["Low", "Medium", "High"])
            access_res    = st.selectbox("Access to Resources",    ["Low", "Medium", "High"])
            internet      = st.selectbox("Internet Access",        ["No", "Yes"])
            distance      = st.selectbox("Distance from Home",     ["Near", "Moderate", "Far"])
            gender        = st.selectbox("Gender",                  ["Male", "Female"])

        with c3:
            st.markdown("**🏫 School & Motivation**")
            school_type    = st.selectbox("School Type",        ["Public", "Private"])
            teacher_qual   = st.selectbox("Teacher Quality",    ["Low", "Medium", "High"])
            peer_influence = st.selectbox("Peer Influence",     ["Negative", "Neutral", "Positive"])
            motivation     = st.selectbox("Motivation Level",   ["Low", "Medium", "High"])
            extracurricular= st.selectbox("Extracurricular",    ["No", "Yes"])
            learning_dis   = st.selectbox("Learning Disabilities", ["No", "Yes"])
            st.markdown("**🤖 Model**")
            chosen_model   = st.selectbox("Model to use", list(results.keys()))

        submitted = st.form_submit_button("🔮 Predict Score", use_container_width=True)

    if submitted:
        ext_val = YESNO_MAP[extracurricular]
        input_dict = {
            "Hours_Studied":              hours_studied,
            "Attendance":                 attendance,
            "Parental_Involvement":       QUALITY_MAP[parental_inv],
            "Access_to_Resources":        QUALITY_MAP[access_res],
            "Extracurricular_Activities": ext_val,
            "Sleep_Hours":                sleep_hours,
            "Previous_Scores":            prev_scores,
            "Motivation_Level":           MOTIVATION_MAP[motivation],
            "Internet_Access":            YESNO_MAP[internet],
            "Tutoring_Sessions":          tutoring,
            "Family_Income":              QUALITY_MAP[family_income],
            "Teacher_Quality":            QUALITY_MAP[teacher_qual],
            "School_Type":                SCHOOL_MAP[school_type],
            "Peer_Influence":             PEER_MAP[peer_influence],
            "Physical_Activity":          physical_act,
            "Learning_Disabilities":      YESNO_MAP[learning_dis],
            "Parental_Education_Level":   EDUCATION_MAP[parental_edu],
            "Distance_from_Home":         DISTANCE_MAP[distance],
            "Gender":                     GENDER_MAP[gender],
            "Study_Efficiency":           hours_studied / (attendance + 1),
            "Sleep_Study_Ratio":          sleep_hours   / (hours_studied + 1),
            "Hours_Extracurricular":      hours_studied * ext_val,
        }

        input_df     = pd.DataFrame([input_dict])[features]
        input_scaled = scaler.transform(input_df)
        score        = float(np.clip(
            results[chosen_model]["model"].predict(input_scaled)[0], 0, 100
        ))

        st.markdown("---")
        st.subheader("📊 Result")
        res1, res2 = st.columns([1, 2])

        with res1:
            st.metric(f"Predicted Score ({chosen_model})", f"{score:.1f} / 100")
            if score >= 80:
                st.success("🟢 Excellent performance predicted!")
            elif score >= 65:
                st.info("🟡 Good performance predicted.")
            elif score >= 50:
                st.warning("🟠 Average — room for improvement.")
            else:
                st.error("🔴 Below average — consider extra support.")
            st.caption(f"Model R²: **{results[chosen_model]['R2']:.4f}**")

        with res2:
            bar_color = (
                "#2ecc71" if score >= 80 else
                "#f1c40f" if score >= 65 else
                "#e67e22" if score >= 50 else "#e74c3c"
            )
            fig, ax = plt.subplots(figsize=(7, 1.8))
            ax.barh([""], [100],  color="#E8E8E8", height=0.5)
            ax.barh([""], [score], color=bar_color, height=0.5)
            ax.axvline(score, color="#2c3e50", linewidth=2, linestyle="--")
            ax.text(score + 1, 0, f"{score:.1f}", va="center",
                    fontweight="bold", fontsize=13)
            ax.set_xlim(0, 105)
            ax.set_xlabel("Exam Score (0–100)")
            for spine in ["top", "right", "left"]:
                ax.spines[spine].set_visible(False)
            st.pyplot(fig)

        with st.expander("📋 View input summary"):
            summary = pd.DataFrame([{
                "Hours Studied":         hours_studied,
                "Attendance (%)":        attendance,
                "Previous Scores":       prev_scores,
                "Tutoring Sessions":     tutoring,
                "Sleep Hours":           sleep_hours,
                "Physical Activity":     physical_act,
                "Parental Involvement":  parental_inv,
                "Parental Education":    parental_edu,
                "Family Income":         family_income,
                "Access to Resources":   access_res,
                "Internet Access":       internet,
                "Distance from Home":    distance,
                "Gender":                gender,
                "School Type":           school_type,
                "Teacher Quality":       teacher_qual,
                "Peer Influence":        peer_influence,
                "Motivation Level":      motivation,
                "Extracurricular":       extracurricular,
                "Learning Disabilities": learning_dis,
            }]).T.rename(columns={0: "Value"})
            st.dataframe(summary, use_container_width=True)