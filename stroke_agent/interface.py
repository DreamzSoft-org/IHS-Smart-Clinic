def render_stroke_agent():
    import streamlit as st
    import pandas as pd
    import joblib
    import plotly.graph_objects as go
    from datetime import datetime
    from pathlib import Path

    from stroke_agent.utils.database import (
        create_database,
        save_prediction,
        get_history
    )

    from stroke_agent.utils.pdf_report import generate_pdf


    # ==========================
    # PAGE CONFIG
    # ==========================



    create_database()


    # ==========================
    # OCEAN BLUE THEME
    # ==========================

    st.markdown("""
    <style>

    /* =========================
       STROKEGUARD AI THEME
       Sea Green + Sage + Beige Glass
    ========================= */


    /* Main background */
    .stApp {
        background: linear-gradient(
            135deg,
            #9ADBC8 0%,
            #B7E4C7 35%,
            #DDE5B6 70%,
            #F1E8C8 100%
        );
    }


    /* Content spacing */
    .block-container {
        padding-top: 2rem;
    }


    /* Rounded sections */
    div[data-testid="stVerticalBlock"] {
        border-radius: 25px;
    }


    /* Glass cards */
    div[data-testid="stMetric"],
    div[data-testid="stExpander"],
    .stAlert {

        background: rgba(255,255,255,0.65);
        border-radius: 25px;
        border: 1px solid rgba(255,255,255,0.5);
        box-shadow: 0 10px 30px rgba(0,0,0,0.08);

    }


    /* Headings */
    h1, h2, h3 {
        color: #006D5B;
        font-weight: 800;
    }


    /* Text */
    p, label, span {
        color: #334E48;
    }


    /* Inputs */
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] {

        background-color: rgba(255,255,255,0.85);
        border-radius: 12px;

    }


    /* Buttons */
    .stButton > button {

        background: linear-gradient(
            135deg,
            #52B788,
            #74C69D
        );

        color: white;
        border-radius: 15px;
        border: none;
        font-weight: 700;

    }


    .stButton > button:hover {

        background: linear-gradient(
            135deg,
            #40916C,
            #52B788
        );

    }


    /* Sidebar */
    section[data-testid="stSidebar"] {

        background: #D8F3DC;

    }


    /* Focus glow */
    input:focus,
    textarea:focus,
    div[data-baseweb="select"]:focus-within {

        border-color: #52B788 !important;
        box-shadow: 0 0 0 1px #52B788 !important;

    }


    /* Dropdown */
    div[data-baseweb="popover"] {

        background-color: #F1FAEE;

    }

    
/* Embedded Brain Stroke Diagnosis readability and layout */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: linear-gradient(
        135deg,
        #B7E4C7 0%,
        #BDE8D2 48%,
        #C9F1F5 100%
    ) !important;
}
.block-container {
    max-width: 100% !important;
    padding: 1.25rem 1.5rem 2.5rem !important;
}
.hero-container {
    background: rgba(255,255,255,0.58) !important;
    border: 1px solid rgba(255,255,255,0.55) !important;
    border-radius: 18px !important;
    padding: 28px 32px !important;
    box-shadow: 0 10px 30px rgba(0,0,0,0.08) !important;
}
.hero-title { color: #006D78 !important; }
.hero-title .stroke { color: #006D78 !important; }
.hero-title .guard { color: #E0569A !important; }
.hero-subtitle { color: #334E48 !important; }
.hero-tagline { color: #087F68 !important; }
.section-title {
    color: #172033 !important;
    font-size: 1.22rem !important;
    line-height: 1.4 !important;
    font-weight: 800 !important;
    margin: 0 0 .7rem 0 !important;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.58) !important;
    border: 1px solid rgba(255,255,255,0.50) !important;
    border-radius: 16px !important;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05) !important;
}
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
.stTextInput label, .stNumberInput label, .stSelectbox label,
div[data-baseweb="select"] *, div[data-baseweb="input"] input,
input, textarea {
    color: #172033 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #172033 !important;
}
div[data-baseweb="input"], div[data-baseweb="select"] > div {
    background: rgba(245,246,250,0.94) !important;
    border-color: rgba(213,221,232,0.85) !important;
}
div[data-baseweb="input"] input::placeholder {
    color: #8a96a8 !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #8a96a8 !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] span, [data-testid="stAlert"] div,
[data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] * {
    color: #17365d !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #17365d !important;
}
.stButton > button {
    min-height: 3rem !important;
    background: linear-gradient(135deg, #52B788, #74C69D) !important;
    color: #ffffff !important;
    border-radius: 9px !important;
    font-weight: 800 !important;
}
.stButton > button p, .stButton > button span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
</style>
    """, unsafe_allow_html=True)


    # ==========================
    # HERO HEADER
    # ==========================

    st.markdown("""
    <style>

    .hero-container{
        background: rgba(255,255,255,0.55);
        border-radius: 30px;
        padding: 35px;
        margin-bottom: 30px;
    }

    .hero-title{
        font-size: 3rem;
        font-weight: 800;
    }

    .stroke{
        color:#006D5B;
    }

    .guard{
        color:#E0569A;
    }

    .hero-subtitle{
        font-size:1.2rem;
        color:#334E48;
        margin-top:10px;
    }

    .hero-tagline{
        margin-top:20px;
        font-weight:600;
        color:#006D5B;
    }

    </style>
    """, unsafe_allow_html=True)

    # Mobile / small-tablet layout for the embedded stroke screen.
    st.markdown("""
    <style>
    @media (max-width: 768px) {
        .block-container {
            padding: 0.85rem 0.75rem 2rem !important;
        }

        div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            row-gap: 0.75rem !important;
        }

        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
            max-width: 100% !important;
        }

        .hero-container {
            padding: 18px 16px !important;
            border-radius: 20px !important;
            margin-bottom: 18px !important;
        }

        .hero-title {
            font-size: 1.65rem !important;
            line-height: 1.2 !important;
        }

        .hero-subtitle {
            font-size: 0.95rem !important;
            margin-top: 6px !important;
        }

        .hero-tagline {
            margin-top: 10px !important;
        }

        div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            flex: 0 0 auto !important;
            white-space: nowrap !important;
        }

        div.stButton > button {
            width: 100% !important;
            min-height: 46px;
        }

        div[data-testid="stMetricValue"] {
            font-size: 1.4rem !important;
        }

        div[data-testid="stMarkdownContainer"] div[style*="grid-template-columns"] {
            grid-template-columns: 1fr !important;
            gap: 8px !important;
        }
    }

    @media (max-width: 480px) {
        .block-container {
            padding: 0.7rem 0.6rem 1.5rem !important;
        }

        .hero-title {
            font-size: 1.4rem !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero-container">

    <div class="hero-title">
    🧠 <span class="stroke">Brain Stroke</span><span class="guard"> Diagnosis</span>
    </div>

    <div class="hero-subtitle">
    AI-powered Stroke Risk Prediction & Medical Assistance
    </div>

    <div class="hero-tagline">
    Predict • Analyze • Understand • Prevent
    </div>

    </div>
    """, unsafe_allow_html=True)
    # ==========================
    # LOAD MODEL
    # ==========================

    @st.cache_resource(show_spinner=False)
    def _load_stroke_model():
        model_path = Path(__file__).resolve().parent / "stroke_model.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"stroke_model.pkl not found at {model_path}")

        # The model may have been pickled with a different scikit-learn version
        # (common on Streamlit Cloud after Python/package upgrades). Try a normal
        # load first; if that fails, rebuild a compatible model from the bundled
        # dataset so the page still works.
        try:
            return joblib.load(str(model_path))
        except Exception:
            pass

        # Compatibility fallback: retrain a small RandomForest on the bundled
        # stroke dataset (no SMOTE dependency required).
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import LabelEncoder

        data_dir = Path(__file__).resolve().parent / "data"
        candidates = [
            data_dir / "healthcare-dataset-stroke-data.csv",
            data_dir / "stroke.csv",
            data_dir / "stroke.csv" / "healthcare-dataset-stroke-data.csv",
        ]
        csv_path = next((p for p in candidates if p.is_file()), None)
        if csv_path is None:
            for found in data_dir.rglob("*.csv"):
                csv_path = found
                break
        if csv_path is None:
            raise FileNotFoundError(
                "Stroke model could not be loaded and no bundled stroke CSV was found for fallback training."
            )

        df = pd.read_csv(csv_path)
        if "bmi" in df.columns:
            df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
            df["bmi"] = df["bmi"].fillna(df["bmi"].median())
        for col in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
            if col in df.columns:
                df[col] = LabelEncoder().fit_transform(df[col].astype(str))
        if "id" in df.columns:
            df = df.drop(columns=["id"])
        if "stroke" not in df.columns:
            raise ValueError("Bundled stroke dataset is missing the 'stroke' column.")

        X = df.drop(columns=["stroke"])
        y = df["stroke"]
        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
        )
        model.fit(X, y)
        try:
            joblib.dump(model, str(model_path))
        except Exception:
            # read-only deploy fs is fine; keep the in-memory model
            pass
        return model

    try:
        model = _load_stroke_model()
    except Exception as e:
        st.error("Brain Stroke model could not be loaded.")
        st.caption(
            "This usually happens when the saved model was created with a different scikit-learn version. "
            "The app tried to rebuild it automatically, but could not complete that step."
        )
        st.code(str(e))
        st.stop()

    # ==========================
    # HELPER FUNCTIONS
    # ==========================

    def calculate_bmi(weight, height):

        if height == 0:
            return 0

        height = height / 100

        return round(
            weight / (height * height),
            2
        )


    def get_risk_level(probability):

        if probability < 0.30:
            return "LOW RISK"

        elif probability < 0.60:
            return "MODERATE RISK"

        else:
            return "HIGH RISK"


    def get_recommendations(probability):

        if probability >= 0.60:

            return [

                "Consult a healthcare professional",

                "Monitor blood pressure regularly",

                "Follow a heart-healthy diet",

                "Avoid smoking",

                "Exercise consistently"

            ]

        elif probability >= 0.30:

            return [

                "Improve daily lifestyle habits",

                "Reduce processed foods",

                "Maintain a healthy weight",

                "Schedule regular health checkups"

            ]

        else:

            return [

                "Continue healthy habits",

                "Stay physically active",

                "Maintain balanced nutrition"

            ]


    # Bind patient identity to the authenticated SMART CDSS account.
    current_user = st.session_state.get("current_user", {}) or {}
    logged_name = str(current_user.get("full_name") or current_user.get("username") or "Logged-in user").strip()
    try:
        logged_age = int(float(current_user.get("age") or 0))
    except (TypeError, ValueError):
        logged_age = 0

    if logged_age <= 0:
        raw_dob = str(current_user.get("date_of_birth") or "").strip()
        if raw_dob:
            for dob_format in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y"):
                try:
                    dob = datetime.strptime(raw_dob, dob_format).date()
                    today = datetime.now().date()
                    logged_age = today.year - dob.year - (
                        (today.month, today.day) < (dob.month, dob.day)
                    )
                    break
                except ValueError:
                    continue

    # Keep the model's existing valid numeric fallback only for profiles where
    # neither age nor date of birth has been saved yet.
    logged_age = max(1, min(120, logged_age if logged_age > 0 else 45))
    logged_gender = str(current_user.get("gender") or "Male").strip()
    if logged_gender not in ["Male", "Female"]:
        logged_gender = "Male"

    # ==========================
    # PATIENT INFORMATION
    # ==========================

    with st.container(border=True):
        st.markdown(
            """
            <div class="section-title">
            👤 Patient Information
            </div>
            """,
            unsafe_allow_html=True
        )

        row1 = st.columns(5)
        with row1[0]:
            patient_name = st.text_input(
                "Patient Name", value=logged_name, disabled=True,
                help="Linked to the currently logged-in account."
            )
        with row1[1]:
            age = st.number_input(
                "Age", min_value=1, max_value=120, value=logged_age, disabled=True
            )
        with row1[2]:
            gender_options = ["Male", "Female"]
            gender = st.selectbox(
                "Gender", gender_options,
                index=gender_options.index(logged_gender), disabled=True
            )
        with row1[3]:
            hypertension = st.selectbox("Hypertension", ["No", "Yes"])
        with row1[4]:
            work_type = st.selectbox(
                "Work Type",
                ["Private", "Self-employed", "Government Job", "Children", "Never Worked"]
            )

        row2 = st.columns(5)
        with row2[0]:
            heart_disease = st.selectbox("Heart Disease", ["No", "Yes"])
        with row2[1]:
            ever_married = st.selectbox("Ever Married", ["No", "Yes"])
        with row2[2]:
            residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
        with row2[3]:
            smoking_status = st.selectbox(
                "Smoking Status",
                ["never smoked", "formerly smoked", "smokes"]
            )

    # ==========================
    # HEALTH METRICS
    # ==========================

    with st.container(border=True):
        st.markdown(
            """
            <div class="section-title">
            📈 Health Metrics
            </div>
            """,
            unsafe_allow_html=True
        )

        m1, m2, m3, m4 = st.columns(4)

        with m1:
            avg_glucose = st.number_input(
                "Average Glucose Level",
                min_value=50.0,
                max_value=300.0,
                value=100.0
            )

        with m3:
            weight = st.number_input(
                "Weight (KG)",
                min_value=20.0,
                max_value=250.0,
                value=70.0
            )

        with m4:
            height = st.number_input(
                "Height (CM)",
                min_value=50.0,
                max_value=250.0,
                value=170.0
            )

        bmi = calculate_bmi(weight, height)

        with m2:
            st.metric("BMI (Calculated)", f"{bmi:.2f}")

        if bmi < 18.5:
            bmi_status = "Underweight"
        elif bmi < 25:
            bmi_status = "Normal"
        elif bmi < 30:
            bmi_status = "Overweight"
        else:
            bmi_status = "Obese"

        st.info(
            f"ℹ️ Calculated BMI: {bmi:.2f}\n\n"
            f"Your BMI is in the **{bmi_status}** range."
        )

    # ==========================
    # STROKE RISK ANALYSIS
    # ==========================

    st.markdown(
        """
        <div class="section-title">
        🧠 Stroke Risk Assessment
        </div>
        """,
        unsafe_allow_html=True
    )


    if st.button(
        "🚀 Analyze Stroke Risk",
        use_container_width=True
    ):
        try:
            from app_patient_diagnostics_fixed import (
                current_user_is_admin, current_user_is_doctor,
                logged_in_patient_identity, service_access_allowed, record_service_usage,
            )
            if current_user_is_doctor() and not current_user_is_admin():
                _identity = logged_in_patient_identity()
                _ok, _msg, _sub = service_access_allowed(str(_identity.get("user_id","")), "brain_stroke")
                if not _ok:
                    st.error(_msg)
                    st.stop()
                record_service_usage(str(_identity.get("user_id","")), "brain_stroke")
        except Exception:
            # Standalone stroke app mode has no parent billing context.
            pass


        # --------------------------
        # ENCODE VALUES
        # --------------------------

        gender_value = (
            1 if gender == "Male"
            else 0
        )


        hypertension_value = (
            1 if hypertension == "Yes"
            else 0
        )


        heart_value = (
            1 if heart_disease == "Yes"
            else 0
        )


        married_value = (
            1 if ever_married == "Yes"
            else 0
        )


        work_mapping = {

            "Government Job": 0,

            "Children": 1,

            "Private": 2,

            "Self-employed": 3,

            "Never Worked": 4

        }


        smoking_mapping = {

            "never smoked": 0,

            "formerly smoked": 1,

            "smokes": 2

        }


        work_value = work_mapping[work_type]

        smoking_value = smoking_mapping[smoking_status]

        residence_value = (
            1 if residence_type == "Urban"
            else 0
        )


        # --------------------------
        # CREATE MODEL INPUT
        # --------------------------

        input_data = pd.DataFrame(

            [[

                gender_value,

                age,

                hypertension_value,

                heart_value,

                married_value,

                work_value,

                residence_value,

                avg_glucose,

                bmi,

                smoking_value

            ]],

            columns=[

                "gender",

                "age",

                "hypertension",

                "heart_disease",

                "ever_married",

                "work_type",

                "Residence_type",

                "avg_glucose_level",

                "bmi",

                "smoking_status"

            ]

        )


        # --------------------------
        # MODEL PREDICTION
        # --------------------------

        prediction = model.predict(
            input_data
        )[0]


        probability = model.predict_proba(
            input_data
        )[0][1]


        risk_level = get_risk_level(
            probability
        )


        st.divider()


        # --------------------------
        # RESULT MESSAGE
        # --------------------------

        if prediction == 1:

            st.error(
                "⚠️ Higher Stroke Risk Detected"
            )

        else:

            st.success(
                "✅ Lower Stroke Risk Detected"
            )


        # --------------------------
        # METRICS
        # --------------------------

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "BMI",
            bmi
        )

        col2.metric(
            "Risk Probability",
            f"{probability*100:.2f}%"
        )

        col3.metric(
            "Risk Level",
            risk_level
        )


        # --------------------------
        # RISK METER
        # --------------------------

        st.subheader(
            "📊 Risk Meter"
        )

        gauge = go.Figure(

            go.Indicator(

                mode="gauge+number",

                value=probability * 100,

                title={

                    "text":
                    "Stroke Risk %"

                },

                gauge={

                    "axis": {

                        "range": [0, 100]

                    }

                }

            )

        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )


        # --------------------------
        # RECOMMENDATIONS
        # --------------------------

        st.subheader(
            "💡 Health Recommendations"
        )

        for item in get_recommendations(
            probability
        ):

            st.write(
                "✔️ " + item
            )


        # --------------------------
        # SAVE RESULT TEMPORARILY
        # --------------------------

        st.session_state["latest_result"] = {

            "name": patient_name,

            "age": age,

            "glucose": avg_glucose,

            "bmi": bmi,

            "probability": probability,

            "risk": risk_level

        }
        # ==========================
    # SAVE PATIENT RECORD
    # ==========================

    if "latest_result" in st.session_state:


        st.divider()


        st.markdown(
            """
            <div class="section-title">
            💾 Save Patient Record
            </div>
            """,
            unsafe_allow_html=True
        )


        if st.button(
            "Save Record"
        ):


            data = st.session_state["latest_result"]


            save_prediction(

                data["age"],

                data["glucose"],

                data["bmi"],

                data["risk"]

            )


            st.success(
                "Patient record saved successfully."
            )


    # ==========================
    # MEDICAL ASSISTANT
    # ==========================

    st.divider()

    st.markdown(
        """
        <div class="section-title">
        🤖 Medical Assistant
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "Ask questions about stroke symptoms, prevention, recovery, or risk factors."
    )


    user_question = st.text_input(
        "Ask a health question"
    )


    if st.button("Get Answer"):

        if user_question.strip():

            try:

                from stroke_agent.rag_mcp import ask_medical_agent

                st.info("🔄 Connecting to Medical AI...")


                with st.spinner("🧠 Generating response..."):

                    response = ask_medical_agent(user_question)


                st.success("✅ Answer Generated")


                if response:

                    st.write(response)

                else:

                    st.warning(
                        "AI returned an empty response."
                    )


            except ImportError:

                st.error(
                    "❌ Cannot find ask_medical_agent in rag_mcp.py"
                )


            except Exception as e:

                st.error(
                    "❌ Medical Assistant Error"
                )

                st.code(
                    str(e)
                )


        else:

            st.warning(
                "Please enter a question first."
            )
    # ==========================
    # ANALYTICS DASHBOARD
    # ==========================

    st.divider()

    st.markdown(
        """
        <div class="section-title">
        📊 Analytics Dashboard
        </div>
        """,
        unsafe_allow_html=True
    )


    records = get_history()


    if len(records) > 0:


        analytics_df = pd.DataFrame(

            records,

            columns=[

                "Age",

                "Glucose",

                "BMI",

                "Risk"

            ]

        )


        col1, col2, col3 = st.columns(3)


        col1.metric(
            "Total Records",
            len(analytics_df)
        )


        high_risk = len(

            analytics_df[
                analytics_df["Risk"]
                ==
                "HIGH RISK"
            ]

        )


        col2.metric(
            "High Risk Cases",
            high_risk
        )


        col3.metric(
            "Average Age",
            round(
                analytics_df["Age"].mean(),
                1
            )
        )


        st.subheader(
            "Risk Distribution"
        )


        st.bar_chart(
            analytics_df["Risk"].value_counts()
        )


    else:


        st.info(
            "Analytics will appear after saving patient records."
        )


    # ==========================
    # PDF REPORT
    # ==========================

    st.divider()

    st.markdown(
        """
        <div class="section-title">
        📄 Download Medical Report
        </div>
        """,
        unsafe_allow_html=True
    )


    if "latest_result" in st.session_state:


        if st.button(
            "Generate PDF Report"
        ):


            report_data = st.session_state["latest_result"]


            try:


                pdf_file = generate_pdf(
                    report_data
                )


                with open(
                    pdf_file,
                    "rb"
                ) as file:


                    st.download_button(

                        label="⬇️ Download PDF",

                        data=file,

                        file_name="Brain_Stroke_Diagnosis_Report.pdf",

                        mime="application/pdf"

                    )


            except Exception as e:


                st.warning(
                    "PDF report generation unavailable."
                )

                st.write(e)


    # ==========================
    # ABOUT PROJECT
    # ==========================

    st.divider()

    st.markdown(
        """
        <div class="section-title">
        ℹ️ About Brain Stroke Diagnosis
        </div>
        """,
        unsafe_allow_html=True
    )


    st.write(
    """
    Brain Stroke Diagnosis is a healthcare application designed to help users understand potential stroke risk factors through predictive analysis.

    ### Features

    ✔ Stroke risk assessment

    ✔ Risk probability estimation

    ✔ Health recommendations

    ✔ Medical question assistant

    ✔ Prediction history tracking

    ✔ Analytics dashboard

    ✔ PDF report generation

    ### Important Notice

    This tool is intended for educational and informational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment.
    """
    )


    # ==========================
    # FOOTER
    # ==========================

    st.divider()

    st.markdown(
    """
    <center>

    <b>Brain Stroke Diagnosis</b>

    <br>

    Early Detection Saves Lives

    </center>
    """,
    unsafe_allow_html=True
    )
