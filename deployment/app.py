"""
Visit with Us - Wellness Tourism Package purchase predictor.

Loads the trained pipeline committed to the repository and scores either a
single customer entered in the form or a batch uploaded as CSV.

The saved artifact is expected to be a full scikit-learn Pipeline
(preprocessing + classifier), so this app does not need to know which
algorithm won the comparison.
"""

import os

import joblib
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="Wellness Package Predictor",
    page_icon="🧭",
    layout="wide",
)

# Searched in order; first hit wins. Keeps the app working whether the model
# sits at the repo root or in a model/ subfolder.
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    os.path.join(HERE, "best_model.joblib"),
    os.path.join(HERE, "model.joblib"),
    os.path.join(HERE, "..", "model", "best_model.joblib"),
    os.path.join(HERE, "..", "best_model.joblib"),
    "best_model.joblib",
    "model/best_model.joblib",
]

# Column order the pipeline was fitted on. Must match the training script.
NUMERIC_FEATURES = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome",
]
CATEGORICAL_FEATURES = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "MaritalStatus",
    "Designation",
]
FEATURE_ORDER = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """Return (model, path) for the first artifact found, or (None, None)."""
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            return joblib.load(path), os.path.normpath(path)
    return None, None


model, model_path = load_model()

if model is None:
    st.title("Wellness Package Predictor")
    st.error(
        "No model file found. Commit the trained pipeline as "
        "`best_model.joblib` next to this app, then reboot the Streamlit app."
    )
    st.caption("Paths checked: " + ", ".join(os.path.normpath(p) for p in MODEL_CANDIDATES))
    st.stop()

if not hasattr(model, "predict_proba"):
    st.error(
        f"The artifact at {model_path} has no `predict_proba` method. "
        "Save the fitted Pipeline, not the ColumnTransformer or a raw booster."
    )
    st.stop()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help=(
            "Probability above which a customer is flagged as a target. "
            "Only about 19% of customers buy, so lowering this catches more "
            "buyers at the cost of more wasted calls."
        ),
    )
    st.divider()
    st.caption("Model loaded from")
    st.code(model_path, language=None)
    algorithm = type(model[-1]).__name__ if hasattr(model, "__getitem__") else type(model).__name__
    st.caption(f"Estimator: {algorithm}")


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.title("Wellness Tourism Package predictor")
st.write(
    "Score a customer before the sales team calls them. "
    "The model returns the probability that they will buy the Wellness package."
)

single_tab, batch_tab = st.tabs(["Score one customer", "Score a CSV"])


# --------------------------------------------------------------------------
# Single customer
# --------------------------------------------------------------------------

with single_tab:
    with st.form("customer_form"):
        st.subheader("Customer profile")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age", min_value=18, max_value=61, value=36, step=1)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital_status = st.selectbox(
                "Marital status", ["Married", "Divorced", "Single", "Unmarried"]
            )
            occupation = st.selectbox(
                "Occupation",
                ["Salaried", "Small Business", "Large Business", "Free Lancer"],
            )

        with c2:
            designation = st.selectbox(
                "Designation",
                ["Executive", "Manager", "Senior Manager", "AVP", "VP"],
            )
            monthly_income = st.number_input(
                "Monthly income", min_value=1000, max_value=100000, value=22000, step=500
            )
            city_tier = st.selectbox("City tier", [1, 2, 3], index=0)
            passport = st.radio("Holds a passport", ["Yes", "No"], horizontal=True)

        with c3:
            own_car = st.radio("Owns a car", ["Yes", "No"], horizontal=True)
            number_of_trips = st.number_input(
                "Trips per year", min_value=1, max_value=22, value=3, step=1
            )
            persons_visiting = st.number_input(
                "People travelling", min_value=1, max_value=5, value=3, step=1
            )
            children_visiting = st.number_input(
                "Children under 5 travelling", min_value=0, max_value=3, value=1, step=1
            )

        st.subheader("Sales interaction")
        c4, c5, c6 = st.columns(3)

        with c4:
            type_of_contact = st.selectbox(
                "Contact type", ["Self Enquiry", "Company Invited"]
            )
            preferred_property_star = st.selectbox("Preferred hotel rating", [3, 4, 5])

        with c5:
            duration_of_pitch = st.number_input(
                "Pitch duration (minutes)", min_value=5, max_value=127, value=14, step=1
            )
            number_of_followups = st.number_input(
                "Follow-ups", min_value=1, max_value=6, value=4, step=1
            )

        with c6:
            pitch_satisfaction = st.select_slider(
                "Pitch satisfaction score", options=[1, 2, 3, 4, 5], value=3
            )

        submitted = st.form_submit_button("Predict purchase", type="primary")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "Age": age,
                    "CityTier": city_tier,
                    "DurationOfPitch": duration_of_pitch,
                    "NumberOfPersonVisiting": persons_visiting,
                    "NumberOfFollowups": number_of_followups,
                    "PreferredPropertyStar": preferred_property_star,
                    "NumberOfTrips": number_of_trips,
                    "Passport": 1 if passport == "Yes" else 0,
                    "PitchSatisfactionScore": pitch_satisfaction,
                    "OwnCar": 1 if own_car == "Yes" else 0,
                    "NumberOfChildrenVisiting": children_visiting,
                    "MonthlyIncome": monthly_income,
                    "TypeofContact": type_of_contact,
                    "Occupation": occupation,
                    "Gender": gender,
                    "MaritalStatus": marital_status,
                    "Designation": designation,
                }
            ]
        )[FEATURE_ORDER]

        try:
            probability = float(model.predict_proba(input_df)[0, 1])
        except Exception as error:  # noqa: BLE001 - surfaced to the user
            st.error(f"Prediction failed: {error}")
            st.stop()

        will_buy = probability >= threshold

        st.divider()
        result_col, detail_col = st.columns([1, 2])

        with result_col:
            st.metric("Purchase probability", f"{probability:.1%}")
            if will_buy:
                st.success("Target this customer")
            else:
                st.warning("Deprioritise this customer")

        with detail_col:
            st.progress(min(probability, 1.0))
            st.caption(
                f"Threshold is {threshold:.0%}. "
                f"Baseline purchase rate in the training data is 19%."
            )

        with st.expander("Model input"):
            st.dataframe(input_df.T.rename(columns={0: "Value"}), use_container_width=True)


# --------------------------------------------------------------------------
# Batch scoring
# --------------------------------------------------------------------------

with batch_tab:
    st.write(
        "Upload a CSV with one row per customer. It needs these columns: "
        + ", ".join(f"`{c}`" for c in FEATURE_ORDER)
        + "."
    )
    uploaded = st.file_uploader("Choose a CSV", type="csv")

    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURE_ORDER if c not in batch_df.columns]

        if missing:
            st.error("The file is missing these columns: " + ", ".join(missing))
        else:
            try:
                scores = model.predict_proba(batch_df[FEATURE_ORDER])[:, 1]
            except Exception as error:  # noqa: BLE001 - surfaced to the user
                st.error(f"Scoring failed: {error}")
                st.stop()

            results = batch_df.copy()
            results["PurchaseProbability"] = scores.round(4)
            results["Prediction"] = (scores >= threshold).astype(int)
            results = results.sort_values("PurchaseProbability", ascending=False)

            flagged = int(results["Prediction"].sum())
            st.success(
                f"Scored {len(results):,} customers. "
                f"{flagged:,} are above the {threshold:.0%} threshold."
            )
            st.dataframe(results.head(100), use_container_width=True)
            st.download_button(
                "Download scored customers",
                results.to_csv(index=False).encode("utf-8"),
                file_name="scored_customers.csv",
                mime="text/csv",
            )
