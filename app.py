import streamlit as st
import pandas as pd
import joblib

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Performance Advisor",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Student Performance Advisor")
st.caption(
    "An educational support tool that estimates student performance "
    "and provides recommendations based on the entered information."
)

# ============================================================
# 2. LOAD MODELS
# ============================================================

@st.cache_resource
def load_models():
    return joblib.load("saved_models/student_performance_models.pkl")


try:
    models = load_models()
    early_model = models["early_model"]
    grade_model = models["grade_model"]
except Exception as error:
    st.error(
        "The trained models could not be loaded. Check that "
        "'saved_models/student_performance_models.pkl' exists "
        "inside your project folder."
    )
    st.exception(error)
    st.stop()

# ============================================================
# 3. KNOWLEDGE BASE
# ============================================================

knowledge_base = {
    "Low": {
        "main_advice": (
            "The model estimates that the student may need additional "
            "academic support. This is an estimate, not a confirmed result."
        ),
        "recommendations": [
            "Create a realistic daily study timetable.",
            "Ask teachers for help with difficult topics.",
            "Practice exercises regularly.",
            "Review progress with a teacher or guardian each week.",
        ],
    },
    "Average": {
        "main_advice": (
            "The model estimates that the student is currently in the "
            "Average performance category and may benefit from consistent improvement."
        ),
        "recommendations": [
            "Maintain a consistent study schedule.",
            "Identify and practise topics that need improvement.",
            "Set achievable weekly learning goals.",
            "Review previous lessons regularly.",
        ],
    },
    "Good": {
        "main_advice": (
            "The model estimates that the student is in the Good performance "
            "category. Maintaining positive learning habits is recommended."
        ),
        "recommendations": [
            "Maintain the current study routine.",
            "Continue regular revision and practice.",
            "Set challenging but achievable academic goals.",
            "Explore advanced learning opportunities.",
        ],
    },
}

# ============================================================
# 4. PERSONALIZED RULES AND ADVISOR
# ============================================================

def apply_personalized_rules(student_data):
    recommendations = []
    explanations = []

    if student_data["studytime"] == 1:
        recommendations.append(
            "Try to increase dedicated study time gradually and follow a regular timetable."
        )
        explanations.append(
            "Study time was entered as category 1 (less than 2 hours per week). "
            "The rule therefore recommends more dedicated study time."
        )

    if student_data["failures"] >= 1:
        recommendations.append(
            "Consider additional academic guidance and a plan for subjects that have been difficult."
        )
        explanations.append(
            "At least one past class failure was reported, so the rule recommends "
            "additional academic guidance."
        )

    if student_data["absences"] >= 10:
        recommendations.append(
            "Review attendance patterns and try to reduce avoidable absences."
        )
        explanations.append(
            "The entered absence count is 10 or more, so the rule recommends "
            "improving attendance."
        )

    return recommendations, explanations


def student_performance_advisor(student_data, prediction_type):
    """Predict performance, estimate class probabilities, and generate advice."""

    if prediction_type == "Early Prediction":
        model = early_model
    elif prediction_type == "Grade-Informed Prediction":
        model = grade_model
    else:
        raise ValueError(
            "prediction_type must be 'Early Prediction' "
            "or 'Grade-Informed Prediction'."
        )

    input_df = pd.DataFrame([student_data])

    # Preserve the exact feature order expected by the saved model.
    input_df = input_df[list(model.feature_names_in_)]

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    probability_dict = {
        str(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }

    # The margin is the difference between the two highest class estimates.
    sorted_probabilities = sorted(
        [float(probability) for probability in probabilities],
        reverse=True,
    )
    prediction_margin = (
        sorted_probabilities[0] - sorted_probabilities[1]
        if len(sorted_probabilities) >= 2
        else 1.0
    )

    # These are heuristic labels based on probability separation,
    # not statistically calibrated confidence levels.
    if prediction_margin < 0.05:
        prediction_status = "Borderline prediction"
    elif prediction_margin < 0.15:
        prediction_status = "Moderate separation"
    else:
        prediction_status = "Clearer separation"

    personalized_recommendations, explanations = apply_personalized_rules(
        student_data
    )

    general_recommendations = knowledge_base[prediction]["recommendations"]

    return {
        "prediction": str(prediction),
        "probabilities": probability_dict,
        "prediction_margin": prediction_margin,
        "prediction_status": prediction_status,
        "main_advice": knowledge_base[prediction]["main_advice"],
        "recommendations": (
            general_recommendations + personalized_recommendations
        ),
        "personalized_recommendations": personalized_recommendations,
        "rule_explanations": explanations,
    }


# ============================================================
# 5. FRIENDLY INPUT HELPERS
# ============================================================

def coded_select(label, options, descriptions, help_text=None, default_index=0):
    """Show a meaningful description while returning the original dataset code."""
    return st.selectbox(
        label,
        options=options,
        index=default_index,
        format_func=lambda value: f"{value} — {descriptions[value]}",
        help=help_text,
    )


def category_select(label, options, labels, help_text=None, default_index=0):
    """Show friendly labels but return the original dataset category."""
    return st.selectbox(
        label,
        options=options,
        index=default_index,
        format_func=lambda value: labels.get(value, value),
        help=help_text,
    )


# ============================================================
# 6. SIDEBAR GUIDE
# ============================================================

with st.sidebar:
    st.header("How to use this app")
    st.markdown(
        """
        1. Choose a prediction method.
        2. Open each information section.
        3. Select the answer that best describes the student.
        4. Press **Predict Performance**.
        5. Review the prediction, reliability indicator and recommendations.
        """
    )
    st.divider()
    st.subheader("Important")
    st.write(
        "The app uses the UCI Student Performance dataset. "
        "Several questions use coded scales. Their meanings are shown "
        "beside the choices so you do not have to guess what 1, 2, 3, 4 or 5 mean."
    )
    st.caption(
        "Predictions are estimates for educational support. "
        "They should not be used as the only basis for important decisions."
    )

# ============================================================
# 7. CHOOSE PREDICTION METHOD
# ============================================================

st.header("1. Choose prediction method")

prediction_type = st.radio(
    "Which information is available?",
    options=["Early Prediction", "Grade-Informed Prediction"],
    horizontal=True,
    help=(
        "Early Prediction does not use G1 or G2. Grade-Informed Prediction "
        "also uses the student's first- and second-period grades."
    ),
)

if prediction_type == "Early Prediction":
    st.info(
        "**Early Prediction:** Uses the student's background, family, "
        "study habits and other information. Previous period grades are not required."
    )
else:
    st.info(
        "**Grade-Informed Prediction:** Uses the same student information "
        "plus G1 and G2 (first- and second-period grades, each out of 20)."
    )

# ============================================================
# 8. INPUT FORM
# ============================================================

st.header("2. Student information")
st.write(
    "Complete the sections below. If you are unsure about a question, "
    "read the explanation shown under or beside that field."
)

# Dataset code descriptions
education_desc = {
    0: "No formal education",
    1: "Primary education",
    2: "5th to 9th grade",
    3: "Secondary education",
    4: "Higher education",
}
travel_desc = {
    1: "Less than 15 minutes",
    2: "15 to 30 minutes",
    3: "30 minutes to 1 hour",
    4: "More than 1 hour",
}
study_desc = {
    1: "Less than 2 hours per week",
    2: "2 to 5 hours per week",
    3: "5 to 10 hours per week",
    4: "More than 10 hours per week",
}
failure_desc = {
    0: "No past failures",
    1: "One past failure",
    2: "Two past failures",
    3: "Three or more past failures",
}
rating_desc = {
    1: "Very low / very bad",
    2: "Low / bad",
    3: "Average",
    4: "High / good",
    5: "Very high / excellent",
}
yes_no_labels = {"yes": "Yes", "no": "No"}

school_labels = {
    "GP": "Gabriel Pereira (GP)",
    "MS": "Mousinho da Silveira (MS)",
}
sex_labels = {"F": "Female", "M": "Male"}
address_labels = {"U": "Urban", "R": "Rural"}
family_size_labels = {
    "GT3": "More than 3 people",
    "LE3": "3 or fewer people",
}
parent_status_labels = {"T": "Living together", "A": "Apart"}
job_labels = {
    "teacher": "Teacher",
    "health": "Healthcare",
    "services": "Services",
    "at_home": "At home",
    "other": "Other",
}
reason_labels = {
    "home": "Close to home",
    "reputation": "School reputation",
    "course": "Preferred course",
    "other": "Other reason",
}
guardian_labels = {
    "mother": "Mother",
    "father": "Father",
    "other": "Other",
}

with st.form("student_information_form"):
    # -------------------- Basic details --------------------
    with st.expander("👤 A. Basic and family information", expanded=True):
        c1, c2, c3 = st.columns(3)

        with c1:
            school = category_select("School", ["GP", "MS"], school_labels)
            sex = category_select("Student's sex", ["F", "M"], sex_labels)
            age = st.number_input(
                "Age (years)",
                min_value=15,
                max_value=22,
                value=17,
                help="Allowed dataset range: 15–22 years.",
            )
            address = category_select(
                "Home area",
                ["U", "R"],
                address_labels,
                help_text="Choose Urban or Rural.",
            )
            famsize = category_select(
                "Family size",
                ["GT3", "LE3"],
                family_size_labels,
            )
            Pstatus = category_select(
                "Parents' living status",
                ["T", "A"],
                parent_status_labels,
            )

        with c2:
            Medu = coded_select(
                "Mother's education level",
                [0, 1, 2, 3, 4],
                education_desc,
                help_text="Select the highest education level completed.",
            )
            Fedu = coded_select(
                "Father's education level",
                [0, 1, 2, 3, 4],
                education_desc,
                help_text="Select the highest education level completed.",
            )
            Mjob = category_select(
                "Mother's occupation",
                ["teacher", "health", "services", "at_home", "other"],
                job_labels,
            )
            Fjob = category_select(
                "Father's occupation",
                ["teacher", "health", "services", "at_home", "other"],
                job_labels,
            )

        with c3:
            reason = category_select(
                "Main reason for choosing this school",
                ["home", "reputation", "course", "other"],
                reason_labels,
            )
            guardian = category_select(
                "Main guardian",
                ["mother", "father", "other"],
                guardian_labels,
            )
            famrel = coded_select(
                "Family relationship quality",
                [1, 2, 3, 4, 5],
                rating_desc,
                help_text="1 = Very bad; 5 = Excellent.",
            )

    # -------------------- Study details --------------------
    with st.expander("📚 B. Study habits and academic history", expanded=True):
        c1, c2, c3 = st.columns(3)

        with c1:
            traveltime = coded_select(
                "Travel time to school",
                [1, 2, 3, 4],
                travel_desc,
                help_text="Choose the usual one-way journey time.",
            )
            studytime = coded_select(
                "Weekly study time",
                [1, 2, 3, 4],
                study_desc,
                help_text=(
                    "This is the dataset's weekly study-time category, "
                    "not hours per day."
                ),
            )

        with c2:
            failures = coded_select(
                "Past class failures",
                [0, 1, 2, 3],
                failure_desc,
                help_text="Choose how many previous class failures the student has had.",
            )
            absences = st.number_input(
                "Number of school absences",
                min_value=0,
                max_value=93,
                value=5,
                step=1,
                help="Enter the number of recorded absences. Dataset range: 0–93.",
            )

        with c3:
            schoolsup = category_select(
                "Extra educational support from school",
                ["yes", "no"],
                yes_no_labels,
            )
            famsup = category_select(
                "Extra educational support from family",
                ["yes", "no"],
                yes_no_labels,
            )
            paid = category_select(
                "Extra paid subject classes",
                ["yes", "no"],
                yes_no_labels,
            )

    # -------------------- Activities and lifestyle --------------------
    with st.expander("🏡 C. Activities, access and lifestyle", expanded=False):
        c1, c2, c3 = st.columns(3)

        with c1:
            activities = category_select(
                "Participates in extracurricular activities",
                ["yes", "no"],
                yes_no_labels,
            )
            nursery = category_select(
                "Attended nursery school",
                ["yes", "no"],
                yes_no_labels,
            )
            higher = category_select(
                "Wants to pursue higher education",
                ["yes", "no"],
                yes_no_labels,
            )
            internet = category_select(
                "Internet access at home",
                ["yes", "no"],
                yes_no_labels,
            )
            romantic = category_select(
                "Currently in a romantic relationship",
                ["yes", "no"],
                yes_no_labels,
            )

        with c2:
            freetime = coded_select(
                "Free time after school",
                [1, 2, 3, 4, 5],
                rating_desc,
                help_text="1 = Very low; 5 = Very high.",
            )
            goout = coded_select(
                "Going out with friends",
                [1, 2, 3, 4, 5],
                rating_desc,
                help_text="1 = Very low; 5 = Very high.",
            )
            health = coded_select(
                "Current health status",
                [1, 2, 3, 4, 5],
                rating_desc,
                help_text="1 = Very bad; 5 = Very good.",
            )

        with c3:
            Dalc = coded_select(
                "Alcohol consumption on workdays",
                [1, 2, 3, 4, 5],
                rating_desc,
                help_text="Dataset scale: 1 = Very low; 5 = Very high.",
            )
            Walc = coded_select(
                "Alcohol consumption on weekends",
                [1, 2, 3, 4, 5],
                rating_desc,
                help_text="Dataset scale: 1 = Very low; 5 = Very high.",
            )

    # -------------------- Previous grades --------------------
    if prediction_type == "Grade-Informed Prediction":
        with st.expander("📝 D. Previous academic grades", expanded=True):
            st.caption(
                "Enter grades from the first and second periods. "
                "Both grades must be between 0 and 20."
            )
            g1_col, g2_col = st.columns(2)
            with g1_col:
                G1 = st.number_input(
                    "First-period grade (G1)",
                    min_value=0,
                    max_value=20,
                    value=10,
                    step=1,
                    help="Minimum: 0. Maximum: 20.",
                )
            with g2_col:
                G2 = st.number_input(
                    "Second-period grade (G2)",
                    min_value=0,
                    max_value=20,
                    value=10,
                    step=1,
                    help="Minimum: 0. Maximum: 20.",
                )

    st.divider()
    submitted = st.form_submit_button(
        "🔍 Predict performance and get recommendations",
        type="primary",
        use_container_width=True,
    )

# ============================================================
# 9. RESULTS
# ============================================================

if submitted:
    student_data = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences,
    }

    if prediction_type == "Grade-Informed Prediction":
        student_data["G1"] = G1
        student_data["G2"] = G2

    try:
        result = student_performance_advisor(student_data, prediction_type)

        st.divider()
        st.header("3. Prediction result")

        # -------------------- Prediction reliability --------------------
        st.subheader("Prediction Reliability")

        status = result["prediction_status"]

        if status == "Borderline prediction":
            st.warning(
                "The model is uncertain between the top predicted classes. "
                "Treat this result with caution."
            )
        elif status == "Moderate separation":
            st.info(
                "The model shows moderate separation between classes."
            )
        else:
            st.success(
                "The model shows clearer separation between classes."
            )

        st.metric(
            "Prediction margin",
            f"{result['prediction_margin']:.2%}",
            help=(
                "Difference between the highest and second-highest estimated "
                "class probabilities. This is a heuristic indicator, not a "
                "calibrated confidence score."
            ),
        )

        result_col, advice_col = st.columns([1, 2])

        with result_col:
            st.metric("Predicted performance", result["prediction"])
            if result["prediction"] == "Low":
                st.error("The model predicts the Low category.")
            elif result["prediction"] == "Average":
                st.warning("The model predicts the Average category.")
            else:
                st.success("The model predicts the Good category.")

        with advice_col:
            st.subheader("Advisor's message")
            st.write(result["main_advice"])

        st.subheader("Estimated class probabilities")
        probability_df = pd.DataFrame(
            {
                "Performance category": list(result["probabilities"].keys()),
                "Estimated probability": list(result["probabilities"].values()),
            }
        )
        probability_df["Estimated probability"] = (
            probability_df["Estimated probability"] * 100
        )

        st.bar_chart(
            probability_df.set_index("Performance category")
        )
        st.dataframe(
            probability_df.assign(
                **{
                    "Estimated probability": probability_df[
                        "Estimated probability"
                    ].map(lambda value: f"{value:.1f}%")
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "These are model-estimated probabilities, not guarantees or "
            "certainty about the student's final result. The reliability "
            "label above is based on the separation between the two largest "
            "estimates; it is not a calibrated measure of correctness."
        )

        st.subheader("4. Recommendations")
        for item in result["recommendations"]:
            st.markdown(f"- {item}")

        st.subheader("5. Why did the advisor make these recommendations?")
        st.write(
            f"The {prediction_type.lower()} model predicted "
            f"**{result['prediction']}**. The knowledge base then selected "
            "general advice for that category."
        )

        if result["rule_explanations"]:
            st.markdown("**Additional personalized rules that were triggered:**")
            for explanation in result["rule_explanations"]:
                st.markdown(f"- {explanation}")
        else:
            st.info(
                "No additional personalized rule thresholds were triggered "
                "by the study-time, past-failure or absence inputs."
            )

        with st.expander("View the information submitted"):
            st.json(student_data)

        st.warning(
            "Limitation: This model was trained on the UCI Portuguese secondary-school "
            "student dataset. Its predictions may not generalize to other schools, "
            "countries or age groups. Use the output as decision support, not as a "
            "replacement for teachers or individual assessment."
        )

    except Exception as error:
        st.error("The prediction could not be generated.")
        st.exception(error)
