# ============================================================
# SMART CAMPUS - LEARNING ANALYTICS
# Complete Streamlit Application
# ============================================================

# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import re

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ------------------------------------------------------------
# 2. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="Smart Campus Learning Analytics",
    page_icon="🎓",
    layout="centered"
)


# ------------------------------------------------------------
# 3. TITLE
# ------------------------------------------------------------

st.title("🎓 Smart Campus – Learning Analytics")

st.write(
    "Enter your learning information to get your "
    "learning style, performance prediction and "
    "personalized recommendations."
)

st.divider()


# ------------------------------------------------------------
# 4. LOAD EXCEL DATASET
# ------------------------------------------------------------

file_path = (
    "Smart Campus Learning Analytics — "
    "Student Survey  (Responses).xlsx"
)

df = pd.read_excel(file_path)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()


# ------------------------------------------------------------
# 5. RENAME COLUMNS
# ------------------------------------------------------------

df = df.rename(columns={

    "On average, how many hours do you study per day (outside class)?":
        "Study_Hours",

    "Which platform do you primarily use for learning?":
        "Learning_Platform",

    "Which AI tools do you use for learning or coding help?":
        "AI_Tools",

    "How many hours per week do you spend on hands-on coding practice?":
        "Coding_Hours",

    "What is your approximate attendance percentage this semester?":
        "Attendance",

    "What percentage of assignments do you complete on time?":
        "Assignment_Completion",

    "Approximately how many hours per week do you spend watching educational content on YouTube?":
        "YouTube_Hours",

    "Do you usually study alone or in a group?":
        "Study_Mode",

    "How often do you take mock tests or practice quizzes?":
        "Mock_Test_Frequency"
})


# ------------------------------------------------------------
# 6. FUNCTION TO EXTRACT NUMBERS
# ------------------------------------------------------------

def get_number(value):

    # Check for empty value
    if pd.isna(value):
        return np.nan

    # Convert value to text
    value = str(value).strip()

    # Find numbers
    numbers = re.findall(
        r"\d+\.?\d*",
        value
    )

    # No number found
    if len(numbers) == 0:
        return np.nan

    # Handle ranges such as 3-4
    if len(numbers) >= 2 and "-" in value:

        return (
            float(numbers[0]) +
            float(numbers[1])
        ) / 2

    return float(numbers[0])


# ------------------------------------------------------------
# 7. CONVERT NUMERICAL COLUMNS
# ------------------------------------------------------------

numeric_columns = [

    "Study_Hours",
    "Coding_Hours",
    "Attendance",
    "Assignment_Completion",
    "YouTube_Hours"
]

for column in numeric_columns:

    df[column] = df[column].apply(
        get_number
    )


# ------------------------------------------------------------
# 8. CONVERT MOCK TEST FREQUENCY
# ------------------------------------------------------------

mock_mapping = {

    "Never": 0,
    "Rarely": 1,
    "Sometimes": 2,
    "Often": 3,
    "Very often": 4
}

df["Mock_Test_Frequency"] = (
    df["Mock_Test_Frequency"]
    .astype(str)
    .str.strip()
)

df["Mock_Test_Score"] = (
    df["Mock_Test_Frequency"]
    .map(mock_mapping)
)


# ------------------------------------------------------------
# 9. HANDLE MISSING VALUES
# ------------------------------------------------------------

for column in numeric_columns:

    df[column] = df[column].fillna(
        df[column].median()
    )

df["Mock_Test_Score"] = (
    df["Mock_Test_Score"]
    .fillna(
        df["Mock_Test_Score"].median()
    )
)


# ------------------------------------------------------------
# 10. CREATE PERFORMANCE SCORE
# ------------------------------------------------------------

df["Performance_Score"] = (

    df["Attendance"] * 0.40

    +

    df["Assignment_Completion"] * 0.40

    +

    (df["Mock_Test_Score"] / 4 * 100) * 0.20
)


# ------------------------------------------------------------
# 11. CREATE PERFORMANCE LEVEL
# ------------------------------------------------------------

df["Performance_Level"] = pd.cut(

    df["Performance_Score"],

    bins=[
        0,
        50,
        75,
        100
    ],

    labels=[
        "Low",
        "Medium",
        "High"
    ],

    include_lowest=True
)


# ------------------------------------------------------------
# 12. FEATURES FOR MACHINE LEARNING
# ------------------------------------------------------------

features = [

    "Study_Hours",
    "Coding_Hours",
    "Attendance",
    "Assignment_Completion",
    "YouTube_Hours",
    "Mock_Test_Score"
]


# ------------------------------------------------------------
# 13. K-MEANS CLUSTERING
# ------------------------------------------------------------

X_cluster = df[features]

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(
    X_cluster
)


# ------------------------------------------------------------
# 14. IDENTIFY LEARNING STYLES
# ------------------------------------------------------------

cluster_summary = (
    df.groupby("Cluster")[features]
    .mean()
)

practice_cluster = (
    cluster_summary["Coding_Hours"]
    .idxmax()
)

video_cluster = (
    cluster_summary["YouTube_Hours"]
    .idxmax()
)

learning_style_map = {}

for cluster in cluster_summary.index:

    if cluster == practice_cluster:

        learning_style_map[
            cluster
        ] = "Practice Learner"

    elif cluster == video_cluster:

        learning_style_map[
            cluster
        ] = "Video Learner"

    else:

        learning_style_map[
            cluster
        ] = "Balanced Learner"


# ------------------------------------------------------------
# 15. RANDOM FOREST CLASSIFICATION
# ------------------------------------------------------------

X = df[features]

y = df["Performance_Level"]


# Split data

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42
)


# Create model

model = RandomForestClassifier(

    n_estimators=100,

    random_state=42
)


# Train model

model.fit(
    X_train,
    y_train
)


# Calculate accuracy

y_pred = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    y_pred
)


# ------------------------------------------------------------
# 16. USER INPUT
# ------------------------------------------------------------

st.header("📝 Enter Your Learning Information")


# Study hours

study_hours = st.number_input(

    "📚 Study Hours per Day",

    min_value=0.0,

    max_value=24.0,

    value=3.0,

    step=0.5
)


# Coding hours

coding_hours = st.number_input(

    "💻 Coding Practice Hours per Week",

    min_value=0.0,

    max_value=168.0,

    value=5.0,

    step=0.5
)


# Attendance

attendance = st.number_input(

    "🏫 Attendance Percentage",

    min_value=0.0,

    max_value=100.0,

    value=75.0,

    step=1.0
)


# Assignment completion

assignment_completion = st.number_input(

    "📝 Assignment Completion Percentage",

    min_value=0.0,

    max_value=100.0,

    value=75.0,

    step=1.0
)


# YouTube hours

youtube_hours = st.number_input(

    "▶️ Educational YouTube Hours per Week",

    min_value=0.0,

    max_value=168.0,

    value=3.0,

    step=0.5
)


# Mock tests

mock_test = st.selectbox(

    "🧪 Mock Test / Quiz Frequency",

    [
        "Never",
        "Rarely",
        "Sometimes",
        "Often",
        "Very often"
    ]
)

mock_score = mock_mapping[mock_test]


# ------------------------------------------------------------
# 17. ANALYZE BUTTON
# ------------------------------------------------------------

if st.button(
    "🔍 Analyze My Learning",
    use_container_width=True
):

    # --------------------------------------------------------
    # CREATE USER DATA
    # --------------------------------------------------------

    user_data = pd.DataFrame({

        "Study_Hours": [
            study_hours
        ],

        "Coding_Hours": [
            coding_hours
        ],

        "Attendance": [
            attendance
        ],

        "Assignment_Completion": [
            assignment_completion
        ],

        "YouTube_Hours": [
            youtube_hours
        ],

        "Mock_Test_Score": [
            mock_score
        ]
    })


    # --------------------------------------------------------
    # PREDICT LEARNING STYLE
    # --------------------------------------------------------

    user_cluster = kmeans.predict(
        user_data[features]
    )[0]

    learning_style = learning_style_map[
        user_cluster
    ]


    # --------------------------------------------------------
    # PREDICT PERFORMANCE
    # --------------------------------------------------------

    predicted_performance = model.predict(
        user_data[features]
    )[0]


    # --------------------------------------------------------
    # CREATE PERSONALIZED RECOMMENDATION
    # --------------------------------------------------------

    if predicted_performance == "Low":

        recommendation = (
            "Increase your study hours, coding practice "
            "and mock-test frequency. Also try to improve "
            "assignment completion and attendance."
        )

    elif learning_style == "Practice Learner":

        recommendation = (
            "You learn well through practical activities. "
            "Continue coding practice, solve programming "
            "problems and work on hands-on projects."
        )

    elif learning_style == "Video Learner":

        recommendation = (
            "You benefit from video-based learning. "
            "Use educational videos and online courses, "
            "then practice the concepts through coding."
        )

    else:

        recommendation = (
            "You have a balanced learning pattern. "
            "Continue combining self-study, videos, "
            "coding practice and mock tests."
        )


    # --------------------------------------------------------
    # ADDITIONAL IMPROVEMENT SUGGESTIONS
    # --------------------------------------------------------

    suggestions = []


    if attendance < 75:

        suggestions.append(
            "Improve your attendance to at least 75%."
        )


    if assignment_completion < 75:

        suggestions.append(
            "Try to complete more assignments on time."
        )


    if coding_hours < 5:

        suggestions.append(
            "Increase your weekly coding practice."
        )


    if mock_score < 2:

        suggestions.append(
            "Take mock tests or practice quizzes more often."
        )


    if len(suggestions) == 0:

        suggestions.append(
            "Your current learning habits are well balanced."
        )


    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    st.divider()

    st.header("🎯 Your Learning Analysis")


    # Learning style

    st.subheader("🧠 Learning Style")

    st.success(
        learning_style
    )


    # Performance

    st.subheader("📊 Predicted Performance")

    if predicted_performance == "High":

        st.success("HIGH")

    elif predicted_performance == "Medium":

        st.warning("MEDIUM")

    else:

        st.error("LOW")


    # Recommendation

    st.subheader("💡 Personalized Recommendation")

    st.info(
        recommendation
    )


    # Suggestions

    st.subheader("📌 Areas to Improve")

    for suggestion in suggestions:

        st.write(
            "• " + suggestion
        )


    # --------------------------------------------------------
    # RECOMMENDED RESOURCES
    # --------------------------------------------------------

    st.subheader("📚 Recommended Learning Resources")


    if learning_style == "Practice Learner":

        st.write(
            "💻 **Coding Platforms:** "
            "LeetCode, HackerRank"
        )

        st.write(
            "🎓 **MOOCs:** "
            "NPTEL, Coursera"
        )

        st.write(
            "▶️ **YouTube:** "
            "Programming and coding tutorials"
        )

        st.write(
            "📖 **Books:** "
            "Programming and problem-solving books"
        )


    elif learning_style == "Video Learner":

        st.write(
            "▶️ **YouTube:** "
            "Programming and Data Analytics tutorials"
        )

        st.write(
            "🎓 **MOOCs:** "
            "NPTEL, Coursera, edX"
        )

        st.write(
            "💻 **Coding Platforms:** "
            "HackerRank, LeetCode"
        )

        st.write(
            "📖 **Books:** "
            "Programming and Data Analytics books"
        )


    else:

        st.write(
            "▶️ **YouTube:** "
            "Educational programming tutorials"
        )

        st.write(
            "🎓 **MOOCs:** "
            "NPTEL, Coursera, edX"
        )

        st.write(
            "💻 **Coding Platforms:** "
            "LeetCode, HackerRank"
        )

        st.write(
            "📖 **Books:** "
            "Programming and Data Analytics books"
        )


# ------------------------------------------------------------
# 18. MODEL INFORMATION
# ------------------------------------------------------------

st.divider()

with st.expander("ℹ️ About This System"):

    st.write(
        "K-Means clustering is used to identify "
        "student learning patterns."
    )

    st.write(
        "Random Forest classification is used to "
        "predict student performance."
    )

    st.write(
        f"Classification Accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    st.write(
        "The system provides personalized learning "
        "recommendations based on the predicted "
        "performance and learning pattern."
    )