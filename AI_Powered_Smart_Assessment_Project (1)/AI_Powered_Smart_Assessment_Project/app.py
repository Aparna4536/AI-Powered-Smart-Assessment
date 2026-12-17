import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "database" / "students.db"
CSV_PATH = APP_DIR / "student_performance.csv"

st.set_page_config(page_title="AI Smart Assessment", page_icon="🎓", layout="wide")

REQUIRED_COLUMNS = [
    "student_id", "name", "attendance", "assignments",
    "internal", "midterm", "final"
]
FEATURES = ["attendance", "assignments", "internal", "midterm"]

def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                attendance REAL NOT NULL,
                assignments REAL NOT NULL,
                internal REAL NOT NULL,
                midterm REAL NOT NULL,
                final REAL NOT NULL
            )
        """)
        conn.commit()

def load_students():
    with get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM students ORDER BY student_id", conn)

def save_student(record):
    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO students
            (student_id, name, attendance, assignments, internal, midterm, final)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            str(record["student_id"]), str(record["name"]),
            float(record["attendance"]), float(record["assignments"]),
            float(record["internal"]), float(record["midterm"]),
            float(record["final"])
        ))
        conn.commit()

def delete_student(student_id):
    with get_connection() as conn:
        conn.execute("DELETE FROM students WHERE student_id = ?", (str(student_id),))
        conn.commit()

def validate_data(df):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = df[REQUIRED_COLUMNS].copy()
    df["student_id"] = df["student_id"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()
    numeric = ["attendance", "assignments", "internal", "midterm", "final"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[numeric].isna().any().any():
        raise ValueError("Numeric fields contain blank or non-numeric values.")
    if ((df[numeric] < 0) | (df[numeric] > 100)).any().any():
        raise ValueError("Attendance and marks must be between 0 and 100.")
    if (df["student_id"] == "").any() or (df["name"] == "").any():
        raise ValueError("Student ID and name cannot be empty.")
    return df.drop_duplicates(subset=["student_id"], keep="last")

def add_analysis_columns(df):
    if df.empty:
        return df
    result = df.copy()
    # Weighted academic score: assignments 15%, internal 25%,
    # midterm 25%, and final examination 35%.
    # Attendance is tracked separately and used for risk detection.
    result["overall_percentage"] = (
        result["assignments"] * 0.15
        + result["internal"] * 0.25
        + result["midterm"] * 0.25
        + result["final"] * 0.35
    )
    result["grade"] = result["overall_percentage"].apply(assign_grade)
    result["risk"] = result.apply(find_risk, axis=1)
    return result

def assign_grade(score):
    if score >= 90: return "A+"
    if score >= 80: return "A"
    if score >= 70: return "B"
    if score >= 60: return "C"
    if score >= 50: return "D"
    return "Fail"

def find_risk(row):
    if row["attendance"] < 65 or row["overall_percentage"] < 50:
        return "High Risk"
    if row["attendance"] < 75 or row["overall_percentage"] < 60:
        return "Medium Risk"
    return "Low Risk"

def recommendations(row):
    tips = []
    if row["attendance"] < 75:
        tips.append("Improve class attendance and maintain at least 75%.")
    for col, label in [
        ("assignments", "assignment performance"),
        ("internal", "internal assessment preparation"),
        ("midterm", "midterm preparation"),
        ("final", "final examination preparation"),
    ]:
        if row[col] < 60:
            tips.append(f"Focus on {label} through regular practice.")
    if not tips:
        tips.append("Good progress. Continue the current study routine.")
    return tips

def train_model(df):
    usable = df.dropna(subset=FEATURES + ["final"])
    if len(usable) < 10:
        return None, None, "At least 10 student records are required to train the demo model."
    X = usable[FEATURES]
    y = usable["final"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "R2": r2_score(y_test, predictions) if len(y_test) > 1 else np.nan
    }
    return model, metrics, None

initialize_database()

st.sidebar.title("🎓 Smart Assessment")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Add Student", "Student Analysis",
     "AI Performance Prediction", "Upload Dataset", "Manage Students"]
)
st.sidebar.caption("AI-Powered Smart Assessment and Student Performance Analyzer")

raw_df = load_students()
df = add_analysis_columns(raw_df)

st.title("AI-Powered Smart Assessment and Student Performance Analyzer")
st.caption("Monitor student performance, identify learning risks, and estimate final examination marks.")

if page == "Dashboard":
    st.subheader("Dashboard")
    if df.empty:
        st.info("No student records yet. Add a student or upload a CSV dataset to get started.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Students", len(df))
        c2.metric("Average Score", f"{df['overall_percentage'].mean():.1f}%")
        c3.metric("High-Risk Students", int((df["risk"] == "High Risk").sum()))
        c4.metric("Average Attendance", f"{df['attendance'].mean():.1f}%")
        left, right = st.columns(2)
        with left:
            grade_counts = df["grade"].value_counts().rename_axis("Grade").reset_index(name="Students")
            st.plotly_chart(px.bar(grade_counts, x="Grade", y="Students",
                                   title="Grade Distribution"), use_container_width=True)
        with right:
            st.plotly_chart(px.histogram(df, x="overall_percentage", nbins=10,
                                         title="Overall Score Distribution"),
                            use_container_width=True)
        st.subheader("Recent Student Records")
        st.dataframe(df, use_container_width=True, hide_index=True)

elif page == "Add Student":
    st.subheader("Student Registration and Marks Entry")
    with st.form("student_form", clear_on_submit=True):
        a, b = st.columns(2)
        sid = a.text_input("Student ID")
        name = b.text_input("Student Name")
        attendance = a.number_input("Attendance (%)", 0.0, 100.0, 80.0, 0.5)
        assignments = b.number_input("Assignment Marks (%)", 0.0, 100.0, 70.0, 0.5)
        internal = a.number_input("Internal Assessment Marks (%)", 0.0, 100.0, 70.0, 0.5)
        midterm = b.number_input("Midterm Marks (%)", 0.0, 100.0, 70.0, 0.5)
        final = a.number_input("Final Examination Marks (%)", 0.0, 100.0, 70.0, 0.5)
        submitted = st.form_submit_button("Save Student")
        if submitted:
            if not sid.strip() or not name.strip():
                st.error("Please enter both Student ID and Student Name.")
            else:
                save_student({
                    "student_id": sid, "name": name, "attendance": attendance,
                    "assignments": assignments, "internal": internal,
                    "midterm": midterm, "final": final
                })
                st.success("Student record saved successfully.")
                st.rerun()

elif page == "Student Analysis":
    st.subheader("Student Performance Analysis")
    if df.empty:
        st.info("Add students or upload a dataset to view analysis.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)
        student_ids = df["student_id"].astype(str).tolist()
        selected = st.selectbox("Select Student ID", student_ids)
        row = df[df["student_id"].astype(str) == selected].iloc[0]
        st.write(f"### {row['name']} — {row['grade']}")
        st.metric("Overall Percentage", f"{row['overall_percentage']:.2f}%")
        st.metric("Risk Level", row["risk"])
        chart_data = pd.DataFrame({
            "Assessment": ["Attendance", "Assignments", "Internal", "Midterm", "Final"],
            "Score": [row["attendance"], row["assignments"], row["internal"],
                      row["midterm"], row["final"]]
        })
        st.plotly_chart(px.bar(chart_data, x="Assessment", y="Score",
                               range_y=[0, 100], title="Individual Performance"),
                        use_container_width=True)
        st.markdown("**Personalized Recommendations**")
        for tip in recommendations(row):
            st.write("• " + tip)

elif page == "AI Performance Prediction":
    st.subheader("AI-Based Final Examination Prediction")
    if len(df) < 10:
        st.warning("Add or upload at least 10 student records before training the model.")
    else:
        model, metrics, error = train_model(raw_df)
        if error:
            st.warning(error)
        else:
            m1, m2 = st.columns(2)
            m1.metric("Mean Absolute Error (test set)", f"{metrics['MAE']:.2f}")
            m2.metric("R² (test set)", f"{metrics['R2']:.3f}" if pd.notna(metrics["R2"]) else "N/A")
            st.caption("These metrics are based on the records currently in your database. Small or synthetic datasets are not reliable for real academic decisions.")
            st.markdown("Enter a student's current details to estimate final marks.")
            c1, c2 = st.columns(2)
            attendance = c1.number_input("Attendance (%)", 0.0, 100.0, 80.0)
            assignments = c2.number_input("Assignment Marks (%)", 0.0, 100.0, 70.0)
            internal = c1.number_input("Internal Marks (%)", 0.0, 100.0, 70.0)
            midterm = c2.number_input("Midterm Marks (%)", 0.0, 100.0, 70.0)
            if st.button("Predict Final Marks"):
                predicted = float(model.predict(pd.DataFrame([{
                    "attendance": attendance, "assignments": assignments,
                    "internal": internal, "midterm": midterm
                }], columns=FEATURES))[0])
                predicted = float(np.clip(predicted, 0, 100))
                st.success(f"Estimated final examination marks: {predicted:.2f} / 100")

elif page == "Upload Dataset":
    st.subheader("Upload Student Dataset")
    st.write("Upload a CSV file containing the required columns shown below.")
    st.code(",".join(REQUIRED_COLUMNS))
    uploaded = st.file_uploader("Choose CSV file", type=["csv"])
    if uploaded is not None:
        try:
            incoming = validate_data(pd.read_csv(uploaded))
            st.write("Preview")
            st.dataframe(incoming, use_container_width=True, hide_index=True)
            if st.button("Import Dataset into Database"):
                for _, record in incoming.iterrows():
                    save_student(record)
                st.success(f"Imported {len(incoming)} student records.")
                st.rerun()
        except Exception as exc:
            st.error(f"Could not process dataset: {exc}")
    st.download_button(
        "Download Sample CSV",
        data=CSV_PATH.read_bytes() if CSV_PATH.exists() else pd.DataFrame(columns=REQUIRED_COLUMNS).to_csv(index=False).encode(),
        file_name="student_performance.csv",
        mime="text/csv"
    )

elif page == "Manage Students":
    st.subheader("Manage Student Records")
    if df.empty:
        st.info("There are no student records to manage.")
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)
        options = df["student_id"].astype(str).tolist()
        selected_id = st.selectbox("Choose Student ID to delete", options)
        confirm = st.checkbox("I confirm that I want to permanently delete this student record.")
        if st.button("Delete Selected Student", disabled=not confirm):
            delete_student(selected_id)
            st.success(f"Student {selected_id} deleted.")
            st.rerun()
        st.download_button(
            "Export All Student Records as CSV",
            data=raw_df.to_csv(index=False).encode("utf-8"),
            file_name="student_records_export.csv",
            mime="text/csv"
        )

st.sidebar.divider()
st.sidebar.caption("Demo project • Verify predictions with real, representative data.")
