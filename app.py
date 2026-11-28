"""
Employee attrition risk: Streamlit app
--------------------------------------
Final model from the project notebook: Logistic Regression (class weights),
trained on the IBM HR Analytics dataset. The model is trained when the app
starts (about a second) and cached, so no .pkl file is needed and there are
no scikit-learn version problems between Colab and the hosting server.
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Employee attrition risk", page_icon="📊", layout="wide")

# --------------------------------------------------------------------------
# Settings (taken from the notebook)
# --------------------------------------------------------------------------
HIGH_CUTOFF = 0.58     # cut-off chosen in the notebook (section 7.2)
MEDIUM_CUTOFF = 0.35   # "some risk" band below the cut-off
LOW_COLOR, MED_COLOR, HIGH_COLOR = "#2E7D5B", "#D9902F", "#C0392B"

DROP_COLUMNS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours",
                "DailyRate", "HourlyRate", "MonthlyRate"]

# Plain-language names for every model input
LABELS = {
    "Age": "Age", "Gender": "Gender", "MaritalStatus": "Marital status",
    "DistanceFromHome": "Distance from home (km)", "Education": "Education level",
    "EducationField": "Field of study", "Department": "Department",
    "JobRole": "Job role", "JobLevel": "Job level", "BusinessTravel": "Business travel",
    "OverTime": "Works overtime", "JobInvolvement": "Job involvement",
    "PerformanceRating": "Performance rating", "MonthlyIncome": "Monthly income ($)",
    "PercentSalaryHike": "Last salary increase (%)", "StockOptionLevel": "Stock option level",
    "TotalWorkingYears": "Total years of work experience",
    "NumCompaniesWorked": "Companies worked for before",
    "YearsAtCompany": "Years at this company",
    "YearsInCurrentRole": "Years in current role",
    "YearsSinceLastPromotion": "Years since last promotion",
    "YearsWithCurrManager": "Years with current manager",
    "TrainingTimesLastYear": "Training sessions last year",
    "EnvironmentSatisfaction": "Satisfaction with work environment",
    "JobSatisfaction": "Job satisfaction",
    "RelationshipSatisfaction": "Satisfaction with colleagues",
    "WorkLifeBalance": "Work-life balance",
}

# Columns that hold a 1-4 style code: show words instead of numbers
CODED = {
    "Education": {1: "Below college", 2: "College", 3: "Bachelor's", 4: "Master's", 5: "Doctorate"},
    "EnvironmentSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very high"},
    "JobSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very high"},
    "RelationshipSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very high"},
    "JobInvolvement": {1: "Low", 2: "Medium", 3: "High", 4: "Very high"},
    "WorkLifeBalance": {1: "Bad", 2: "Good", 3: "Better", 4: "Best"},
    "PerformanceRating": {1: "Low", 2: "Good", 3: "Excellent", 4: "Outstanding"},
    "JobLevel": {1: "1 (entry)", 2: "2", 3: "3", 4: "4", 5: "5 (most senior)"},
    "StockOptionLevel": {0: "None", 1: "Level 1", 2: "Level 2", 3: "Level 3"},
}

NICE_VALUES = {"BusinessTravel": {"Non-Travel": "Does not travel",
                                  "Travel_Rarely": "Travels rarely",
                                  "Travel_Frequently": "Travels frequently"},
               "OverTime": {"No": "No", "Yes": "Yes"}}

GROUPS = {
    "About the employee": ["Age", "Gender", "MaritalStatus", "DistanceFromHome",
                           "Education", "EducationField"],
    "The job": ["Department", "JobRole", "JobLevel", "BusinessTravel", "OverTime",
                "JobInvolvement", "PerformanceRating"],
    "Pay and career": ["MonthlyIncome", "PercentSalaryHike", "StockOptionLevel",
                       "TotalWorkingYears", "NumCompaniesWorked", "YearsAtCompany",
                       "YearsInCurrentRole", "YearsSinceLastPromotion",
                       "YearsWithCurrManager", "TrainingTimesLastYear"],
    "How they feel about work": ["EnvironmentSatisfaction", "JobSatisfaction",
                                 "RelationshipSatisfaction", "WorkLifeBalance"],
}

HELP = {
    "OverTime": "Overtime is the strongest warning sign in this data.",
    "MonthlyIncome": "Gross monthly pay in US dollars.",
    "JobLevel": "1 = entry level, 5 = most senior.",
    "StockOptionLevel": "0 means no stock options.",
    "PercentSalaryHike": "Size of the most recent pay rise.",
}

PRESETS = {
    "Typical employee": {},
    "Early-career sales representative with overtime": dict(
        Age=24, JobRole="Sales Representative", Department="Sales", JobLevel=1,
        MonthlyIncome=2300, OverTime="Yes", BusinessTravel="Travel_Frequently",
        MaritalStatus="Single", TotalWorkingYears=2, YearsAtCompany=1,
        YearsInCurrentRole=1, YearsWithCurrManager=0, YearsSinceLastPromotion=0,
        StockOptionLevel=0, JobSatisfaction=1, WorkLifeBalance=1),
    "Senior manager, settled and well paid": dict(
        Age=45, JobRole="Manager", Department="Research & Development", JobLevel=4,
        MonthlyIncome=16000, OverTime="No", BusinessTravel="Travel_Rarely",
        MaritalStatus="Married", TotalWorkingYears=22, YearsAtCompany=14,
        YearsInCurrentRole=8, YearsWithCurrManager=8, YearsSinceLastPromotion=2,
        StockOptionLevel=1, JobSatisfaction=4, WorkLifeBalance=3),
}


# --------------------------------------------------------------------------
# Data and model
# --------------------------------------------------------------------------
def find_data_file():
    for folder in [Path("data"), Path(".")]:
        for path in sorted(folder.glob("*Attrition*.csv")):
            return path
    return None


@st.cache_data(show_spinner=False)
def load_data(path_or_bytes):
    df = pd.read_csv(path_or_bytes)
    return df


@st.cache_resource(show_spinner="Setting things up...")
def train_model(df: pd.DataFrame):
    """Same recipe as the notebook: drop columns, 80/20 stratified split, Logistic Regression."""
    data = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    y = (data["Attrition"] == "Yes").astype(int)
    X = data.drop(columns="Attrition")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols)])
    model = Pipeline([("prep", pre),
                      ("clf", LogisticRegression(C=1, max_iter=2000, class_weight="balanced"))])
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = proba >= HIGH_CUTOFF
    metrics = {
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
        "Recall": recall_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Leavers in test set": int(y_test.sum()),
        "Leavers caught": int((pred & (y_test == 1)).sum()),
        "Employees in test set": len(y_test),
        "Flagged": int(pred.sum()),
    }
    return {"model": model, "columns": X.columns.tolist(), "cat_cols": cat_cols,
            "X_train": X_train, "metrics": metrics}


def band(score):
    if score >= HIGH_CUTOFF:
        return "High", HIGH_COLOR, "Higher risk: worth a conversation soon"
    if score >= MEDIUM_CUTOFF:
        return "Medium", MED_COLOR, "Some risk: keep an eye on this employee"
    return "Low", LOW_COLOR, "Lower risk: no urgent signs"


def explain(bundle, row: pd.DataFrame, top_n=6):
    """How much each original column moves the score up or down compared with an
    average employee (exact for logistic regression, in log-odds units)."""
    model = bundle["model"]
    pre, clf = model.named_steps["prep"], model.named_steps["clf"]
    names = pre.get_feature_names_out()
    z = pre.transform(row)
    z = z.toarray() if hasattr(z, "toarray") else z
    z_avg = pre.transform(bundle["X_train"])
    z_avg = z_avg.toarray() if hasattr(z_avg, "toarray") else z_avg
    contrib = (z[0] - z_avg.mean(axis=0)) * clf.coef_[0]

    grouped = {}
    for name, c in zip(names, contrib):
        raw = name.split("__", 1)[1]
        original = raw
        if name.startswith("cat__"):
            original = max((c_ for c_ in bundle["cat_cols"] if raw.startswith(c_ + "_")), key=len)
        grouped[original] = grouped.get(original, 0) + c

    out = pd.DataFrame({"column": list(grouped), "effect": list(grouped.values())})
    out["abs"] = out["effect"].abs()
    out = out.sort_values("abs", ascending=False).head(top_n)
    out["value"] = [show_value(c, row.iloc[0][c]) for c in out["column"]]
    out["label"] = [f"{LABELS.get(c, c)}: {v}" for c, v in zip(out["column"], out["value"])]
    out["direction"] = np.where(out["effect"] > 0, "Raises risk", "Lowers risk")
    return out


def show_value(col, value):
    if col in CODED:
        return CODED[col].get(int(value), str(value))
    if col in NICE_VALUES:
        return NICE_VALUES[col].get(value, value)
    if col == "MonthlyIncome":
        return f"${int(value):,}"
    return str(value)


# --------------------------------------------------------------------------
# Load data
# --------------------------------------------------------------------------
path = find_data_file()
df = None
if path is not None:
    df = load_data(path)
else:
    st.title("Employee attrition risk")
    st.error("The dataset was not found. Put the IBM HR attrition CSV in a folder named "
             "`data` next to this file, or upload it below.")
    uploaded = st.file_uploader("Upload WA_Fn-UseC_-HR-Employee-Attrition.csv", type="csv")
    if uploaded is not None:
        df = load_data(uploaded)
    else:
        st.stop()

bundle = train_model(df)
model, columns = bundle["model"], bundle["columns"]
X_ref = bundle["X_train"]

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("Employee attrition risk")
st.write("See which employees may be at risk of leaving, and what is driving the risk. "
         "Use it to decide **who to talk to first**, not to make decisions about people.")

tab_one, tab_many, tab_insights, tab_about = st.tabs(
    ["Check one employee", "Check many employees", "What the data shows", "About this tool"])


# --------------------------------------------------------------------------
# Defaults and widgets
# --------------------------------------------------------------------------
def default_for(col):
    if col in bundle["cat_cols"]:
        return X_ref[col].mode()[0]
    return int(X_ref[col].median())


DEFAULTS = {c: default_for(c) for c in columns}


def apply_preset():
    values = {**DEFAULTS, **PRESETS[st.session_state["preset"]]}
    for key, val in values.items():
        st.session_state[f"in_{key}"] = val


for c in columns:
    st.session_state.setdefault(f"in_{c}", DEFAULTS[c])


def make_input(col):
    key = f"in_{col}"
    label, help_ = LABELS.get(col, col), HELP.get(col)
    series = df[col]
    if col in bundle["cat_cols"]:
        options = sorted(series.unique())
        return st.selectbox(label, options, key=key, help=help_,
                            format_func=lambda v: NICE_VALUES.get(col, {}).get(v, v))
    if col in CODED:
        options = sorted(CODED[col])
        return st.selectbox(label, options, key=key, help=help_,
                            format_func=lambda v: CODED[col][v])
    if col == "MonthlyIncome":
        return st.number_input(label, int(series.min()), 30000, step=100, key=key, help=help_)
    return st.slider(label, int(series.min()), int(series.max()), key=key, help=help_)


# --------------------------------------------------------------------------
# Tab 1: one employee
# --------------------------------------------------------------------------
with tab_one:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.selectbox("Start from an example", list(PRESETS), key="preset",
                     on_change=apply_preset,
                     help="Fills in the form with a sample profile. You can still change any answer.")
        values = {}
        for group, cols in GROUPS.items():
            with st.expander(group, expanded=(group == "The job")):
                grid = st.columns(2)
                for i, col in enumerate(cols):
                    with grid[i % 2]:
                        values[col] = make_input(col)

    row = pd.DataFrame([values])[columns]
    score = float(model.predict_proba(row)[0, 1])
    level, color, message = band(score)

    with right:
        st.subheader("Result")
        st.markdown(
            f"""
            <div style="border-left:8px solid {color}; background:{color}22;
                        padding:16px 18px; border-radius:6px;">
              <div style="font-size:1.9rem; font-weight:700; color:{color};">{level} risk</div>
              <div style="margin-top:2px;">{message}</div>
              <div style="margin-top:14px; font-size:0.9rem;">Risk score: <b>{score:.0%}</b></div>
              <div style="position:relative; height:12px; background:#8884; border-radius:6px; margin-top:6px;">
                <div style="width:{score*100:.0f}%; height:12px; background:{color}; border-radius:6px;"></div>
                <div title="High-risk cut-off" style="position:absolute; left:{HIGH_CUTOFF*100:.0f}%; top:-3px;
                     width:2px; height:18px; background:#1B2A33;"></div>
              </div>
              <div style="font-size:0.78rem; margin-top:4px; opacity:.75;">
                The dark line marks the high-risk cut-off ({HIGH_CUTOFF:.0%}).</div>
            </div>
            """, unsafe_allow_html=True)
        st.caption("The risk score ranks employees against each other. It is not the exact "
                   "chance that this person will leave.")

        # Warn about inconsistent answers (does not block the result)
        issues = []
        if values["YearsAtCompany"] > values["TotalWorkingYears"]:
            issues.append("Years at this company is higher than total years of experience.")
        if values["YearsInCurrentRole"] > values["YearsAtCompany"]:
            issues.append("Years in current role is higher than years at this company.")
        if values["YearsWithCurrManager"] > values["YearsAtCompany"]:
            issues.append("Years with current manager is higher than years at this company.")
        if values["YearsSinceLastPromotion"] > values["YearsAtCompany"]:
            issues.append("Years since last promotion is higher than years at this company.")
        for msg in issues:
            st.warning(msg + " Check the answers.")

        st.subheader("What is driving this score")
        drivers = explain(bundle, row)
        chart = (alt.Chart(drivers)
                 .mark_bar()
                 .encode(x=alt.X("effect:Q", title="Lowers risk  ←   →  Raises risk"),
                         y=alt.Y("label:N", sort=alt.EncodingSortField("abs", order="descending"),
                                 title=None, axis=alt.Axis(labelLimit=260)),
                         color=alt.Color("direction:N", legend=None,
                                         scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                         range=[HIGH_COLOR, LOW_COLOR])),
                         tooltip=["label", "direction"])
                 .properties(height=240))
        st.altair_chart(chart, width="stretch")
        st.caption("Compared with an average employee. Red bars push the score up, green bars pull it down.")

        with st.expander("Try a change: what if...?"):
            c1, c2 = st.columns(2)
            ot = c1.selectbox("Overtime", ["Keep as is", "No overtime"])
            bt = c2.selectbox("Business travel", ["Keep as is", "Does not travel", "Travels rarely"])
            js = c1.selectbox("Job satisfaction", ["Keep as is", "High", "Very high"])
            wl = c2.selectbox("Work-life balance", ["Keep as is", "Better", "Best"])
            changed = row.copy()
            if ot == "No overtime":
                changed["OverTime"] = "No"
            if bt != "Keep as is":
                changed["BusinessTravel"] = {"Does not travel": "Non-Travel", "Travels rarely": "Travel_Rarely"}[bt]
            if js != "Keep as is":
                changed["JobSatisfaction"] = {"High": 3, "Very high": 4}[js]
            if wl != "Keep as is":
                changed["WorkLifeBalance"] = {"Better": 3, "Best": 4}[wl]
            new_score = float(model.predict_proba(changed)[0, 1])
            st.metric("Risk score with these changes", f"{new_score:.0%}",
                      delta=f"{(new_score - score) * 100:+.0f} points", delta_color="inverse")
            st.caption("This shows how the model's score would move. It does not prove the change "
                       "would stop someone leaving.")


# --------------------------------------------------------------------------
# Tab 2: many employees
# --------------------------------------------------------------------------
with tab_many:
    st.subheader("Score a whole team from a spreadsheet")
    st.write("Upload a CSV with one row per employee. The file needs these columns "
             "(extra columns are ignored):")
    st.code(", ".join(columns), language=None)

    st.download_button("Download a template CSV",
                       X_ref.head(5).to_csv(index=False).encode(),
                       file_name="employee_template.csv", mime="text/csv")

    file = st.file_uploader("Upload your CSV", type="csv", key="batch")
    if file is not None:
        try:
            batch = pd.read_csv(file)
        except Exception:
            batch = None
            st.error("This file could not be read as a CSV. Save it as CSV (comma separated) and try again.")

        missing = [c for c in columns if batch is None or c not in batch.columns]
        if batch is None:
            pass
        elif missing:
            st.error("These columns are missing: " + ", ".join(missing) +
                     ". Download the template above to see the expected format.")
        else:
            data = batch[columns]
            bad = data.isna().any(axis=1)
            if bad.any():
                st.warning(f"{int(bad.sum())} row(s) have empty cells and were skipped "
                           f"(rows: {', '.join(str(i + 2) for i in data.index[bad][:10])}"
                           f"{'...' if bad.sum() > 10 else ''}).")
            ok = data[~bad]
            if ok.empty:
                st.error("No complete rows to score.")
            else:
                scores = model.predict_proba(ok)[:, 1]
                result = batch.loc[ok.index].copy()
                result.insert(0, "Risk score", np.round(scores, 3))
                result.insert(1, "Risk level", [band(s)[0] for s in scores])
                result = result.sort_values("Risk score", ascending=False)

                a, b, c = st.columns(3)
                a.metric("Employees scored", len(result))
                b.metric("High risk", int((result["Risk level"] == "High").sum()))
                c.metric("Medium risk", int((result["Risk level"] == "Medium").sum()))

                st.dataframe(result, width="stretch", hide_index=True,
                             column_config={"Risk score": st.column_config.ProgressColumn(
                                 "Risk score", min_value=0.0, max_value=1.0, format="%.2f")})
                st.download_button("Download results as CSV", result.to_csv(index=False).encode(),
                                   file_name="attrition_risk_scores.csv", mime="text/csv")


# --------------------------------------------------------------------------
# Tab 3: insights
# --------------------------------------------------------------------------
with tab_insights:
    st.subheader("Who left in the dataset")
    d = df.copy()
    d["Left"] = (d["Attrition"] == "Yes").astype(int)
    d["Age group"] = pd.cut(d["Age"], [17, 25, 35, 45, 60], labels=["18-25", "26-35", "36-45", "46-60"])
    d["Years at company"] = pd.cut(d["YearsAtCompany"], [-1, 2, 5, 10, 40],
                                   labels=["0-2", "3-5", "6-10", "11+"])
    d["Monthly income group"] = pd.qcut(d["MonthlyIncome"], 4,
                                        labels=["Lowest quarter", "Second", "Third", "Highest quarter"])
    options = {"Overtime": "OverTime", "Business travel": "BusinessTravel", "Job role": "JobRole",
               "Marital status": "MaritalStatus", "Department": "Department",
               "Age group": "Age group", "Years at company": "Years at company",
               "Monthly income group": "Monthly income group", "Job level": "JobLevel",
               "Stock option level": "StockOptionLevel", "Job satisfaction": "JobSatisfaction",
               "Work-life balance": "WorkLifeBalance"}
    choice = st.selectbox("Compare attrition by", list(options))
    col = options[choice]
    rate = (d.groupby(col, observed=True)["Left"].agg(["mean", "size"]).reset_index())
    rate.columns = [choice, "Attrition rate", "Employees"]
    rate[choice] = rate[choice].astype(str)
    overall = d["Left"].mean()

    bars = alt.Chart(rate).mark_bar(color="#1F6F8B").encode(
        x=alt.X("Attrition rate:Q", axis=alt.Axis(format="%"), title="Share who left"),
        y=alt.Y(f"{choice}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        tooltip=[choice, alt.Tooltip("Attrition rate:Q", format=".1%"), "Employees"])
    line = alt.Chart(pd.DataFrame({"x": [overall]})).mark_rule(strokeDash=[5, 4], color="#C0392B").encode(x="x:Q")
    st.altair_chart(bars + line, width="stretch")
    st.caption(f"Dashed line: overall attrition rate of {overall:.1%} "
               f"({int(d['Left'].sum())} of {len(d):,} employees).")

    st.subheader("How well the model works")
    m = bundle["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Ranking quality (ROC-AUC)", f"{m['ROC-AUC']:.2f}",
              help="Chance that a random leaver gets a higher score than a random stayer. 0.5 = guessing, 1 = perfect.")
    c2.metric("Leavers caught", f"{m['Leavers caught']} of {m['Leavers in test set']}",
              help="Among employees held back for testing, how many who left were flagged high risk.")
    c3.metric("Flagged who really left", f"{m['Precision']:.0%}",
              help=f"Overall attrition is {overall:.0%}, so this is about {m['Precision']/overall:.1f} times better than picking at random.")
    st.caption(f"Measured on {m['Employees in test set']} employees the model never saw "
               f"({m['Flagged']} flagged as high risk). With only {m['Leavers in test set']} leavers "
               "in this test group, treat these numbers as approximate.")


# --------------------------------------------------------------------------
# Tab 4: about
# --------------------------------------------------------------------------
with tab_about:
    st.subheader("How to use this tool")
    st.markdown(
        """
        1. **Check one employee:** answer the questions (or start from an example). The result updates as you go.
        2. **Check many employees:** upload a spreadsheet to score a whole team and download the ranked list.
        3. **What the data shows:** see how attrition differs by group in the dataset behind the model.

        **Reading the result**
        - *High, Medium, Low* describe where the score falls. High means at or above the cut-off chosen in the project (58%).
        - The score is a ranking, not a probability. Use it to decide who to speak to first.
        - The bars show which answers push the score up or down compared with an average employee.
        """)
    st.subheader("Things to keep in mind")
    st.markdown(
        """
        - **The data is fictional** (IBM's sample HR dataset), so this is a demonstration of the method, not a tool for real decisions.
        - **It finds patterns, not causes.** A high score does not mean overtime made someone leave.
        - **Expect false alarms.** About half of the employees flagged as high risk would have stayed anyway.
        - **Never use a score alone** to decide anything about a person, such as promotion, pay or dismissal.
        - The model is a Logistic Regression classifier with class weights; the full process is in the project notebook.
        """)
