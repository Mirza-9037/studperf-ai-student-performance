"""Input widgets for the student features. Ranges and codes follow Dataset/extracted/student.txt."""

import streamlit as st

YES_NO = ["no", "yes"]
JOBS = ["other", "services", "at_home", "teacher", "health"]
SCALE = "1 = very low, 5 = very high"

# name: (label, options list OR (min, max, default), help text)
FIELDS = {
    "school": ("School", ["GP", "MS"], "GP = Gabriel Pereira, MS = Mousinho da Silveira"),
    "sex": ("Sex", ["F", "M"], None),
    "age": ("Age", (15, 22, 17), None),
    "address": ("Home address", ["U", "R"], "U = urban, R = rural"),
    "famsize": ("Family size", ["GT3", "LE3"], "GT3 = more than 3, LE3 = 3 or fewer"),
    "Pstatus": ("Parents live", ["T", "A"], "T = together, A = apart"),
    "Medu": ("Mother's education", (0, 4, 2), "0 = none, 4 = higher education"),
    "Fedu": ("Father's education", (0, 4, 2), "0 = none, 4 = higher education"),
    "Mjob": ("Mother's job", JOBS, None),
    "Fjob": ("Father's job", JOBS, None),
    "reason": ("Reason for school choice", ["course", "home", "reputation", "other"], None),
    "guardian": ("Guardian", ["mother", "father", "other"], None),
    "traveltime": ("Travel time", (1, 4, 1), "1 = under 15 min, 2 = 15-30 min, 3 = 30-60 min, 4 = over 1 hour"),
    "studytime": ("Weekly study time", (1, 4, 2), "1 = under 2 h, 2 = 2-5 h, 3 = 5-10 h, 4 = over 10 h"),
    "failures": ("Past class failures", (0, 3, 0), None),
    "schoolsup": ("School support", YES_NO, None),
    "famsup": ("Family support", YES_NO, None),
    "paid": ("Paid extra classes", YES_NO, None),
    "activities": ("Extra activities", YES_NO, None),
    "nursery": ("Attended nursery", YES_NO, None),
    "higher": ("Wants higher education", YES_NO[::-1], None),
    "internet": ("Internet at home", YES_NO[::-1], None),
    "romantic": ("In a relationship", YES_NO, None),
    "famrel": ("Family relationship quality", (1, 5, 4), "1 = very bad, 5 = excellent"),
    "freetime": ("Free time after school", (1, 5, 3), SCALE),
    "goout": ("Going out with friends", (1, 5, 3), SCALE),
    "Dalc": ("Workday alcohol use", (1, 5, 1), SCALE),
    "Walc": ("Weekend alcohol use", (1, 5, 2), SCALE),
    "health": ("Health", (1, 5, 4), "1 = very bad, 5 = very good"),
    "absences": ("Absences", (0, 93, 2), None),
    "G1": ("First period grade (G1)", (0, 20, 11), None),
    "G2": ("Second period grade (G2)", (0, 20, 11), None),
}


def input_form(names: list[str], key: str, button: str):
    """Show a form for the given features. Return the values after submit, else None."""
    values = {}
    with st.form(key):
        columns = st.columns(3)
        for index, name in enumerate(names):
            label, spec, hint = FIELDS[name]
            with columns[index % 3]:
                if isinstance(spec, list):
                    values[name] = st.selectbox(label, spec, help=hint, key=f"{key}_{name}")
                else:
                    low, high, default = spec
                    values[name] = st.number_input(label, low, high, default, help=hint, key=f"{key}_{name}")
        submitted = st.form_submit_button(button, type="primary")
    return values if submitted else None
