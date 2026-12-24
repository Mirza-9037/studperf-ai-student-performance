"""StudPerf Intelligence — a focused student-performance workspace."""
import streamlit as st

st.set_page_config(page_title="StudPerf Intelligence", page_icon=":material/school:", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--ink:#171717;--muted:#77736f;--line:#e9e6e2;--paper:#fbfaf8;--red:#9f2d32}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:var(--paper)} [data-testid="stHeader"]{background:rgba(251,250,248,.92)}
.block-container{max-width:1180px;padding-top:2.2rem;padding-bottom:4rem}
h1,h2,h3{font-family:'Manrope',sans-serif!important;letter-spacing:-.045em!important;color:#171717!important}
h1{font-size:2.35rem!important;font-weight:700!important} h2{font-size:1.45rem!important;font-weight:700!important} h3{font-size:1.05rem!important;font-weight:700!important}
p,label,[data-testid="stCaptionContainer"]{color:#625f5b}
[data-testid="stSidebar"]{background:#f2f0ed;border-right:1px solid #e7e3df}
[data-testid="stSidebarNav"]{padding-top:.5rem}
[data-testid="stSidebarNav"] a{border-radius:8px;padding:.48rem .7rem}
[data-testid="stSidebarNav"] a[aria-current="page"]{background:#e8dfdc;color:#76272b;font-weight:700}
.stButton>button,.stFormSubmitButton>button{border-radius:7px;border:1px solid #171717;background:#171717;color:white;font-weight:600;padding:.55rem 1.15rem;min-height:2.65rem}
.stButton>button:hover,.stFormSubmitButton>button:hover{background:#383330;border-color:#383330;color:white}
div[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:9px;padding:1rem 1.1rem}
div[data-testid="stMetricLabel"]{color:#77736f;font-size:.78rem}
div[data-testid="stMetricValue"]{font-family:'Manrope',sans-serif;font-weight:700}
[data-testid="stForm"]{background:#fff;border:1px solid var(--line);border-radius:10px;padding:1.25rem}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:8px;background:#fff}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:8px}
hr{border-color:var(--line)} .stProgress>div>div>div{background:#9f2d32}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div{border-radius:7px}
.small-eyebrow{text-transform:uppercase;letter-spacing:.14em;font-size:.68rem;font-weight:700;color:#9f2d32;margin-bottom:.55rem}
.lead-copy{color:#6c6863;font-size:1.02rem;max-width:680px;line-height:1.65}
</style>
""", unsafe_allow_html=True)
st.sidebar.markdown("### STUDPERF")
st.sidebar.caption("STUDENT PERFORMANCE LAB")
st.sidebar.markdown("---")
workspace=[st.Page("app/pages/dashboard.py",title="Overview",icon=":material/space_dashboard:",default=True),st.Page("app/pages/prediction.py",title="Make a prediction",icon=":material/arrow_forward:")]
research=[st.Page("app/pages/analytics.py",title="Student insights",icon=":material/insights:"),st.Page("app/pages/model_comparison.py",title="Model evaluation",icon=":material/query_stats:"),st.Page("app/pages/clustering.py",title="Behavior groups",icon=":material/hub:"),st.Page("app/pages/project_info.py",title="Project notes",icon=":material/menu_book:")]
st.navigation({"WORKSPACE":workspace,"RESEARCH":research}).run()
