import streamlit as st
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ─── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CareerLens · AI Job Recommender",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface2: #1a1a25;
    --border: #2a2a3a;
    --accent: #6c63ff;
    --accent2: #ff6b9d;
    --accent3: #00d4aa;
    --text: #e8e8f0;a
    --muted: #7a7a9a;
    --gold: #ffd166;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: 
        radial-gradient(ellipse 80% 50% at 20% 10%, rgba(108,99,255,0.12) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 80% 80%, rgba(0,212,170,0.08) 0%, transparent 50%),
        var(--bg) !important;
}

[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stSidebar"] { background: var(--surface) !important; }

.block-container {
    max-width: 1100px !important;
    padding: 2rem 2rem 4rem !important;
}

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 3.5rem 0 2.5rem;
    position: relative;
}
.hero-badge {
    display: inline-block;
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--accent3);
    border: 1px solid rgba(0,212,170,0.3);
    padding: 0.3rem 1rem;
    border-radius: 100px;
    margin-bottom: 1.5rem;
    background: rgba(0,212,170,0.05);
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.5rem, 6vw, 4rem);
    font-weight: 800;
    line-height: 1.1;
    background: linear-gradient(135deg, #e8e8f0 30%, var(--accent) 70%, var(--accent2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 1rem;
}
.hero p {
    color: var(--muted);
    font-size: 1.05rem;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.7;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.8rem;
    margin-bottom: 1.2rem;
    transition: border-color 0.3s;
}
.card:hover { border-color: rgba(108,99,255,0.4); }

.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Inputs ── */
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-testid="stSelectbox"] select {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    transition: border-color 0.2s !important;
}
div[data-testid="stTextInput"] input:focus,
div[data-testid="stTextArea"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(108,99,255,0.15) !important;
}

div[data-testid="stMultiSelect"] > div {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
}

label[data-testid="stWidgetLabel"] p,
div[data-testid="stMarkdownContainer"] p {
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Button ── */
div[data-testid="stButton"] button {
    width: 100%;
    padding: 0.85rem 2rem !important;
    background: linear-gradient(135deg, var(--accent), #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.05em !important;
    cursor: pointer !important;
    transition: all 0.3s !important;
    box-shadow: 0 4px 20px rgba(108,99,255,0.35) !important;
    margin-top: 0.5rem !important;
}
div[data-testid="stButton"] button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(108,99,255,0.5) !important;
}

/* ── Results ── */
.result-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--text);
    margin: 2rem 0 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}

.job-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 1.2rem;
    transition: all 0.3s;
    position: relative;
    overflow: hidden;
}
.job-card::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: linear-gradient(180deg, var(--accent), var(--accent2));
    border-radius: 3px 0 0 3px;
}
.job-card:hover {
    border-color: rgba(108,99,255,0.5);
    transform: translateX(4px);
    background: var(--surface2);
}
.job-card.top { border-color: rgba(255,209,102,0.3); }
.job-card.top::before { background: linear-gradient(180deg, var(--gold), #ff9f43); }

.job-rank {
    font-family: 'DM Mono', monospace;
    font-size: 1.3rem;
    font-weight: 500;
    color: var(--muted);
    min-width: 2rem;
    text-align: center;
}
.job-rank.gold { color: var(--gold); }

.job-info { flex: 1; }
.job-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 0.2rem;
}
.job-category {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.job-score {
    text-align: right;
}
.score-bar-wrap {
    width: 80px;
    height: 4px;
    background: var(--surface2);
    border-radius: 100px;
    overflow: hidden;
    margin-bottom: 0.4rem;
}
.score-bar { height: 100%; border-radius: 100px; }
.score-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
}

/* ── Pills ── */
.pill-wrap { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.8rem; }
.pill {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    padding: 0.25rem 0.75rem;
    border-radius: 100px;
    border: 1px solid var(--border);
    color: var(--muted);
    background: var(--surface2);
    letter-spacing: 0.05em;
}
.pill.active { border-color: var(--accent); color: var(--accent); background: rgba(108,99,255,0.1); }

/* ── Stats row ── */
.stat-row {
    display: flex; gap: 1rem; margin-bottom: 1.5rem;
}
.stat-box {
    flex: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.stat-num {
    font-family: 'Syne', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-lbl {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

/* ── Slider ── */
div[data-testid="stSlider"] .stSlider { color: var(--accent) !important; }

/* ── Tags for multiselect ── */
span[data-baseweb="tag"] {
    background: rgba(108,99,255,0.2) !important;
    border: 1px solid rgba(108,99,255,0.4) !important;
    border-radius: 6px !important;
}
</style>
""", unsafe_allow_html=True)


# ─── Training Data ─────────────────────────────────────────────────────────────
@st.cache_resource
def build_model():
    data = [
        # Software Engineering
        ("python java oop algorithms data structures backend api rest computer science engineering",      "Software Engineer"),
        ("javascript typescript react nodejs frontend html css web development ui ux",                    "Frontend Developer"),
        ("python tensorflow keras deep learning neural networks ai ml computer vision",                   "ML Engineer"),
        ("devops docker kubernetes aws cloud ci cd linux bash scripting infrastructure",                  "DevOps Engineer"),
        ("android ios swift kotlin mobile app development ui flutter dart",                              "Mobile Developer"),
        ("sql postgresql mongodb database design query optimization data warehouse etl",                  "Database Administrator"),
        ("cybersecurity penetration testing network security ethical hacking cryptography firewall",      "Cybersecurity Analyst"),
        ("unity c# game development 3d physics rendering opengl gameplay programming",                   "Game Developer"),
        ("microservices spring boot java enterprise distributed systems backend architecture",            "Backend Developer"),
        ("ux figma user research wireframing prototyping accessibility design thinking",                 "UX Designer"),

        # Data / Analytics
        ("python r statistics data analysis pandas numpy matplotlib seaborn tableau",                    "Data Analyst"),
        ("machine learning sklearn feature engineering model deployment mlops python statistics",         "Data Scientist"),
        ("hadoop spark kafka big data pipeline streaming real time analytics cloud",                     "Data Engineer"),
        ("power bi tableau excel business intelligence reporting dashboards kpi metrics",                 "BI Analyst"),
        ("a b testing product analytics funnel conversion growth experimentation sql",                   "Product Analyst"),

        # Finance & Business
        ("finance accounting excel financial modeling valuation dcf cfa cpa audit",                      "Financial Analyst"),
        ("investment banking m&a equity research portfolio management bloomberg trading",                "Investment Banker"),
        ("risk management actuarial statistics insurance probability stochastic modeling",               "Actuary"),
        ("product management roadmap agile scrum stakeholder requirements user stories kpi",             "Product Manager"),
        ("business analysis requirements gathering process improvement bpmn stakeholders",              "Business Analyst"),
        ("supply chain logistics operations procurement inventory erp sap lean six sigma",              "Operations Manager"),
        ("marketing seo digital campaigns analytics content social media brand strategy",               "Digital Marketer"),
        ("sales crm b2b negotiation pipeline revenue account management hubspot",                       "Sales Manager"),

        # Healthcare & Science
        ("biology chemistry lab research molecular genetics pcr microscopy clinical trials",             "Research Scientist"),
        ("healthcare nursing medicine patient care clinical ehr hospital diagnosis treatment",           "Healthcare Analyst"),
        ("bioinformatics genomics python r sequence alignment computational biology",                   "Bioinformatician"),
        ("environmental science gis remote sensing ecology sustainability climate data",                "Environmental Scientist"),

        # Creative & Communication
        ("writing content journalism editing communication storytelling media publishing",               "Content Writer"),
        ("graphic design photoshop illustrator branding typography visual identity print",              "Graphic Designer"),
        ("video editing premiere after effects motion graphics youtube production filming",             "Video Producer"),
        ("teaching curriculum education instructional design e-learning pedagogy training",             "Instructional Designer"),
        ("law legal research contracts compliance regulatory policy litigation",                        "Legal Analyst"),
        ("consulting strategy problem solving frameworks client management mckinsey bain",              "Management Consultant"),
        ("hr recruitment talent acquisition onboarding payroll organizational culture",                 "HR Specialist"),

        # Engineering (non-software)
        ("mechanical engineering cad solidworks thermodynamics manufacturing design autocad",           "Mechanical Engineer"),
        ("electrical engineering circuits embedded systems pcb fpga signal processing",                "Electrical Engineer"),
        ("civil engineering structural design construction project management surveying",               "Civil Engineer"),
        ("chemical engineering process simulation thermodynamics reaction kinetics plant design",      "Chemical Engineer"),
    ]

    texts, labels = zip(*data)
    le = LabelEncoder()
    y = le.fit_transform(labels)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,
            sublinear_tf=True,
            min_df=1
        )),
        ('clf', LogisticRegression(
            C=5.0,
            max_iter=1000,
            solver='lbfgs',
            random_state=42
        ))
    ])
    pipeline.fit(texts, y)
    return pipeline, le


# ─── Category mapping ──────────────────────────────────────────────────────────
JOB_CATEGORIES = {
    "Software Engineer": "Engineering", "Frontend Developer": "Engineering",
    "ML Engineer": "AI / ML", "DevOps Engineer": "Engineering",
    "Mobile Developer": "Engineering", "Database Administrator": "Engineering",
    "Cybersecurity Analyst": "Security", "Game Developer": "Engineering",
    "Backend Developer": "Engineering", "UX Designer": "Design",
    "Data Analyst": "Data", "Data Scientist": "Data",
    "Data Engineer": "Data", "BI Analyst": "Data",
    "Product Analyst": "Product", "Financial Analyst": "Finance",
    "Investment Banker": "Finance", "Actuary": "Finance",
    "Product Manager": "Product", "Business Analyst": "Business",
    "Operations Manager": "Business", "Digital Marketer": "Marketing",
    "Sales Manager": "Business", "Research Scientist": "Science",
    "Healthcare Analyst": "Healthcare", "Bioinformatician": "Science",
    "Environmental Scientist": "Science", "Content Writer": "Creative",
    "Graphic Designer": "Creative", "Video Producer": "Creative",
    "Instructional Designer": "Education", "Legal Analyst": "Legal",
    "Management Consultant": "Consulting", "HR Specialist": "HR",
    "Mechanical Engineer": "Engineering", "Electrical Engineer": "Engineering",
    "Civil Engineer": "Engineering", "Chemical Engineer": "Engineering",
}

SCORE_COLORS = ["#6c63ff", "#8b5cf6", "#a78bfa", "#c4b5fd", "#ddd6fe"]


# ─── App ───────────────────────────────────────────────────────────────────────
def main():
    pipeline, le = build_model()

    # Hero
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">✦ AI-Powered Career Intelligence</div>
        <h1>Find Your Perfect<br>Career Match</h1>
        <p>Tell us about yourself and our model will surface the roles most aligned with your profile — instantly.</p>
    </div>
    """, unsafe_allow_html=True)

    # Stats
    st.markdown("""
    <div class="stat-row">
        <div class="stat-box"><div class="stat-num">38</div><div class="stat-lbl">Job Roles</div></div>
        <div class="stat-box"><div class="stat-num">TF-IDF</div><div class="stat-lbl">Vectorizer</div></div>
        <div class="stat-box"><div class="stat-num">LR</div><div class="stat-lbl">ML Model</div></div>
        <div class="stat-box"><div class="stat-num">∞</div><div class="stat-lbl">Possibilities</div></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Input Section ──────────────────────────────────────────────────────────
    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left:
        st.markdown('<div class="card"><div class="card-title">⬡ Technical Skills</div>', unsafe_allow_html=True)
        skills = st.text_area(
            "List your skills (comma-separated or free text)",
            placeholder="e.g., Python, Machine Learning, SQL, Data Visualization, TensorFlow...",
            height=110,
            label_visibility="collapsed"
        )

        popular_skills = ["Python", "JavaScript", "SQL", "React", "ML/AI", "Java", "Docker", "R", "AWS", "C++"]
        sel_skills = st.multiselect("Quick-add popular skills:", popular_skills, label_visibility="visible")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card"><div class="card-title">◈ Education & Background</div>', unsafe_allow_html=True)
        education = st.selectbox(
            "Highest qualification",
            ["High School", "Bachelor's in CS/Engineering", "Bachelor's in Science",
             "Bachelor's in Business/Commerce", "Bachelor's in Arts/Humanities",
             "Master's in CS/Engineering", "Master's in Data Science / AI",
             "MBA", "PhD", "Bootcamp Graduate", "Self-taught"],
            label_visibility="collapsed"
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="card"><div class="card-title">◇ Interests & Passions</div>', unsafe_allow_html=True)
        interests = st.text_area(
            "What are you passionate about?",
            placeholder="e.g., building products, analyzing data, creative design, helping people, solving complex problems...",
            height=110,
            label_visibility="collapsed"
        )
        interest_tags = ["Problem Solving", "Creativity", "People & Communication",
                         "Research", "Leadership", "Technology", "Finance", "Teaching"]
        sel_interests = st.multiselect("Quick-add interests:", interest_tags, label_visibility="visible")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card"><div class="card-title">◉ Experience Level</div>', unsafe_allow_html=True)
        exp = st.select_slider(
            "Years of experience",
            options=["Student / Fresher", "0-1 yr", "1-3 yrs", "3-5 yrs", "5+ yrs"],
            value="Student / Fresher",
            label_visibility="collapsed"
        )
        top_n = st.slider("Number of recommendations", 3, 10, 5, label_visibility="visible")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Recommend Button ───────────────────────────────────────────────────────
    _, btn_col, _ = st.columns([1, 2, 1])
    with btn_col:
        recommend = st.button("✦ Generate My Career Matches", use_container_width=True)

    # ── Results ───────────────────────────────────────────────────────────────
    if recommend:
        all_skills = skills + " " + " ".join(sel_skills)
        all_interests = interests + " " + " ".join(sel_interests)

        if not all_skills.strip() and not all_interests.strip():
            st.warning("Please enter at least some skills or interests to get recommendations.")
            return

        # Build input text
        edu_map = {
            "Bachelor's in CS/Engineering": "computer science engineering programming algorithms",
            "Bachelor's in Science": "science mathematics physics chemistry biology research",
            "Bachelor's in Business/Commerce": "business finance accounting management economics",
            "Bachelor's in Arts/Humanities": "writing communication media arts design humanities",
            "Master's in CS/Engineering": "advanced engineering software systems research computer science",
            "Master's in Data Science / AI": "machine learning deep learning statistics data science ai research",
            "MBA": "business strategy management finance leadership consulting",
            "PhD": "research academia scientific writing analysis methodology",
            "Bootcamp Graduate": "programming web development frontend backend javascript python",
            "Self-taught": "independent learning programming projects github portfolio",
            "High School": "",
        }
        edu_text = edu_map.get(education, "")
        query = f"{all_skills} {all_interests} {edu_text} {exp}".lower().strip()

        probs = pipeline.predict_proba([query])[0]
        top_idx = np.argsort(probs)[::-1][:top_n]
        top_jobs = [(le.classes_[i], probs[i]) for i in top_idx]

        st.markdown('<div class="result-header">🎯 Your Career Matches</div>', unsafe_allow_html=True)

        for rank, (job, score) in enumerate(top_jobs, 1):
            pct = int(score * 100)
            color = SCORE_COLORS[min(rank - 1, len(SCORE_COLORS) - 1)]
            cat = JOB_CATEGORIES.get(job, "General")
            top_cls = "top" if rank == 1 else ""
            rank_cls = "gold" if rank == 1 else ""
            crown = "👑" if rank == 1 else str(rank)

            st.markdown(f"""
            <div class="job-card {top_cls}">
                <div class="job-rank {rank_cls}">{crown}</div>
                <div class="job-info">
                    <div class="job-title">{job}</div>
                    <div class="job-category">{cat}</div>
                </div>
                <div class="job-score">
                    <div class="score-bar-wrap">
                        <div class="score-bar" style="width:{min(pct*2, 100)}%; background: linear-gradient(90deg, {color}, {color}aa);"></div>
                    </div>
                    <div class="score-label">{pct}% match</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Summary insights
        st.markdown("<hr/>", unsafe_allow_html=True)
        categories_found = list(dict.fromkeys([JOB_CATEGORIES.get(j, "General") for j, _ in top_jobs]))
        pills_html = "".join([f'<span class="pill active">{c}</span>' for c in categories_found])
        top_job_name = top_jobs[0][0]
        top_pct = int(top_jobs[0][1] * 100)

        st.markdown(f"""
        <div class="card">
            <div class="card-title">◈ Profile Insights</div>
            <p style="color:var(--muted); font-size:0.9rem; line-height:1.7;">
                Your profile has the strongest alignment with <strong style="color:var(--text)">{top_job_name}</strong>
                at <strong style="color:var(--accent)">{top_pct}% confidence</strong>.
                Based on your background in <em>{education}</em>, the model detected signal across
                <strong style="color:var(--text)">{len(categories_found)}</strong> career domains.
            </p>
            <div class="pill-wrap">{pills_html}</div>
        </div>
        """, unsafe_allow_html=True)

        # Tips
        st.markdown(f"""
        <div class="card">
            <div class="card-title">✦ Next Steps</div>
            <p style="color:var(--muted); font-size:0.88rem; line-height:1.8;">
                • Explore job postings for <strong style="color:var(--text)">{top_job_name}</strong> on LinkedIn, Naukri, or Internshala<br/>
                • Build 2-3 portfolio projects that directly showcase your top skills<br/>
                • Add missing keywords to your resume for each target role<br/>
                • Connect with professionals in your top 3 matched domains
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="text-align:center; padding: 3rem 0; color: var(--muted);">
            <div style="font-size:3rem; margin-bottom:1rem; opacity:0.4;">◈</div>
            <div style="font-family:'DM Mono',monospace; font-size:0.8rem; letter-spacing:0.15em; text-transform:uppercase;">
                Fill in your profile and click Generate to see results
            </div>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

