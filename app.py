"""
app.py — AI Resume Screener & Candidate Ranking System
Run:  streamlit run app.py
"""

import os
import tempfile
import streamlit as st
import pandas as pd
import google.generativeai as genai

from utils import (
    extract_text,
    extract_candidate_name,
    rank_candidates,
    generate_summary,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: #0f1117; color: #e2e8f0;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
[data-testid="stSidebar"] { background: #161b27 !important; border-right: 1px solid #2d3748; }
[data-testid="stSidebar"] * { color: #cbd5e0 !important; }

.header-banner {
    background: linear-gradient(135deg, #1a1f35 0%, #0d1b2a 50%, #162032 100%);
    border: 1px solid #2d4a6e; border-radius: 16px;
    padding: 2rem 2.5rem; margin-bottom: 2rem; position: relative; overflow: hidden;
}
.header-banner::before {
    content:''; position:absolute; top:-40%; right:-10%;
    width:320px; height:320px;
    background:radial-gradient(circle,rgba(99,179,237,.08) 0%,transparent 70%);
    pointer-events:none;
}
.header-banner h1 { font-size:2.2rem; font-weight:800; letter-spacing:-.5px; color:#e2e8f0; margin:0 0 .5rem 0; }
.header-banner h1 span { color:#63b3ed; }
.header-banner p { color:#718096; font-size:1rem; margin:0; }

.metric-row { display:flex; gap:1rem; margin-bottom:1.5rem; flex-wrap:wrap; }
.metric-card { background:#1a202c; border:1px solid #2d3748; border-radius:12px; padding:1.1rem 1.4rem; flex:1; min-width:140px; }
.metric-card .val { font-size:2rem; font-weight:700; color:#63b3ed; line-height:1; }
.metric-card .lbl { font-size:.78rem; color:#718096; margin-top:.3rem; letter-spacing:.5px; text-transform:uppercase; }

.score-badge { display:inline-block; padding:.25rem .75rem; border-radius:999px; font-weight:700; font-size:.95rem; }
.score-high { background:#1c3a2a; color:#68d391; border:1px solid #2f6a48; }
.score-mid  { background:#3a2e10; color:#f6c878; border:1px solid #6a5010; }
.score-low  { background:#3a1c1c; color:#fc8181; border:1px solid #6a2828; }

.cand-card { background:#1a202c; border:1px solid #2d3748; border-radius:14px; padding:1.5rem 1.8rem; margin-bottom:1.2rem; transition:border-color .2s; }
.cand-card:hover { border-color:#63b3ed; }
.cand-name { font-size:1.15rem; font-weight:700; color:#e2e8f0; margin-bottom:.3rem; }
.cand-rank { font-size:.75rem; color:#718096; text-transform:uppercase; letter-spacing:1px; }

.pill-wrap { display:flex; flex-wrap:wrap; gap:.4rem; margin:.5rem 0; }
.pill { font-size:.75rem; padding:.2rem .65rem; border-radius:999px; font-weight:500; }
.pill-green { background:#1c3a2a; color:#68d391; border:1px solid #2f6a48; }
.pill-red   { background:#3a1c1c; color:#fc8181; border:1px solid #6a2828; }
.pill-blue  { background:#1a2c3a; color:#63b3ed; border:1px solid #2d4a6e; }
.pill-gray  { background:#2d3748; color:#a0aec0; border:1px solid #4a5568; }

.section-title { font-size:.7rem; font-weight:700; text-transform:uppercase; letter-spacing:1.5px; color:#4a5568; margin:.8rem 0 .4rem 0; }
hr.slim { border:none; border-top:1px solid #2d3748; margin:1rem 0; }

[data-testid="stFileUploader"] { background:#1a202c !important; border:1.5px dashed #2d4a6e !important; border-radius:12px !important; padding:1rem !important; }

.stButton > button { background:linear-gradient(135deg,#2b6cb0,#2c5282) !important; color:white !important; border:none !important; border-radius:10px !important; font-weight:600 !important; padding:.55rem 1.8rem !important; }
.stButton > button:hover { opacity:.88 !important; }

[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; }

.resume-text { background:#0d1117; border:1px solid #2d3748; border-radius:10px; padding:1rem 1.2rem; font-family:'Courier New',monospace; font-size:.78rem; color:#a0aec0; max-height:280px; overflow-y:auto; white-space:pre-wrap; word-break:break-word; }

.verdict-box { border-radius:10px; padding:.8rem 1.2rem; font-weight:600; font-size:.95rem; margin-top:.8rem; }
.verdict-green  { background:#1c3a2a; border:1px solid #2f6a48; color:#68d391; }
.verdict-orange { background:#3a2e10; border:1px solid #6a5010; color:#f6c878; }
.verdict-red    { background:#3a1c1c; border:1px solid #6a2828; color:#fc8181; }

.prog-wrap { background:#2d3748; border-radius:999px; height:8px; margin:.4rem 0 .8rem 0; overflow:hidden; }
.prog-fill  { height:100%; border-radius:999px; }

/* ── Chat panel ── */
.chat-panel { background:#161b27; border:1px solid #2d4a6e; border-radius:16px; padding:1.2rem 1.4rem; margin-top:1.5rem; }
.chat-panel-title { font-size:.75rem; font-weight:700; text-transform:uppercase; letter-spacing:1.5px; color:#63b3ed; margin-bottom:1rem; }
.chat-msg-user { background:#1a2c3a; border:1px solid #2d4a6e; border-radius:12px 12px 4px 12px; padding:.7rem 1rem; margin:.5rem 0; color:#e2e8f0; font-size:.88rem; text-align:right; }
.chat-msg-ai   { background:#1a202c; border:1px solid #2d3748; border-radius:12px 12px 12px 4px; padding:.7rem 1rem; margin:.5rem 0; color:#cbd5e0; font-size:.88rem; white-space:pre-wrap; }
.chat-msg-label-user { font-size:.65rem; color:#63b3ed; text-transform:uppercase; letter-spacing:1px; text-align:right; margin-bottom:.2rem; }
.chat-msg-label-ai   { font-size:.65rem; color:#68d391; text-transform:uppercase; letter-spacing:1px; margin-bottom:.2rem; }
.quick-btn-wrap { display:flex; flex-wrap:wrap; gap:.4rem; margin-bottom:.8rem; }
.stTextInput > div > div > input { background:#0d1117 !important; color:#e2e8f0 !important; border:1px solid #2d4a6e !important; border-radius:10px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def score_class(score):
    if score >= 70: return "score-high"
    elif score >= 30: return "score-mid"
    return "score-low"

def progress_color(score):
    if score >= 70: return "#68d391"
    elif score >= 30: return "#f6c878"
    return "#fc8181"

def pills_html(items, css_class):
    if not items:
        return '<span style="color:#4a5568;font-size:.8rem">None detected</span>'
    return "".join(f'<span class="pill {css_class}">{i}</span>' for i in items)

def build_system_prompt(jd_text, row, jd_skills):
    """Build a rich system prompt with full JD + candidate context."""
    matched   = ", ".join(row["Matched Skills"]) or "None"
    missing   = ", ".join(row["Missing Skills"]) or "None"
    all_sk    = ", ".join(row["All Skills"]) or "None"
    score     = row["Match Score (%)"]
    skill_s   = row.get("Skill Score (%)", score)
    sem_s     = row.get("Semantic Score (%)", score)
    jd_sk_str = ", ".join(jd_skills) or "Not detected"

    return f"""You are an expert AI Recruiter and Career Coach integrated into a Resume Screening System.

You have full context of both the Job Description and the Candidate's resume data below.
Always answer based on this data. Be specific, concise, and actionable.

═══════════════════════════════
JOB DESCRIPTION
═══════════════════════════════
{jd_text[:3000]}

JD Required Skills: {jd_sk_str}

═══════════════════════════════
CANDIDATE PROFILE: {row['Candidate']}
═══════════════════════════════
Match Score (Blended): {score:.1f}%
Skill Match Score:     {skill_s:.1f}%
Semantic Score:        {sem_s:.1f}%

Matched Skills:  {matched}
Missing Skills:  {missing}
All Skills:      {all_sk}

Resume Text (excerpt):
{row['Raw Text'][:2000]}

═══════════════════════════════
YOUR ROLE
═══════════════════════════════
Answer recruiter/HR questions about this candidate vs the JD.
You can:
- Summarize candidate strengths and weaknesses
- Explain the match score
- Identify skill gaps and suggest how to fill them
- Give a hiring recommendation with reasoning
- Compare candidate skills to JD requirements
- Suggest interview questions tailored to this candidate
- Estimate candidate suitability for the role

Always be data-driven and reference actual skills from the profile above.

Note: Give response like questions answering in 30 to 50 words max."""


def gemini_chat(api_key, system_prompt, history, user_msg):
    """Send message to Gemini and return response string."""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name="gemini-3.5-flash",
            system_instruction=system_prompt,
        )
        # Build history for Gemini (role: user/model)
        chat_history = []
        for msg in history:
            role = "user" if msg["role"] == "user" else "model"
            chat_history.append({"role": role, "parts": [msg["content"]]})

        chat = model.start_chat(history=chat_history)
        response = chat.send_message(user_msg)
        response = response.text
        response = response.replace("*", "")
        response = response.replace("#", "")
        return response
    except Exception as e:
        return f"⚠️ Gemini API error: {str(e)}"


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
  <h1>AI Resume <span>Screener</span></h1>
  <p>Semantic NLP · Transformer Embeddings · Cosine Similarity · Gemini AI Chat</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📋 Job Description")
    jd_input_mode = st.radio("Input method", ["Paste text", "Upload PDF"], label_visibility="collapsed")

    jd_text = ""
    if jd_input_mode == "Paste text":
        jd_text = st.text_area("Paste the job description", height=200,
            placeholder="Paste full JD here — skills, responsibilities, qualifications…")
    else:
        jd_file = st.file_uploader("Upload JD (PDF)", type=["pdf"], key="jd_upload")
        if jd_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(jd_file.read())
                tmp_path = tmp.name
            jd_text = extract_text(tmp_path)
            os.unlink(tmp_path)
            st.success("JD extracted ✓")

    st.markdown("---")
    st.markdown("### 📄 Resumes")
    resume_files = st.file_uploader("Upload resumes (PDF, multiple allowed)",
        type=["pdf"], accept_multiple_files=True, key="resume_upload")
    if resume_files:
        st.caption(f"{len(resume_files)} file(s) uploaded")

    st.markdown("---")
    st.markdown("### 🤖 Gemini API")
    gemini_key = st.text_input("Gemini API Key", type="password",
        placeholder="AIza…", help="Get free key from aistudio.google.com")
    if gemini_key:
        st.success("API key set ✓")

    st.markdown("---")
    run_btn = st.button("🚀  Screen Candidates", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Empty state
# ─────────────────────────────────────────────────────────────────────────────
if not run_btn and "screening_done" not in st.session_state:
    c1, c2, c3 = st.columns(3)
    for col, icon, title, body in [
        (c1, "🧠", "Transformer Embeddings", "Uses all-MiniLM-L6-v2 for deep semantic vector matching."),
        (c2, "📊", "Cosine Similarity Ranking", "Blended score: 60% skill match + 40% semantic similarity."),
        (c3, "💬", "Gemini AI Chat", "Ask anything about a candidate vs JD — powered by Gemini 1.5 Flash."),
    ]:
        col.markdown(f"""
        <div class="cand-card" style="text-align:center;padding:1.8rem 1.2rem">
          <div style="font-size:2.2rem;margin-bottom:.6rem">{icon}</div>
          <div style="font-weight:700;color:#e2e8f0;margin-bottom:.5rem">{title}</div>
          <div style="color:#718096;font-size:.85rem">{body}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('<div style="text-align:center;color:#4a5568;margin-top:2rem;font-size:.85rem">Upload a JD and resumes in the sidebar, then click <strong style="color:#63b3ed">Screen Candidates</strong>.</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Run screening (only when button is clicked — cache result in session_state)
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    if not jd_text.strip():
        st.error("Please provide a job description before screening.")
        st.stop()
    if not resume_files:
        st.error("Please upload at least one resume PDF.")
        st.stop()

    with st.spinner("Extracting text from resumes…"):
        resumes = []
        for f in resume_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(f.read())
                tmp_path = tmp.name
            raw = extract_text(tmp_path)
            os.unlink(tmp_path)
            name = extract_candidate_name(raw) if raw else f.name.replace(".pdf", "")
            if not raw.strip():
                st.warning(f"Could not extract text from **{f.name}** — skipping.")
                continue
            resumes.append({"name": name, "raw_text": raw, "filename": f.name})

    if not resumes:
        st.error("No readable resumes found.")
        st.stop()

    with st.spinner("Generating embeddings and ranking candidates…"):
        df, jd_skills = rank_candidates(jd_text, resumes)

    # Store in session state — prevents crash on tab/selectbox change
    st.session_state["df"]        = df
    st.session_state["jd_skills"] = jd_skills
    st.session_state["jd_text"]   = jd_text
    st.session_state["screening_done"] = True
    # Reset per-candidate chat history
    st.session_state["chat_histories"] = {idx: [] for idx in df.index}
    st.session_state["gemini_key"] = gemini_key


# ─────────────────────────────────────────────────────────────────────────────
# Results UI (rendered from session state — survives reruns)
# ─────────────────────────────────────────────────────────────────────────────
if st.session_state.get("screening_done"):

    df        = st.session_state["df"]
    jd_skills = st.session_state["jd_skills"]
    jd_text   = st.session_state["jd_text"]
    # Use sidebar key if user updated it, else session key
    active_key = gemini_key or st.session_state.get("gemini_key", "")

    # ── Metrics ──
    top_score  = df["Match Score (%)"].iloc[0]
    avg_score  = df["Match Score (%)"].mean()
    shortlisted = (df["Match Score (%)"] >= 60).sum()

    st.markdown(f"""
    <div class="metric-row">
      <div class="metric-card"><div class="val">{len(df)}</div><div class="lbl">Candidates Screened</div></div>
      <div class="metric-card"><div class="val">{top_score:.0f}%</div><div class="lbl">Top Match Score</div></div>
      <div class="metric-card"><div class="val">{avg_score:.0f}%</div><div class="lbl">Average Score</div></div>
      <div class="metric-card"><div class="val">{shortlisted}</div><div class="lbl">Shortlisted (≥60%)</div></div>
      <div class="metric-card"><div class="val">{len(jd_skills)}</div><div class="lbl">Skills in JD</div></div>
    </div>""", unsafe_allow_html=True)

    tab_rank, tab_detail, tab_jd = st.tabs(["🏆 Ranking", "🔎 Candidate Details", "📋 JD Analysis"])

    # ════════════════════════════════════════════════════════════════
    # TAB 1 — Ranking  +  per-candidate inline chat
    # ════════════════════════════════════════════════════════════════
    with tab_rank:
        st.markdown("#### Candidate Ranking")
        for i, row in df.iterrows():
            score   = row["Match Score (%)"]
            sc      = score_class(score)
            pc      = progress_color(score)
            summary = generate_summary(row, jd_skills)

            # Ranking card
            st.markdown(f"""
            <div class="cand-card">
              <div style="display:flex;justify-content:space-between;align-items:flex-start">
                <div>
                  <div class="cand-rank">Rank #{i}</div>
                  <div class="cand-name">{row['Candidate']}</div>
                </div>
                <div class="score-badge {sc}">{score:.1f}%</div>
              </div>
              <div class="prog-wrap"><div class="prog-fill" style="width:{score}%;background:{pc}"></div></div>
              <div class="section-title">Matched Skills</div>
              <div class="pill-wrap">{pills_html(row['Matched Skills'], 'pill-green')}</div>
              <div class="section-title">Missing Skills</div>
              <div class="pill-wrap">{pills_html(row['Missing Skills'], 'pill-red')}</div>
              <div class="verdict-box verdict-{summary['color']}">{summary['verdict']}</div>
            </div>""", unsafe_allow_html=True)

            # ── Gemini Chat Panel (right-aligned, below each card) ──
            chat_key = f"chat_{i}"
            expand_key = f"expand_{i}"

            # Toggle button
            col_spacer, col_btn = st.columns([3, 1])
            with col_btn:
                if st.button("💬 Ask AI about this candidate", key=f"toggle_{i}", use_container_width=True):
                    st.session_state[expand_key] = not st.session_state.get(expand_key, False)

            if st.session_state.get(expand_key, False):
                st.markdown('<div class="chat-panel">', unsafe_allow_html=True)
                st.markdown(f'<div class="chat-panel-title">🤖 Gemini AI — {row["Candidate"]}</div>', unsafe_allow_html=True)

                if not active_key:
                    st.warning("Enter your Gemini API key in the sidebar to use this feature.")
                else:
                    # Quick prompt buttons
                    st.markdown("**Quick questions:**")
                    quick_prompts = [
                        "Summarize this candidate's strengths",
                        "Why is the match score this value?",
                        "What skills should they learn to improve?",
                        "Suggest 5 interview questions for this candidate",
                        "Give a final hire / no-hire recommendation",
                    ]
                    qcols = st.columns(len(quick_prompts))
                    for qi, (qc, qp) in enumerate(zip(qcols, quick_prompts)):
                        with qc:
                            if st.button(qp, key=f"quick_{i}_{qi}", use_container_width=True):
                                st.session_state[f"quick_input_{i}"] = qp

                    # Chat history display
                    history = st.session_state["chat_histories"].get(i, [])
                    for msg in history:
                        if msg["role"] == "user":
                            st.markdown(f'<div class="chat-msg-label-user">You</div><div class="chat-msg-user">{msg["content"]}</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="chat-msg-label-ai">Gemini AI</div><div class="chat-msg-ai">{msg["content"]}</div>', unsafe_allow_html=True)

                    # Input box
                    prefill = st.session_state.pop(f"quick_input_{i}", "")
                    user_input = st.text_input(
                        "Ask anything about this candidate…",
                        value=prefill,
                        key=f"input_{i}",
                        placeholder="e.g. Is this candidate suitable for a senior ML role?",
                        label_visibility="collapsed",
                    )

                    send_col, clear_col = st.columns([3, 1])
                    with send_col:
                        send = st.button("Send ➤", key=f"send_{i}", use_container_width=True)
                    with clear_col:
                        if st.button("Clear", key=f"clear_{i}", use_container_width=True):
                            st.session_state["chat_histories"][i] = []
                            st.rerun()

                    if send and user_input.strip():
                        system_prompt = build_system_prompt(jd_text, row, jd_skills)
                        with st.spinner("Gemini is thinking…"):
                            ai_reply = gemini_chat(active_key, system_prompt, history, user_input.strip())
                        st.session_state["chat_histories"][i].append({"role": "user",      "content": user_input.strip()})
                        st.session_state["chat_histories"][i].append({"role": "assistant", "content": ai_reply})
                        st.rerun()

                st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════
    # TAB 2 — Candidate Details  (crash-safe: read from session_state)
    # ════════════════════════════════════════════════════════════════
    with tab_detail:
        if len(df) == 0:
            st.info("No candidates to display.")
        else:
            # Use integer index list — safe across reruns
            idx_options = df.index.tolist()
            selected = st.selectbox(
                "Select candidate",
                options=idx_options,
                format_func=lambda i: f"#{i} — {df.loc[i, 'Candidate']}",
                key="detail_select",
            )

            # Pull row safely — no crash even if index shifts
            row     = df.loc[selected]
            summary = generate_summary(row, jd_skills)
            score   = float(row["Match Score (%)"])
            skill_s = float(row.get("Skill Score (%)", score))
            sem_s   = float(row.get("Semantic Score (%)", score))
            matched_count = len(row["Matched Skills"])
            total_jd_skills = matched_count + len(row["Missing Skills"])

            col_a, col_b = st.columns([1, 1])

            with col_a:
                st.markdown(f"""
                <div class="cand-card">
                  <div class="cand-rank">Blended Match Score</div>
                  <div style="font-size:3rem;font-weight:800;color:{progress_color(score)};line-height:1.1">{score:.1f}%</div>
                  <div class="prog-wrap" style="margin-top:.8rem">
                    <div class="prog-fill" style="width:{score}%;background:{progress_color(score)}"></div>
                  </div>
                  <hr class="slim">
                  <div style="display:flex;gap:1rem;margin-bottom:.8rem">
                    <div style="flex:1;background:#0d1117;border:1px solid #2d3748;border-radius:8px;padding:.7rem">
                      <div class="section-title" style="margin-top:0">Skill Match</div>
                      <div style="font-size:1.5rem;font-weight:700;color:#68d391">{skill_s:.1f}%</div>
                      <div style="font-size:.7rem;color:#718096">{matched_count}/{total_jd_skills} skills</div>
                    </div>
                    <div style="flex:1;background:#0d1117;border:1px solid #2d3748;border-radius:8px;padding:.7rem">
                      <div class="section-title" style="margin-top:0">Semantic</div>
                      <div style="font-size:1.5rem;font-weight:700;color:#63b3ed">{sem_s:.1f}%</div>
                      <div style="font-size:.7rem;color:#718096">60% skill + 40% semantic</div>
                    </div>
                  </div>
                  <div class="section-title">AI Recommendation</div>
                  <div class="verdict-box verdict-{summary['color']}">{summary['verdict']}</div>
                </div>""", unsafe_allow_html=True)

            with col_b:
                st.markdown(f"""
                <div class="cand-card" style="height:100%">
                  <div class="section-title">✅ Matched Skills</div>
                  <div class="pill-wrap">{pills_html(row['Matched Skills'], 'pill-green')}</div>
                  <div class="section-title">❌ Missing Skills</div>
                  <div class="pill-wrap">{pills_html(row['Missing Skills'], 'pill-red')}</div>
                  <div class="section-title">🔵 All Detected Skills</div>
                  <div class="pill-wrap">{pills_html(row['All Skills'], 'pill-blue')}</div>
                  <div class="section-title">🔘 Extra Skills (not in JD)</div>
                  <div class="pill-wrap">{pills_html(summary['extra_skills'], 'pill-gray')}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("**Extracted Resume Text**")
            resume_text_safe = row["Raw Text"][:3000].replace("<", "&lt;").replace(">", "&gt;")
            suffix = "…" if len(row["Raw Text"]) > 3000 else ""
            st.markdown(f'<div class="resume-text">{resume_text_safe}{suffix}</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════
    # TAB 3 — JD Analysis
    # ════════════════════════════════════════════════════════════════
    with tab_jd:
        st.markdown("#### Job Description — Required Skills")
        if jd_skills:
            pills_jd = "".join(f'<span class="pill pill-blue">{s}</span>' for s in jd_skills)
            st.markdown(f'<div class="pill-wrap">{pills_jd}</div>', unsafe_allow_html=True)
        else:
            st.info("No skills detected. Consider adding explicit skill names to the JD.")

        st.markdown("<hr class='slim'>", unsafe_allow_html=True)
        st.markdown("**Skills Coverage Across All Candidates**")
        coverage = {s: sum(1 for _, r in df.iterrows() if s in r["All Skills"]) for s in jd_skills}
        if coverage:
            cov_df = pd.DataFrame({"Skill": list(coverage.keys()), "Candidates with Skill": list(coverage.values())}).sort_values("Candidates with Skill", ascending=False)
            st.dataframe(cov_df, use_container_width=True, hide_index=True)

        st.markdown("<hr class='slim'>", unsafe_allow_html=True)
        st.markdown("**Raw JD Text (first 1500 chars)**")
        st.markdown(f'<div class="resume-text">{jd_text[:1500]}</div>', unsafe_allow_html=True)
