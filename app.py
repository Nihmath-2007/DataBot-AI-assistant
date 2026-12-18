import os
import streamlit as st, pandas as pd
from pipeline import run, brief, SYS, MANUAL
from engine import solve, run_sql, run_py

st.set_page_config("DataBot: AI data assistant", layout="wide")
st.title("DataBot: AI data assistant")

with st.sidebar:
    st.header("AI Model Configuration")
    provider = st.selectbox("AI provider", ["gemini", "claude", "ollama"], index=0)

    if provider == "gemini":
        default_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        options = [
            "gemini-3.5-flash-lite (Active Quota - Fast & Reliable)",
            "gemini-3.1-flash-lite (Active Quota - Fast)",
            "gemini-3.6-flash (High Accuracy - Daily Limit 20 Req)",
            "gemini-3.5-flash (Standard Flash)",
            "Custom..."
        ]
        default_idx = 0
        for i, opt in enumerate(options):
            if default_model in opt:
                default_idx = i
                break

        model_choice = st.selectbox("Model", options, index=default_idx)
        if model_choice.startswith("Custom"):
            active_model = st.text_input("Enter model name", value=default_model)
        else:
            active_model = model_choice.split(" ")[0]
        full_provider = f"gemini:{active_model}"

    elif provider == "claude":
        claude_model = st.text_input("Claude Model", value=os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"))
        full_provider = f"claude:{claude_model}"
        if not os.getenv("ANTHROPIC_API_KEY"):
            st.warning("⚠️ ANTHROPIC_API_KEY is not set in .env")

    else:
        ollama_model = st.text_input("Ollama Model", value=os.getenv("OLLAMA_MODEL", "qwen3.5:4b"))
        full_provider = f"ollama:{ollama_model}"

    ctx = st.text_area("Business context (optional)", placeholder="Retail store; goal: increase repeat customers")
    up = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
    st.caption("The AI receives the schema, 5 sample rows, stats and small result tables, never the full dataset. Your original file is never modified.")

T = st.tabs(["Run", "Report", "Charts", "Chat", "Time Saved", "Why DataBot"])

with T[0]:
    if up and st.button("Run Full Analysis", type="primary"):
        df = pd.read_csv(up) if up.name.endswith("csv") else pd.read_excel(up)
        st.session_state.pop("res", None)
        try:
            for ev in run(df, full_provider, ctx):
                if ev["event"] == "start":
                    box = st.status(f"{ev['stage']}: {ev['before']}", expanded=True)
                elif ev["event"] == "done":
                    for a in ev["after"]: box.write("- " + str(a))
                    box.update(label=f"Done: {ev['stage']}", state="complete")
                else:
                    st.session_state["res"] = ev
        except Exception as e:
            st.error(f"Run stopped: {e}. Check your API key / provider settings in .env")
    r = st.session_state.get("res")
    if r:
        st.subheader("How this analysis was done"); st.write(r["summary"])
        st.subheader("Business ideas"); st.markdown(r["insights"])
        if r["unverified"]: st.warning(f"Numbers not found in computed results (verify manually): {r['unverified']}")
        st.download_button("Download cleaned data", r["df"].to_csv(index=False), "cleaned.csv")
    elif not up:
        st.info("Upload a dataset in the sidebar, then click Run Full Analysis.")

r = st.session_state.get("res")
with T[1]:
    if r:
        st.download_button("Download report (Markdown)", r["md"], "report.md")
        st.download_button("Download report (HTML with charts)", r["html"], "report.html")
        st.markdown(r["md"])
with T[2]:
    if r:
        for f, note in r["S"]["figs"]:
            st.plotly_chart(f, use_container_width=True); st.caption(note)
        for n, q, t in r["S"]["tables"]:
            st.markdown(f"**{n}**"); st.code(q, "sql"); st.dataframe(t)
with T[3]:
    if r:
        q = st.text_input("Ask a follow-up (say 'chart' for a plot)")
        if q and st.button("Ask"):
            kind = "python" if any(w in q.lower() for w in ("chart", "plot", "graph")) else "sql"
            task = f"{brief(r['df'])}\nTable: data (SQLite; use SQLite syntax: strftime for dates, no DATE_TRUNC or ILIKE). Question: {q}\nReturn one ```{kind} block." + (" Put Plotly figures in a list `figs`." if kind == "python" else "")
            runner = (lambda c: run_py(c, r["df"])) if kind == "python" else (lambda c: run_sql(r["con"], c))
            errs = []
            code, res, _ = solve(full_provider, SYS, task, kind, runner, errs)
            if code:
                st.code(code, kind)
                if kind == "sql": st.dataframe(res)
                else:
                    st.text(res[1])
                    for f in res[0].get("figs", []): st.plotly_chart(f)
                if errs: st.caption(f"Auto-fixed {len(errs)} error(s)")
            else: st.error("Could not produce working code. Try rephrasing.")
    else: st.info("Run an analysis first.")
with T[4]:
    if r:
        rows = [{"Stage": x["stage"], "Actual (sec)": x["seconds"], "Manual estimate (min)": MANUAL.get(x["stage"], 20)} for x in r["log"]]
        ed = st.data_editor(pd.DataFrame(rows), disabled=["Stage", "Actual (sec)"])
        a, m = ed["Actual (sec)"].sum(), ed["Manual estimate (min)"].sum() * 60
        st.metric("Estimated time saved", f"{(m - a) / 60:.0f} min", f"about {m / max(a, 1):.0f}x faster (estimate, edit assumptions above)")
        st.caption("Manual times are assumptions, not measurements. Treat the ratio as an estimate.")
with T[5]:
    st.table(pd.DataFrame({"": ["Scope", "Execution", "Errors", "Numbers", "Transparency", "Reuse"],
        "Normal AI code": ["One snippet per question", "You copy and run it", "You debug manually", "May be guessed", "No stage record", "Lost in chat"],
        "DataBot": ["Full pipeline to report", "Runs the code itself", "Auto-fixes up to 3 times", "Cross-checked against results", "Narrates each stage + log", "Downloadable report + SQL appendix"]}))
    if r:
        L = r["log"]
        st.write(f"Live evidence: {len(r['S']['tables'])} queries executed, {sum(len(x['errors']) for x in L)} errors auto-handled, "
                 f"{len(r['S']['figs'])} charts, {len(r['unverified'])} numbers flagged for manual checking.")
