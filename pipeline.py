import json, re, time, sqlite3
from llm import ask_llm
from engine import solve, run_py, run_sql, extract

SYS = ("You are DataBot, an expert data assistant. Use ONLY the columns provided; never invent columns or numbers. "
       "Reply with short reasoning plus exactly the code block asked for. Python may use only df, pd, np, px (no imports).")
MANUAL = {"Understand": 20, "Clean": 30, "SQL Explore": 40, "Analyse": 30, "Visualise": 30, "Insights": 30, "Report": 20}

def profile(df):
    return {"rows": len(df), "cols": len(df.columns), "duplicates": int(df.duplicated().sum()),
            "columns": {c: {"dtype": str(df[c].dtype), "nulls": int(df[c].isna().sum()), "unique": int(df[c].nunique())} for c in df.columns}}

def brief(df):
    return (json.dumps(profile(df)) + "\nSAMPLE:\n" + df.head(5).to_csv(index=False)
            + "\nSTATS:\n" + df.describe(include="all").iloc[:, :15].to_csv())

def jparse(t):
    cleaned = re.sub(r"^```(?:json)?\s*", "", t.strip(), flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())
    match = re.search(r"[\[{].*[\]}]", cleaned, re.S)
    if match:
        return json.loads(match.group(0))
    return json.loads(cleaned)

def run(df0, provider, ctx=""):
    log, errs, S = [], [], {"figs": [], "tables": [], "findings": ""}
    def end(name, t0, after, **kw):
        log.append({"stage": name, "seconds": round(time.time() - t0, 1), "after": [str(a) for a in after], "errors": list(errs)})
        errs.clear()
        return {"event": "done", "stage": name, "after": after, **kw}

    # 1 UNDERSTAND
    t = time.time(); b = brief(df0)
    yield {"event": "start", "stage": "Understand", "before": "Profiling columns, types, nulls, duplicates and asking the AI what this dataset is about."}
    try:
        info = jparse(ask_llm(SYS, f"Context: {ctx}\n{b}\nReturn JSON only: {{\"domain\": str, \"summary\": str, \"questions\": [5 strings]}}", provider))
    except Exception as e:
        info = {"domain": "unknown", "summary": "AI summary unavailable: " + str(e)[:120], "questions": []}
    p = profile(df0)
    yield end("Understand", t, [f"{p['rows']:,} rows x {p['cols']} columns, {p['duplicates']} duplicate rows",
              f"Missing cells: {int(df0.isna().sum().sum())}", f"Domain: {info.get('domain')}", info.get("summary", "")] +
              [f"Question: {q}" for q in info.get("questions", [])[:5]])

    # 2 CLEAN (works on a copy, original never changed)
    t = time.time()
    yield {"event": "start", "stage": "Clean", "before": "Asking the AI for cleaning code (duplicates, types, text, nulls) and applying it to a COPY."}
    code, res, _ = solve(provider, SYS, f"Context: {ctx}\n{b}\nWrite pandas code that cleans df in place: drop duplicates, fix dtypes (parse dates), "
        "strip/standardise text, handle nulls sensibly, fix only clear outliers. Keep final result in df. Print one line per change.", "python", lambda c: run_py(c, df0), errs)
    df, out = (res[0]["df"], res[1]) if res and hasattr(res[0].get("df"), "columns") else (df0.drop_duplicates(), "AI cleaning failed; only dropped duplicates.")
    yield end("Clean", t, [f"Rows: {len(df0):,} -> {len(df):,}", f"Missing cells: {int(df0.isna().sum().sum())} -> {int(df.isna().sum().sum())}"] + out.strip().splitlines()[:8])

    # 3 SQL EXPLORE
    t = time.time(); b2 = brief(df); con = sqlite3.connect(":memory:", check_same_thread=False); df.to_sql("data", con, index=False)
    yield {"event": "start", "stage": "SQL Explore", "before": "AI writes 5 read-only SQLite queries (KPIs, segments, trend, breakdown); failed queries are auto-fixed."}
    try:
        items = jparse(ask_llm(SYS, f"Context: {ctx}\n{b2}\nTable: data (SQLite; use SQLite syntax: strftime for dates, no DATE_TRUNC or ILIKE). Return JSON list of 5 objects {{\"title\": str, \"sql\": str}} "
                               "covering KPIs, top/bottom segments, a trend and a breakdown. SELECT only.", provider))
    except Exception as e:
        items = []; errs.append({"error": str(e)[:200]})
    for it in items[:5]:
        q = it.get("sql", "")
        for _ in range(3):
            try:
                S["tables"].append((it.get("title", "Query"), q, run_sql(con, q))); break
            except Exception as e:
                errs.append({"kind": "sql", "error": str(e)[:200]})
                q = extract(ask_llm(SYS, f"Fix this SQLite SQL on table data (use SQLite syntax). Error: {e}\n```sql\n{q}\n```\nReturn one ```sql block.", provider), "sql") or q
    yield end("SQL Explore", t, [f"{len(S['tables'])} of {len(items[:5])} queries succeeded"] + [f"{x[0]} ({len(x[2])} rows)" for x in S["tables"]])

    # 4 ANALYSE
    t = time.time()
    yield {"event": "start", "stage": "Analyse", "before": "Running pandas analysis: correlations, trends, top segments."}
    code, res, _ = solve(provider, SYS, f"{b2}\nWrite pandas code that PRINTS key findings: top 5 numeric correlations, a trend over time if a date column exists, "
        "top segments by the main metric, and notable stats. Print clear numbers.", "python", lambda c: run_py(c, df), errs)
    S["findings"] = res[1] if res else "Analysis step failed."
    yield end("Analyse", t, S["findings"].strip().splitlines()[:8] or ["No output"])

    # 5 VISUALISE
    t = time.time()
    yield {"event": "start", "stage": "Visualise", "before": "Generating 5-6 Plotly charts with titles and one-line explanations."}
    def runfigs(c):
        ns, o = run_py(c, df)
        assert isinstance(ns.get("figs"), list) and ns["figs"], "list `figs` missing or empty"
        return ns
    code, ns, _ = solve(provider, SYS, f"{b2}\nUsing px only, build a list `figs` of 5-6 Plotly Express figures with clear titles/axis labels "
        "and a list `notes` of equal length with one line each saying what the chart shows.", "python", runfigs, errs)
    if ns:
        notes = ns.get("notes") if isinstance(ns.get("notes"), list) else []
        S["figs"] = [(f, notes[i] if i < len(notes) else "") for i, f in enumerate(ns["figs"])]
    yield end("Visualise", t, [f"{len(S['figs'])} charts created"])

    # 6 INSIGHTS + BUSINESS IDEAS
    t = time.time()
    yield {"event": "start", "stage": "Insights", "before": "Turning computed results into business ideas with evidence, impact, risks and priority."}
    tabs = "\n".join(f"## {n}\n{r.head(10).to_csv(index=False)}" for n, _, r in S["tables"])
    try:
        insights = ask_llm(SYS, f"Business context: {ctx}\nDataset: {info.get('summary')}\nSQL RESULTS:\n{tabs}\nANALYSIS OUTPUT:\n{S['findings'][:3000]}\n"
            "Write 5-8 business ideas in markdown. For each: Idea, Evidence (use ONLY exact numbers shown above), Expected impact, Risks/assumptions, "
            "Cheap way to test, Priority (High/Med/Low). End with 'Data limitations'.", provider)
    except Exception as e:
        insights = "Insights unavailable: " + str(e)[:150]
    yield end("Insights", t, [f"{insights.count('Priority')} ideas drafted"])

    # 7 VALIDATE + REPORT
    t = time.time()
    yield {"event": "start", "stage": "Report", "before": "Cross-checking every number in the insights against computed results, then building the report."}
    evidence = (tabs + S["findings"] + json.dumps(profile(df))).replace(",", "")
    nums = {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*\.?\d*", insights)}
    unverified = sorted(n for n in nums if len(n.replace(".", "")) >= 2 and n not in evidence)
    try:
        summary = ask_llm(SYS, "Narrate this analysis process in plain language for a beginner: each stage, key decisions, problems found and fixed, "
                          "validation result. Stage log:\n" + json.dumps(log)[:6000] + f"\nUnverified numbers flagged: {unverified}", provider)
    except Exception as e:
        summary = "Process summary unavailable: " + str(e)[:120]
    md = (f"# DataBot Report\n\n## How this analysis was done\n{summary}\n\n## Business ideas\n{insights}\n\n"
          f"## Numbers not found in computed results (check manually)\n{unverified or 'None'}\n\n## SQL appendix\n" +
          "\n".join(f"### {n}\n```sql\n{q}\n```" for n, q, _ in S["tables"]))
    html = ("<html><body style='font-family:sans-serif;max-width:900px;margin:auto'><pre style='white-space:pre-wrap'>" + md.replace("<", "&lt;") + "</pre>" +
            "".join(f"<h3>{n}</h3>{f.to_html(full_html=False, include_plotlyjs='cdn')}" for n, (f, _) in enumerate(S["figs"], 1)) + "</body></html>")
    yield end("Report", t, [f"{len(unverified)} numbers flagged as unverified", "Report ready (Markdown + HTML)"])
    yield {"event": "final", "df": df, "con": con, "S": S, "insights": insights, "summary": summary, "unverified": unverified,
           "log": log, "md": md, "html": html}
