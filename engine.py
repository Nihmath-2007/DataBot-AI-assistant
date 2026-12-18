import re, io, contextlib
import pandas as pd, numpy as np, plotly.express as px
from llm import ask_llm

def extract(text, lang):
    if not text:
        return None
    alt = "py" if lang == "python" else lang
    m = re.search(rf"```(?:{lang}|{alt})\s*\n?(.*?)```", text, re.I | re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r"```(?:\w+)?\s*\n?(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    if lang == "sql" and re.match(r"^\s*(select|with)\b", text, re.I):
        return text.strip().rstrip(";")
    return None

def run_sql(con, q):
    if not re.match(r"^\s*(select|with)\b", q, re.I) or re.search(
            r"\b(insert|update|delete|drop|alter|create|attach|copy|pragma|export)\b", q, re.I):
        raise ValueError("Only read-only SELECT queries are allowed")
    return pd.read_sql_query(q, con)

_B = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in
      "print len range min max sum round sorted list dict str int float bool set tuple enumerate zip abs any all map filter isinstance pow".split()}

def run_py(code, df):
    if re.search(r"\bimport\b|\b(open|exec|eval|compile)\s*\(|__|\bos\.|\bsys\.|subprocess", code):
        raise ValueError("Blocked: imports, file access and dunder names are not allowed")
    ns = {"df": df.copy(), "pd": pd, "np": np, "px": px, "__builtins__": _B}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, ns)
    return ns, buf.getvalue()

def solve(provider, system, task, kind, runner, errs, tries=3):
    """Ask AI for code, run it, and on failure send code+error back to the AI (self-debug)."""
    msg = task
    for i in range(tries + 1):
        reply = ask_llm(system, msg, provider)
        code = extract(reply, kind)
        if not code:
            msg = f"{task}\nReturn exactly one ```{kind} block."
            continue
        try:
            return code, runner(code), reply
        except Exception as e:
            errs.append({"attempt": i + 1, "kind": kind, "error": str(e)[:300]})
            msg = f"{task}\n\nYour code failed:\n```{kind}\n{code}\n```\nError: {e}\nFix it. Return one corrected ```{kind} block."
    return None, None, None
