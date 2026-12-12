"""Coordinator console.  streamlit run app.py"""
import json
from datetime import datetime
from pathlib import Path

import streamlit as st

from shiftfill import rules
from shiftfill.agent import Outbox, run_case, run_case_rules, shift_line
from shiftfill.generate import load_world
from shiftfill.llm import ChatModel

st.set_page_config(page_title="ShiftFill", page_icon="🩺", layout="wide")


@st.cache_data
def data():
    world = load_world()
    cases = json.loads(Path("data/cases_test.json").read_text()) + json.loads(Path("data/cases_dev.json").read_text())
    return world, sorted(cases, key=lambda c: c["case_id"])


world, cases = data()
cg_name = lambda cid: world["caregivers_by_id"][cid]["name"]

st.title("ShiftFill: open-shift agent for home care")
st.caption("A caregiver cancels. The agent finds the shift, code applies the hard rules, the model ranks "
           "replacements using the notes, and a coordinator approves before anything is sent. All data is fake.")

with st.sidebar:
    st.header("Engine")
    engine = st.radio("Who decides?", ["Rules only (no model)", "Groq (hosted LLM)", "Ollama (local model)"])
    model_name = None
    if engine.startswith("Groq"):
        model_name = st.text_input("Model", "llama-3.3-70b-versatile")
    elif engine.startswith("Ollama"):
        model_name = st.text_input("Model", "qwen2.5:3b")
    st.divider()
    st.header("Cancellation")
    mode = st.radio("Input", ["Pick a test case", "Write my own"])

if mode == "Pick a test case":
    case = st.sidebar.selectbox("Case", cases, format_func=lambda c: f"{c['case_id']}: {c['message'][:45]}")
    case = dict(case)
else:
    cg = st.sidebar.selectbox("From caregiver", world["caregivers"], format_func=lambda c: f"{c['id']} {c['name']}")
    sent = st.sidebar.text_input("Sent at", f"{world['week_start']}T09:00")
    msg = st.sidebar.text_area("Text message", "hi, I'm sick and can't make tomorrow morning, sorry")
    notes = st.sidebar.text_area("Client / coordinator notes", "")
    case = {"case_id": "custom", "caregiver_id": cg["id"], "sent_at": sent, "message": msg, "notes": notes,
            "gold": None}

c1, c2 = st.columns(2)
c1.markdown(f"**Text from {cg_name(case['caregiver_id'])}** ({datetime.fromisoformat(case['sent_at']):%a %d %b, %H:%M})")
c1.info(case["message"])
c2.markdown("**Notes on file**")
c2.warning(case["notes"] or "(none)")

if st.button("Run agent", type="primary"):
    with st.spinner("Working..."):
        try:
            if engine.startswith("Rules"):
                res, model = run_case_rules(world, case), None
            else:
                model = ChatModel("groq" if engine.startswith("Groq") else "ollama", model_name)
                res = run_case(model, world, case)
            st.session_state.res = res
            st.session_state.case_id = case["case_id"]
            st.session_state.cost = model.cost(res["usage"]) if model else 0.0
        except SystemExit as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Model call failed: {e}")

res = st.session_state.get("res")
if res and st.session_state.get("case_id") == case["case_id"]:
    u = res["usage"]
    st.caption(f"{u.calls} model calls · {u.tokens_in + u.tokens_out} tokens · {u.seconds:.1f}s model time · "
               f"${st.session_state.cost:.5f}")
    if res.get("shift_id"):
        shift = next(s for s in world["shifts"] if s["id"] == res["shift_id"])
        st.subheader("1. Shift identified")
        st.write(shift_line(world, shift))
    if res["status"] == "escalate":
        st.error(f"Sent to a human coordinator: {res['why']}.")
    else:
        candidates, excluded = rules.filter_candidates(world, shift)
        st.subheader(f"2. Hard rules: {len(candidates)} allowed, {len(excluded)} excluded")
        with st.expander("Why each caregiver was excluded"):
            st.table([{"caregiver": f"{k} {cg_name(k)}", "reason": "; ".join(v)} for k, v in excluded.items()])
        st.subheader("3. Recommended replacements")
        by_id = {c["id"]: c for c in candidates}
        st.table([{"rank": i + 1, "caregiver": f"{cid} {by_id[cid]['name']}",
                   "knows client": by_id[cid]["worked_with_client"], "miles": by_id[cid]["miles"],
                   "overtime": by_id[cid]["overtime"], "languages": ", ".join(by_id[cid]["languages"])}
                  for i, cid in enumerate(res["ranking"])])
        reason = res.get("rank_trace", {}).get("reason")
        if reason:
            st.write(f"**Why:** {reason}")
        bad = [x for a in res.get("rank_trace", {}).get("attempts", []) for x in a["invalid_ids"]]
        if bad:
            st.warning(f"Guardrail blocked IDs the model suggested that were not allowed: {', '.join(bad)}")
        st.subheader("4. Draft text (edit before approving)")
        sms = st.text_area("SMS", res.get("sms", ""), label_visibility="collapsed")
        a, b, _ = st.columns([1, 1, 4])
        if a.button("Approve and send"):
            rec = Outbox().decide({**res, "sms": sms}, approved=True)
            st.success(f"Logged as sent to {cg_name(rec['caregiver_id'])} (simulated, nothing really sent).")
        if b.button("Reject"):
            Outbox().decide(res, approved=False)
            st.info("Rejected. Nothing sent.")
    if case.get("gold"):
        g = case["gold"]
        ok = (res["status"] == "escalate") if g["escalate"] else (res.get("ranking", [None])[0] in g["acceptable"])
        st.caption(f"Answer key: {'escalate' if g['escalate'] else ', '.join(cg_name(x) for x in g['acceptable'])} "
                   f"→ {'✅ match' if ok else '❌ different'}")

comp = Path("results/comparison.md")
if comp.exists():
    with st.expander("Evaluation results"):
        st.markdown(comp.read_text())
