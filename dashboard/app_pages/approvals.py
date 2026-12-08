"""Approve changes through the planner API: the dashboard's path to the real proposal lifecycle.

Every action on this page is an HTTP call to the planner API (dashboard/api_client.py), so it passes the same
Authoriser rules, is stored in the same database and appears in the same audit log as any other client.
Nothing here calls `moeplace` directly.
"""
import json

import pandas as pd
import streamlit as st

import api_client as A
import ui
from moeplace.paths import PROJECT_ROOT

EXAMPLES = {p.stem: p for p in sorted((PROJECT_ROOT / "examples").glob("*.json"))}

st.caption("PLANNER SERVICE · real API, database and audit log")
st.title("Approve changes through the API")
st.markdown("Submit a scenario, approve or deny it, and apply it. **Every button here is a call to the planner "
            "API**, so the same rules decide, the decision is stored in the database, and it appears in the audit "
            "log. The *See the agent decide* page is a simulation that only changes this browser session.")

# ---------------------------------------------------------------- connection
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        url = st.text_input("Planner API address", A.DEFAULT_URL, key="ap_url")
        token = st.text_input("Your token", type="password", key="ap_token",
                              help="Needed when the API has authentication on (MOE_API_TOKENS). "
                                   "Your name is then taken from the token.")
    api = A.PlannerAPI(url, token)
    try:
        health = api.health()
    except A.APIError as e:
        st.warning(f"{e.detail}. Start it with `.venv/bin/uvicorn service.app:create_app --factory --port 8000` "
                   "or `docker compose up -d api`, then reload this page.", icon=":material/cloud_off:")
        st.stop()
    auth_on = health.get("authentication") == "on"
    with st.container(horizontal=True):
        st.badge(f"API {health.get('version', '?')} · {health.get('status')}",
                 color="green" if health.get("status") == "ok" else "orange", icon=":material/cloud_done:")
        st.badge(f"Authentication {'on' if auth_on else 'off'}", color="green" if auth_on else "orange",
                 icon=":material/lock:" if auth_on else ":material/lock_open:")
    name = ""
    if not auth_on:
        name = st.text_input("Your name (recorded as the approver)", key="ap_name", max_chars=64)
        st.caption("Authentication is off, so the name is self-declared. With MOE_API_TOKENS set, the API takes the "
                   "approver from the token and refuses self-approval.")

msg = st.session_state.pop("ap_msg", None)
if msg:
    (st.error if msg[0] == "error" else st.success)(msg[1])


def act(label: str, fn, *args):
    try:
        out = fn(*args)
        st.session_state.ap_msg = ("ok", f"{label}: proposal {out['id']} is now '{out['status']}'.")
    except A.APIError as e:
        st.session_state.ap_msg = ("error", f"{label} refused. {e}")


# ---------------------------------------------------------------- 1. submit
with st.container(border=True):
    st.subheader("1 · Submit a scenario")
    st.caption("A scenario is the sites, their GPUs and the expected demand. The API plans it against the active "
               "plan and the Authoriser returns ready, awaiting approval or rejected.")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        example = st.selectbox("Example scenario", list(EXAMPLES), key="ap_example")
        if st.button("Submit as a proposal", key="ap_submit", icon=":material/send:", type="primary"):
            act("Submit", api.propose, json.loads(EXAMPLES[example].read_text()))
            st.rerun()

try:
    proposals = api.proposals()
except A.APIError as e:
    st.error(str(e))
    st.stop()

# ---------------------------------------------------------------- 2. decide
waiting = [p for p in proposals if p["status"] == "awaiting_approval"]
with st.container(border=True):
    st.subheader("2 · Waiting for a person")
    if not waiting:
        st.caption("Nothing is waiting for approval.")
    for p in waiting:
        with st.container(border=True):
            st.markdown(f"**Proposal {p['id']}** · {p['reason']} · moves {p['migration'].get('gb', 0):.1f} GB"
                        + (" · touches a residency site" if p["migration"].get("residency_site_touched") else ""))
            ui.table(pd.DataFrame(p["checks"]).rename(columns={"check": "Rule", "passed": "Passed"}),
                     f"Authoriser rules for proposal {p['id']}")
            comment = st.text_input("Reason for your decision", key=f"ap_comment_{p['id']}", max_chars=200)
            with st.container(horizontal=True):
                if st.button("Approve", key=f"ap_approve_{p['id']}", icon=":material/check:", type="primary",
                             disabled=not (auth_on or name)):
                    act("Approve", api.decide, p["id"], True, comment, name)
                    st.rerun()
                if st.button("Deny", key=f"ap_deny_{p['id']}", icon=":material/close:",
                             disabled=not (auth_on or name)):
                    act("Deny", api.decide, p["id"], False, comment, name)
                    st.rerun()

# ---------------------------------------------------------------- 3. apply
ready = [p for p in proposals if p["status"] == "ready"]
with st.container(border=True):
    st.subheader("3 · Ready to apply")
    if not ready:
        st.caption("No proposal is ready. A proposal is ready when the rules pass and, if needed, a person approved.")
    for p in ready:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**Proposal {p['id']}** · {p['reason']} · moves {p['migration'].get('gb', 0):.1f} GB")
            if st.button("Apply", key=f"ap_apply_{p['id']}", icon=":material/rocket_launch:", type="primary"):
                act("Apply", api.apply, p["id"])
                st.rerun()

# ---------------------------------------------------------------- 4. state
with st.container(border=True):
    st.subheader("4 · Active plan and history")
    active = api.active_plan()
    if active is None:
        st.caption("No active plan yet.")
    else:
        st.markdown(f"**Active plan {active['id']}**")
        ui.table(pd.DataFrame(active["devices"]), f"Devices of active plan {active['id']}")
    if proposals:
        ui.table(pd.DataFrame([{"Proposal": p["id"], "Status": p["status"], "Reason": p["reason"],
                                "Needs a person": p["needs_human"]} for p in proposals]),
                 "All proposals, newest first")

with st.container(border=True):
    st.subheader("5 · Audit log")
    st.caption("Append-only record kept by the API: who did what, and when.")
    events = api.audit()
    if events:
        ui.table(pd.DataFrame([{"Time": e["created_at"][:19].replace("T", " "), "Actor": e["actor"],
                                "Event": e["event"], "Proposal": e["proposal_id"]} for e in reversed(events)]),
                 "Audit log, newest first")
    else:
        st.caption("No events yet.")
