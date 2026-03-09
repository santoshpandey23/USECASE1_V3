import os
import json
import re
import time
from copy import deepcopy
import pandas as pd
import streamlit as st

try:
    from google import genai
except Exception:
    genai = None

st.set_page_config(page_title="HR Goal Copilot", page_icon="💬", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

st.markdown("""
<style>
.main .block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1280px;}
.hero {
  padding: 1.2rem 1.3rem;
  border: 1px solid #E7ECF3;
  border-radius: 22px;
  background: linear-gradient(135deg, #F7FAFF 0%, #FFFFFF 55%, #F8FBFF 100%);
  box-shadow: 0 8px 24px rgba(16,24,40,.04);
}
.panel {
  border: 1px solid #E7ECF3;
  border-radius: 20px;
  background: #FFFFFF;
  padding: 1rem 1rem .9rem 1rem;
  box-shadow: 0 4px 16px rgba(16,24,40,.03);
  height: 100%;
}
.goal-card {
  border: 1px solid #E7ECF3;
  border-radius: 20px;
  background: linear-gradient(180deg, #FFFFFF 0%, #FBFCFE 100%);
  padding: 1rem;
  margin-bottom: .9rem;
  box-shadow: 0 4px 16px rgba(16,24,40,.03);
}
.goal-title {font-weight: 700; font-size: 1.02rem; color: #101828;}
.muted {color: #667085; font-size: .92rem;}
.pill {
  display:inline-block; padding:.18rem .55rem; border-radius:999px; font-size:.78rem;
  margin:.18rem .22rem .05rem 0; border:1px solid #D8E4F4; background:#F4F8FF; color:#214A7A;
}
.section-label {font-weight: 700; margin-bottom: .55rem; color: #101828;}
.soft-divider {height: 1px; background: #EEF2F7; margin: .8rem 0;}
.small-caption {color:#667085; font-size:.84rem;}
.action-btn-row {margin-top: 10px;}
.edit-box {
  border: 1px solid #E7ECF3; border-radius: 16px; background: #FCFDFE; padding: .8rem; margin-top: .5rem;
}
</style>
""", unsafe_allow_html=True)

def gemini_available():
    return genai is not None and bool(os.getenv("GEMINI_API_KEY"))

def load_csv_or_stop(filename: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        st.error(f"Missing required file: {path}")
        st.stop()
    return pd.read_csv(path)

employees = load_csv_or_stop("employees.csv")
enterprise_goals = load_csv_or_stop("enterprise_goals.csv")
manager_goals = load_csv_or_stop("manager_goals.csv")
goal_library = load_csv_or_stop("goal_library.csv")
direct_reports = load_csv_or_stop("direct_reports.csv")
SELF = employees.iloc[0]

def extract_retry_seconds(message):
    m = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", str(message).lower())
    if m:
        return int(float(m.group(1))) + 1
    return None

def client():
    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def call_gemini(prompt):
    resp = client().models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt
    )
    return resp.text if hasattr(resp, "text") else str(resp)

def safe_json_from_text(text):
    m = re.search(r"```json\s*(\[.*?\]|\{.*?\})\s*```", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return None
    m = re.search(r"(\[.*\]|\{.*\})", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            return None
    return None

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role":"assistant","content":"Hi — I’m your HR Goal Copilot. I already know your profile, so tell me what you want to do with your goals."}
    ]
if "draft" not in st.session_state:
    st.session_state.draft = {"type":"none","payload":None}
if "cascade" not in st.session_state:
    st.session_state.cascade = None
if "last_error" not in st.session_state:
    st.session_state.last_error = ""
if "quota_retry_after" not in st.session_state:
    st.session_state.quota_retry_after = 0.0
if "selected_goal_indices" not in st.session_state:
    st.session_state.selected_goal_indices = []
if "open_edit_idx" not in st.session_state:
    st.session_state.open_edit_idx = None

def can_call_live():
    return gemini_available() and time.time() >= st.session_state.quota_retry_after

def note_quota_error(exc):
    st.session_state.last_error = str(exc)
    retry = extract_retry_seconds(exc)
    if retry:
        st.session_state.quota_retry_after = time.time() + retry

def default_goals():
    enterprise = enterprise_goals["goal"].iloc[1] if len(enterprise_goals) > 1 else enterprise_goals["goal"].iloc[0]
    manager = manager_goals["goal"].iloc[0]
    out = []
    for _, row in goal_library.head(3).iterrows():
        out.append({
            "goal_title": row["goal_title"],
            "goal_desc": row["goal_desc"],
            "kpi": row["kpi"],
            "alignment": {"enterprise": enterprise, "manager": manager},
            "source": "goal library"
        })
    return out

def make_smart(goals):
    out=[]
    for g in goals:
        g2=deepcopy(g)
        if "milestones" not in g2["goal_desc"].lower():
            g2["goal_desc"] = g2["goal_desc"].rstrip(".") + ", with clear milestones, ownership, and review checkpoints."
        if "by q4" not in g2["kpi"].lower() and "per quarter" not in g2["kpi"].lower():
            g2["kpi"] = g2["kpi"].rstrip(".") + " by Q4."
        out.append(g2)
    return out

def make_shorter(goals):
    out=[]
    for g in goals:
        g2=deepcopy(g)
        if len(g2["goal_desc"]) > 110:
            g2["goal_desc"] = g2["goal_desc"][:107].rstrip() + "..."
        out.append(g2)
    return out

def make_strategic(goals):
    out=[]
    for g in goals:
        g2=deepcopy(g)
        if "business outcomes" not in g2["goal_desc"].lower():
            g2["goal_desc"] = g2["goal_desc"].rstrip(".") + " with stronger linkage to business outcomes and stakeholder value."
        out.append(g2)
    return out

def apply_one_goal_action(goals, idx, action):
    out = deepcopy(goals)
    if not (0 <= idx < len(out)):
        return out
    g = out[idx]
    if action == "smart":
        if "milestones" not in g["goal_desc"].lower():
            g["goal_desc"] = g["goal_desc"].rstrip(".") + ", with clear milestones, ownership, and review checkpoints."
        if "by q4" not in g["kpi"].lower() and "per quarter" not in g["kpi"].lower():
            g["kpi"] = g["kpi"].rstrip(".") + " by Q4."
    elif action == "shorter":
        g["goal_desc"] = (g["goal_desc"][:85].rstrip(".") + ".") if len(g["goal_desc"]) > 85 else g["goal_desc"]
    elif action == "strategic":
        if "business outcomes" not in g["goal_desc"].lower():
            g["goal_desc"] = g["goal_desc"].rstrip(".") + " with explicit linkage to measurable business outcomes."
    out[idx] = g
    return out

def update_goal_manual(idx, title, desc, kpi):
    out = deepcopy(st.session_state.draft["payload"])
    out[idx]["goal_title"] = title.strip()
    out[idx]["goal_desc"] = desc.strip()
    out[idx]["kpi"] = kpi.strip()
    st.session_state.draft = {"type":"goals","payload":out}

def delete_goal(idx):
    out = deepcopy(st.session_state.draft["payload"])
    if 0 <= idx < len(out):
        out.pop(idx)
    st.session_state.draft = {"type":"goals","payload":out}
    st.session_state.selected_goal_indices = [i for i in st.session_state.selected_goal_indices if i != idx]
    st.session_state.open_edit_idx = None

def generate_additional_goals_llm(current_goals, num_new=2):
    prompt = f"""
You are an enterprise HR performance goal copilot.

Generate {num_new} additional goals for this employee that go beyond the current goal library and do not duplicate the current goals.

Employee:
{SELF.to_dict()}

Enterprise priorities:
{enterprise_goals.to_dict(orient='records')}

Manager priorities:
{manager_goals.to_dict(orient='records')}

Existing goals:
{json.dumps(current_goals, ensure_ascii=False)}

Return only a JSON array in this exact format:
[
  {{
    "goal_title": "...",
    "goal_desc": "...",
    "kpi": "...",
    "alignment": {{
      "enterprise": "...",
      "manager": "..."
    }},
    "source": "AI generated"
  }}
]
"""
    if can_call_live():
        try:
            parsed = safe_json_from_text(call_gemini(prompt))
            if isinstance(parsed, list) and parsed:
                return parsed
        except Exception as e:
            note_quota_error(e)

    enterprise = enterprise_goals["goal"].iloc[1] if len(enterprise_goals) > 1 else enterprise_goals["goal"].iloc[0]
    manager = manager_goals["goal"].iloc[0]
    return [
        {
            "goal_title":"Improve experimentation-led decision making",
            "goal_desc":"Increase the use of structured experiments and hypothesis-led analysis to support product priorities.",
            "kpi":"Support 6 A/B tests by Q4 and influence at least 2 roadmap decisions.",
            "alignment":{"enterprise":enterprise,"manager":manager},
            "source":"AI generated"
        },
        {
            "goal_title":"Build self-service analytics adoption capability",
            "goal_desc":"Reduce dependency on ad hoc insight requests by improving self-service analytics usage across stakeholder groups.",
            "kpi":"Reduce recurring manual analytics requests by 25% by Q4.",
            "alignment":{"enterprise":enterprise,"manager":manager},
            "source":"AI generated"
        }
    ][:num_new]

def generate_goal_cascade_llm(manager_direction, selected_reports, selected_goals):
    prompt = f"""
You are an enterprise HR performance goal copilot.

Create a role-specific goal cascade for the selected direct reports based on the selected manager goals below.

Selected manager goals:
{json.dumps(selected_goals, ensure_ascii=False, indent=2)}

Manager direction summary:
{manager_direction}

Manager profile:
Role: {SELF["role"]}
Business Unit: {SELF["business_unit"]}

Enterprise priorities:
{enterprise_goals.to_dict(orient='records')}

Selected direct reports:
{selected_reports}

Return only a JSON array in this exact format:
[
  {{
    "employee": "...",
    "role": "...",
    "goals": [
      {{
        "goal_title": "...",
        "goal_desc": "...",
        "kpi": "...",
        "alignment": {{
          "manager": "..."
        }},
        "source": "AI cascade"
      }}
    ]
  }}
]
"""
    if can_call_live():
        try:
            parsed = safe_json_from_text(call_gemini(prompt))
            if isinstance(parsed, list) and parsed:
                return parsed
        except Exception as e:
            note_quota_error(e)

    out=[]
    for r in selected_reports:
        out.append({
            "employee": r["employee"],
            "role": r["role"],
            "goals": [
                {
                    "goal_title":"Drive adoption of insight-led decision routines",
                    "goal_desc":"Embed regular use of product and performance insights into stakeholder planning and review discussions.",
                    "kpi":"Run monthly decision reviews and track adoption across 2 stakeholder groups by Q4.",
                    "alignment":{"manager":manager_direction},
                    "source":"AI cascade"
                },
                {
                    "goal_title":"Improve execution through measurable analytics actions",
                    "goal_desc":"Translate selected manager goals into role-specific actions with measurable outcomes and business impact.",
                    "kpi":"Deliver 3 measurable improvements linked to the selected manager goals by Q4.",
                    "alignment":{"manager":manager_direction},
                    "source":"AI cascade"
                }
            ]
        })
    return out

def detect_intent(user_prompt):
    txt = user_prompt.lower().strip()
    if any(k in txt for k in ["add more goals","additional goals","generate more goals","more goals beyond"]):
        return "add_more_goals"
    if "cascade" in txt or "direct reports" in txt or "drs" in txt or "team goals" in txt:
        return "goal_cascade_prompt"
    if any(k in txt for k in ["suggest", "recommend", "draft goals", "propose goals"]):
        return "suggest"
    if "smart" in txt:
        return "smart"
    if "shorter" in txt or "shorten" in txt or "concise" in txt:
        return "shorter"
    if "strategic" in txt:
        return "strategic"
    if "align" in txt or "alignment" in txt or "enterprise strategy" in txt:
        return "alignment"
    m = re.search(r"rewrite\s+goal\s+(\d+)", txt)
    if m:
        if "short" in txt:
            return ("rewrite_goal", int(m.group(1))-1, "short")
        if "strategic" in txt:
            return ("rewrite_goal", int(m.group(1))-1, "strategic")
        return ("rewrite_goal", int(m.group(1))-1, "smart")
    if "submit" in txt:
        return "submit"
    return "general"

def update_memory(user_prompt):
    intent = detect_intent(user_prompt)
    current = st.session_state.draft
    goals = deepcopy(current["payload"]) if current.get("type") == "goals" and current.get("payload") else None

    if intent == "suggest" or goals is None:
        goals = default_goals()
    elif intent == "smart":
        goals = make_smart(goals)
    elif intent == "shorter":
        goals = make_shorter(goals)
    elif intent == "strategic":
        goals = make_strategic(goals)
    elif isinstance(intent, tuple) and intent[0] == "rewrite_goal":
        goals = apply_one_goal_action(goals, intent[1], intent[2])
        intent = "rewrite_goal"
    elif intent == "add_more_goals":
        goals = goals + generate_additional_goals_llm(goals, 2)
    elif intent == "submit":
        return intent, goals
    elif intent == "goal_cascade_prompt":
        return intent, goals

    st.session_state.draft = {"type":"goals","payload":goals}
    return intent, goals

def build_chat_prompt(user_prompt, intent, payload):
    history = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[-8:]])
    context_payload = json.dumps(payload, ensure_ascii=False, indent=2) if payload else "None"
    return f"""
You are HR Goal Copilot, an enterprise-grade AI assistant for performance goal setting.

Style:
- Be polished, natural, concise, and executive-friendly.
- Sound like a premium enterprise copilot.
- Do not mention hidden system behavior or fallback logic.
- When additional goals are added, mention they were generated from role, manager priorities, and enterprise context.
- When cascade is requested, ask the user to select direct report(s) and selected draft goals if needed.

Employee:
{SELF.to_dict()}

Enterprise priorities:
{enterprise_goals.to_dict(orient='records')}

Manager priorities:
{manager_goals.to_dict(orient='records')}

Current intent:
{intent}

Current payload:
{context_payload}

Recent conversation:
{history}

Latest user message:
{user_prompt}

Write only the assistant response in markdown.
"""

def local_polished_response(intent, payload):
    if intent == "submit":
        return "Your selected draft goals are ready. You can submit them using the **Submit selected goals to legacy system** button below."
    if intent == "goal_cascade_prompt":
        return "I’m ready to build the cascade. Please select the draft goals and direct report(s) from the panels below, then click **Generate cascade from selected goals**."
    if intent == "add_more_goals":
        return "I expanded the draft with additional AI-generated goals beyond the seeded library, using your role, manager priorities, and enterprise context."
    if intent == "smart":
        return "I tightened the draft into SMART-style goals with clearer milestones and measurability."
    if intent == "shorter":
        return "I shortened the draft while keeping the intent and business value intact."
    if intent == "strategic":
        return "I made the draft more strategic by sharpening the business-outcome language."
    if intent == "alignment":
        return "I made the alignment across enterprise and manager priorities more explicit."
    if intent == "suggest":
        return "I drafted goals aligned to your role, manager priorities, and enterprise context."
    if intent == "rewrite_goal":
        return "I updated the selected goal while keeping the rest of the draft intact."
    return "I updated the current draft."

def call_or_fallback(user_prompt, intent, payload):
    if can_call_live() and intent in {"suggest", "add_more_goals", "goal_cascade_prompt"}:
        try:
            return call_gemini(build_chat_prompt(user_prompt, intent, payload))
        except Exception as e:
            note_quota_error(e)
            return local_polished_response(intent, payload)
    return local_polished_response(intent, payload)

def goal_card_html(idx, g):
    a = g.get("alignment", {})
    src = g.get("source","")
    src_badge = f'<span class="pill">{src}</span>' if src else ""
    return f"""
    <div class="goal-card">
      <div style="display:flex;justify-content:space-between;gap:10px;align-items:flex-start;">
        <div>
          <div class="goal-title">{idx}. {g['goal_title']}</div>
          <div class="muted" style="margin-top:6px;">{g['goal_desc']}</div>
        </div>
        <div>{src_badge}</div>
      </div>
      <div style="margin-top:10px;">
        <span class="pill">KPI: {g['kpi']}</span>
        <span class="pill">Enterprise: {a.get('enterprise','')}</span>
        <span class="pill">Manager: {a.get('manager','')}</span>
      </div>
    </div>
    """

def cascade_card_html(block):
    s = f'<div class="goal-card"><div class="goal-title">{block["employee"]} <span class="small-caption">— {block["role"]}</span></div>'
    for g in block["goals"]:
        s += f'<div class="soft-divider"></div><div style="font-weight:600;">{g["goal_title"]}</div><div class="muted" style="margin-top:4px;">{g["goal_desc"]}</div><div style="margin-top:8px;"><span class="pill">KPI: {g["kpi"]}</span><span class="pill">Manager: {g.get("alignment",{}).get("manager","")}</span><span class="pill">{g.get("source","AI cascade")}</span></div>'
    s += '</div>'
    return s

def save_submission(payload):
    path = os.path.join(DATA_DIR, "submitted_goals.csv")
    rows = []
    for i, g in enumerate(payload, start=1):
        a = g.get("alignment", {})
        rows.append({
            "#": i,
            "Goal": g["goal_title"],
            "Description": g["goal_desc"],
            "KPI": g["kpi"],
            "Enterprise Alignment": a.get("enterprise",""),
            "Manager Alignment": a.get("manager",""),
            "Source": g.get("source","")
        })
    pd.DataFrame(rows).to_csv(path, index=False)

# ---------- header ----------
mode_label = "Live Gemini" if can_call_live() else ("Gemini temporarily paused" if gemini_available() else "Built-in demo logic")
st.markdown(f"""
<div class="hero">
  <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start;">
    <div>
      <div style="font-size:1.45rem;font-weight:800;">HR Goal Copilot</div>
      <div class="muted" style="margin-top:4px;">Enterprise-grade AI chatbot for goal recommendation, inline editing, AI-generated goals beyond the library, selective goal cascade, and legacy-system submission.</div>
    </div>
    <div class="small-caption" style="text-align:right;">
      <div><b>Mode:</b> {mode_label}</div>
      <div><b>User:</b> {SELF["name"]}</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

if st.session_state.quota_retry_after > time.time():
    wait = int(st.session_state.quota_retry_after - time.time())
    st.warning(f"Live Gemini generation is temporarily paused because the free-tier request limit was hit. Fresh generation should work again in about {wait} seconds. You can still refine and submit the current draft.")

# top context
c1, c2, c3 = st.columns([1,1,1.2])
with c1:
    st.markdown('<div class="panel"><div class="section-label">Profile</div>', unsafe_allow_html=True)
    st.write(f"**Role:** {SELF['role']}")
    st.write(f"**Level:** {SELF['level']}")
    st.write(f"**Business Unit:** {SELF['business_unit']}")
    st.write(f"**Manager:** {SELF['manager']}")
    st.markdown('</div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="panel"><div class="section-label">Enterprise priorities</div>', unsafe_allow_html=True)
    for _, row in enterprise_goals.iterrows():
        st.write(f"- {row['goal']}")
    st.markdown('</div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="panel"><div class="section-label">Manager priorities</div>', unsafe_allow_html=True)
    for _, row in manager_goals.iterrows():
        st.write(f"- {row['goal']}")
    st.markdown('</div>', unsafe_allow_html=True)

quick = [
    "Suggest 3 goals aligned to my manager priorities.",
    "Add 2 more goals beyond the library.",
    "Make them SMART.",
    "Create a goal cascade for my direct reports."
]
qcols = st.columns(len(quick))
for i, q in enumerate(quick):
    if qcols[i].button(q, key=f"qp_{i}", use_container_width=True):
        st.session_state["pending_prompt"] = q

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask naturally, like ChatGPT…")
if st.session_state.get("pending_prompt") and not prompt:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append({"role":"user","content":prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    intent, payload = update_memory(prompt)
    answer = call_or_fallback(prompt, intent, payload)
    st.session_state.messages.append({"role":"assistant","content":answer})
    with st.chat_message("assistant"):
        st.markdown(answer)

st.divider()

left_panel, right_panel = st.columns([1.25, 1])

with left_panel:
    st.markdown("### Current goal draft")
    draft = st.session_state.draft
    if draft.get("type") == "goals" and draft.get("payload"):
        goal_options = [f"{i+1}. {g['goal_title']}" for i, g in enumerate(draft["payload"])]
        selected_labels = st.multiselect(
            "Select goals to submit and/or cascade",
            goal_options,
            default=[goal_options[i] for i in st.session_state.selected_goal_indices if i < len(goal_options)]
        )
        st.session_state.selected_goal_indices = [goal_options.index(x) for x in selected_labels]

        for idx, g in enumerate(draft["payload"]):
            st.markdown(goal_card_html(idx+1, g), unsafe_allow_html=True)
            cA, cB, cC, cD = st.columns([1,1,1,1])
            if cA.button("Make SMART", key=f"smart_{idx}", use_container_width=True):
                st.session_state.draft = {"type":"goals","payload":apply_one_goal_action(st.session_state.draft["payload"], idx, "smart")}
                st.rerun()
            if cB.button("Strategic", key=f"strat_{idx}", use_container_width=True):
                st.session_state.draft = {"type":"goals","payload":apply_one_goal_action(st.session_state.draft["payload"], idx, "strategic")}
                st.rerun()
            if cC.button("Shorten", key=f"short_{idx}", use_container_width=True):
                st.session_state.draft = {"type":"goals","payload":apply_one_goal_action(st.session_state.draft["payload"], idx, "shorter")}
                st.rerun()
            if cD.button("Edit", key=f"edit_{idx}", use_container_width=True):
                st.session_state.open_edit_idx = idx
                st.rerun()

            dA, dB = st.columns([1,3])
            if dA.button("Delete", key=f"del_{idx}", use_container_width=True):
                delete_goal(idx)
                st.rerun()

            if st.session_state.open_edit_idx == idx:
                st.markdown('<div class="edit-box">', unsafe_allow_html=True)
                new_title = st.text_input("Goal title", value=g["goal_title"], key=f"title_{idx}")
                new_desc = st.text_area("Description", value=g["goal_desc"], key=f"desc_{idx}", height=100)
                new_kpi = st.text_input("KPI", value=g["kpi"], key=f"kpi_{idx}")
                e1, e2 = st.columns([1,1])
                if e1.button("Save changes", key=f"save_{idx}", use_container_width=True):
                    update_goal_manual(idx, new_title, new_desc, new_kpi)
                    st.session_state.open_edit_idx = None
                    st.rerun()
                if e2.button("Cancel", key=f"cancel_{idx}", use_container_width=True):
                    st.session_state.open_edit_idx = None
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("No goal draft yet. Ask the copilot to suggest goals first.")

with right_panel:
    st.markdown("### AI goal cascade")
    dr_options = [f"{r['employee']} — {r['role']}" for _, r in direct_reports.iterrows()]
    selected_drs = st.multiselect("Select direct report(s) for cascade", dr_options)

    st.markdown("#### Good upgrade ideas")
    st.markdown("- Add a **goal quality score** for each draft goal")
    st.markdown("- Add a **why recommended** explanation panel")
    st.markdown("- Add **manager approval / comments** workflow")
    st.markdown("- Add **export to PDF / PPT snapshot** for demo packs")

    if st.button("Generate cascade from selected goals", use_container_width=True):
        draft = st.session_state.draft
        if not (draft.get("type") == "goals" and draft.get("payload")):
            st.warning("Please generate draft goals first.")
        elif not st.session_state.selected_goal_indices:
            st.warning("Please select at least one draft goal to cascade.")
        elif not selected_drs:
            st.warning("Please select at least one direct report.")
        else:
            selected_goals = [draft["payload"][i] for i in st.session_state.selected_goal_indices]
            selected_reports = []
            for label in selected_drs:
                emp_name = label.split(" — ")[0]
                row = direct_reports[direct_reports["employee"] == emp_name].iloc[0]
                selected_reports.append({"employee": row["employee"], "role": row["role"]})
            manager_direction = "; ".join([g["goal_title"] for g in selected_goals])
            cascade = generate_goal_cascade_llm(manager_direction, selected_reports, selected_goals)
            st.session_state.cascade = cascade
            st.session_state.messages.append({
                "role":"assistant",
                "content":"I created a role-specific goal cascade draft for the selected direct report(s) based on the selected goals."
            })
            st.rerun()

    cascade = st.session_state.cascade
    if cascade:
        for block in cascade:
            st.markdown(cascade_card_html(block), unsafe_allow_html=True)
    else:
        st.info("No cascade generated yet. Select goals and direct report(s), then generate the cascade.")

st.divider()
a, b = st.columns([1,1])
with a:
    if st.button("Submit selected goals to legacy system", use_container_width=True):
        draft = st.session_state.draft
        if not (draft.get("type") == "goals" and draft.get("payload")):
            st.warning("There is no draft to submit.")
        elif not st.session_state.selected_goal_indices:
            st.warning("Please select at least one goal to submit.")
        else:
            payload = [draft["payload"][i] for i in st.session_state.selected_goal_indices]
            save_submission(payload)
            st.success("Selected goals submitted to the mock legacy performance system.")
with b:
    with st.expander("Debug details", expanded=False):
        if st.session_state.last_error:
            st.code(st.session_state.last_error)
        else:
            st.caption("No recent live model error.")
