import time
from typing import TypedDict, List
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langgraph.graph import StateGraph, END

st.set_page_config(page_title="FinGuard Multi-Agent AI", layout="centered")
st.title("FinGuard AI: LangGraph Multi-Agent Fraud & Compliance System")
st.caption("Powered by ML Risk Scoring + LangChain FAISS RAG + LangGraph Stateful Workflow")

def train_fallback_model():
    X, y = make_classification(
        n_samples=10000, n_features=12, n_informative=8, n_redundant=2,
        n_clusters_per_class=2, weights=[0.98, 0.02], flip_y=0.01, random_state=42
    )
    feature_names = [
        "transaction_amount", "account_age_days", "tx_frequency_1h",
        "tx_frequency_24h", "distance_from_home_km", "device_trust_score",
        "merchant_risk_index", "avg_spend_ratio", "ip_reputation_score",
        "foreign_currency_flag", "night_tx_flag", "failed_pin_attempts"
    ]
    df = pd.DataFrame(X, columns=feature_names)
    df["velocity_risk_ratio"] = df["tx_frequency_1h"] / (np.abs(df["tx_frequency_24h"]) + 1.0)
    df["amount_to_trust_ratio"] = df["transaction_amount"] / (np.abs(df["device_trust_score"]) + 1.0)

    X_train, _, y_train, _ = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42)
    model.fit(X_train_scaled, y_train)
    return model, scaler

@st.cache_resource
def load_resources():
    try:
        artifact = joblib.load("fraud_detection_pipeline.pkl")
        model, scaler = artifact["model"], artifact["scaler"]
    except Exception:
        model, scaler = train_fallback_model()
    
    policy_docs = [
        Document(
            page_content="Policy 101 (Low Risk < 40%): Transactions with fraud probability below 40% and zero failed PIN attempts are auto-approved for seamless checkout.",
            metadata={"policy_id": "POL-101"}
        ),
        Document(
            page_content="Policy 204 (Medium Risk 40%-70%): Transactions between 40% and 70% risk, or showing elevated 1-hour velocity, require mandatory Step-Up Two-Factor Authentication (2FA) via OTP.",
            metadata={"policy_id": "POL-204"}
        ),
        Document(
            page_content="Policy 309 (High Risk > 70% or Foreign/Night Anomaly): High-probability fraud (>70%) combined with foreign currency or low device trust must be temporarily blocked and routed to Tier-2 Fraud Ops.",
            metadata={"policy_id": "POL-309"}
        ),
        Document(
            page_content="Policy 412 (PIN Brute-Force Protection): Any transaction with 3 or more failed PIN attempts must trigger immediate card lock regardless of transaction amount.",
            metadata={"policy_id": "POL-412"}
        )
    ]
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(policy_docs, embeddings)
    return model, scaler, vectorstore

ml_model, scaler, vectorstore = load_resources()

class FraudAgentState(TypedDict):
    features: List[float]
    risk_signals: List[str]
    fraud_prob: float
    retrieved_policy: str
    policy_id: str
    final_decision: str
    audit_summary: str
    latencies: dict

def ml_risk_agent(state: FraudAgentState) -> FraudAgentState:
    t0 = time.time()
    arr = np.array([state["features"]])
    scaled = scaler.transform(arr)
    prob = float(ml_model.predict_proba(scaled)[0][1])
    
    lat = round((time.time() - t0) * 1000, 2)
    latencies = dict(state.get("latencies", {}))
    latencies["ML_Scorer_ms"] = lat
    return {**state, "fraud_prob": prob, "latencies": latencies}

def policy_rag_agent(state: FraudAgentState) -> FraudAgentState:
    t0 = time.time()
    prob_pct = state["fraud_prob"] * 100
    signals_str = ", ".join(state["risk_signals"]) if state["risk_signals"] else "Normal behavior"
    query = f"Fraud risk probability {prob_pct:.1f}%. Risk signals: {signals_str}"
    
    results = vectorstore.similarity_search(query, k=1)
    top_doc = results[0]
    
    lat = round((time.time() - t0) * 1000, 2)
    latencies = dict(state["latencies"])
    latencies["RAG_Retrieval_ms"] = lat
    return {
        **state,
        "retrieved_policy": top_doc.page_content,
        "policy_id": top_doc.metadata["policy_id"],
        "latencies": latencies
    }

def compliance_decision_agent(state: FraudAgentState) -> FraudAgentState:
    t0 = time.time()
    prob = state["fraud_prob"]
    failed_pins = state["features"][11]
    
    if failed_pins >= 3 or prob >= 0.70:
        decision = "BLOCK & ESCALATE TO FRAUD OPS"
    elif prob >= 0.40:
        decision = "CHALLENGE WITH 2FA (OTP VERIFICATION)"
    else:
        decision = "APPROVE TRANSACTION"
        
    audit = (
        f"Transaction evaluated at {prob*100:.2f}% fraud probability. "
        f"Matched compliance rule [{state['policy_id']}]: {state['retrieved_policy']} "
        f"Recommended Action: {decision}."
    )
    
    lat = round((time.time() - t0) * 1000, 2)
    latencies = dict(state["latencies"])
    latencies["Decision_Agent_ms"] = lat
    return {**state, "final_decision": decision, "audit_summary": audit, "latencies": latencies}

workflow = StateGraph(FraudAgentState)
workflow.add_node("ml_risk_agent", ml_risk_agent)
workflow.add_node("policy_rag_agent", policy_rag_agent)
workflow.add_node("compliance_decision_agent", compliance_decision_agent)

workflow.set_entry_point("ml_risk_agent")
workflow.add_edge("ml_risk_agent", "policy_rag_agent")
workflow.add_edge("policy_rag_agent", "compliance_decision_agent")
workflow.add_edge("compliance_decision_agent", END)
agent_app = workflow.compile()

col1, col2 = st.columns(2)
with col1:
    tx_amount = st.slider("Transaction Amount Score", -3.0, 5.0, 0.8)
    account_age = st.slider("Account Age Score", -3.0, 3.0, 0.1)
    tx_freq_1h = st.slider("Tx Frequency (1 Hr)", -2.0, 5.0, 1.5)
    tx_freq_24h = st.slider("Tx Frequency (24 Hrs)", -2.0, 5.0, 0.5)
    distance_km = st.slider("Distance From Home Score", -2.0, 5.0, 0.4)
    device_trust = st.slider("Device Trust Score", -4.0, 3.0, -0.5)

with col2:
    merchant_risk = st.slider("Merchant Risk Index", -3.0, 4.0, 0.3)
    spend_ratio = st.slider("Avg Spend Ratio", -3.0, 4.0, 0.4)
    ip_rep = st.slider("IP Reputation Score", -4.0, 3.0, -0.2)
    foreign_flag = st.selectbox("Foreign Currency Tx", [0, 1])
    night_flag = st.selectbox("Night Time Tx", [0, 1])
    failed_pins = st.slider("Failed PIN Attempts", 0, 5, 0)

velocity_ratio = tx_freq_1h / (abs(tx_freq_24h) + 1.0)
amount_trust_ratio = tx_amount / (abs(device_trust) + 1.0)

signals = []
if tx_freq_1h > 1.0:
    signals.append("High 1-hour velocity")
if foreign_flag == 1:
    signals.append("Foreign currency")
if failed_pins >= 3:
    signals.append("Multiple failed PIN attempts")
if device_trust < 0:
    signals.append("Low device trust")

if st.button("Run LangGraph Compliance Pipeline"):
    initial_state = {
        "features": [
            tx_amount, account_age, tx_freq_1h, tx_freq_24h,
            distance_km, device_trust, merchant_risk, spend_ratio,
            ip_rep, foreign_flag, night_flag, failed_pins,
            velocity_ratio, amount_trust_ratio
        ],
        "risk_signals": signals,
        "fraud_prob": 0.0,
        "retrieved_policy": "",
        "policy_id": "",
        "final_decision": "",
        "audit_summary": "",
        "latencies": {}
    }
    
    final_state = agent_app.invoke(initial_state)
    
    st.subheader("Agent Workflow Output")
    m1, m2, m3 = st.columns(3)
    m1.metric("Fraud Score", f"{final_state['fraud_prob']*100:.2f}%")
    m2.metric("Matched Policy", final_state["policy_id"])
    m3.metric("Total Latency", f"{sum(final_state['latencies'].values()):.1f} ms")
    
    if "BLOCK" in final_state["final_decision"]:
        st.error(f"Decision: {final_state['final_decision']}")
    elif "2FA" in final_state["final_decision"]:
        st.warning(f"Decision: {final_state['final_decision']}")
    else:
        st.success(f"Decision: {final_state['final_decision']}")
        
    st.info(f"**Compliance Audit Note:** {final_state['audit_summary']}")
    st.json(final_state["latencies"])
