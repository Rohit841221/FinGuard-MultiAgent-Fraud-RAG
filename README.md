FinGuard AI: Multi-Agent Payment Fraud & Compliance System

An end-to-end FinTech AI prototype that combines real-time Machine Learning fraud risk scoring with a LangGraph multi-agent workflow and FAISS RAG policy retrieval engine.

Problem Statement

1. Severe Class Imbalance & Latency: Digital payment platforms face extreme class imbalance (~1–2% fraud rate) and require millisecond-level risk scoring without blocking genuine customers.
2. Explainable Compliance Decisions: A raw probability score alone is not actionable for fraud operations. Analysts need policy-backed justifications (e.g., when to trigger 2FA vs. block a card).

System Architecture (LangGraph Stateful Workflow)

• Node 1 (ml_risk_agent): Runs a class-balanced Random Forest model (ROC-AUC: 0.8235) with domain-engineered velocity and device-trust ratios to compute fraud probability.
• Node 2 (policy_rag_agent): Uses Hugging Face embeddings (sentence-transformers/all-MiniLM-L6-v2) and FAISS to retrieve matching compliance rules based on detected risk signals.
• Node 3 (compliance_decision_agent): Synthesizes ML risk scores and retrieved policies into an actionable decision (APPROVE, 2FA CHALLENGE, or BLOCK) alongside node-wise inference latency telemetry.

Tech Stack

• Language: Python 3.10
• Agent Orchestration & RAG: LangGraph, LangChain, FAISS, Hugging Face SentenceTransformers
• Machine Learning: Scikit-Learn, Pandas, NumPy, Joblib
• Deployment: Streamlit Community Cloud

Repository Structure

• app.py: Streamlit application running the compiled LangGraph multi-agent pipeline.
• fraud_detection_pipeline.pkl: Serialized Random Forest model, StandardScaler, and feature schema.
• requirements.txt: Python dependencies for cloud deployment.
