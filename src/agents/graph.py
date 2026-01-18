import os
import json
from langgraph.graph import StateGraph, END
from groq import Groq
from src.agents.state import AgentState
from dotenv import load_dotenv

load_dotenv()

# Initialize Groq Client
client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)

# Configuration
MODEL_NAME = "openai/gpt-oss-120b"

# Load Rules Data
try:
    with open("data/policies.json", "r") as f:
        POLICY_DB = json.load(f)
except:
    POLICY_DB = []

# --- HELPER: Direct LLM Call ---
def call_llm(system_prompt, user_content):
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            temperature=0.0, 
            max_tokens=800
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

# --- NODES ---

def extract_node(state: AgentState):
    """Node 1: Extract structured data"""
    print(f"--- 1. Extracting Clinical Data ---")
    text = state['patient_text']
    
    system_prompt = """You are a medical data extractor. Extract:
    - Patient Name
    - Policy ID (e.g. SBI_001, MAX_001)
    - Policy Tenure Months (Numeric)
    - Procedure Request
    - Clinical History Summary
    
    Return ONLY valid JSON."""
    
    response = call_llm(system_prompt, text)
    
    try:
        clean_text = response.replace("```json", "").replace("```", "").strip()
        data = json.loads(clean_text)
    except:
        data = {"error": "Parsing Failed", "raw": response}
        
    print(f"DEBUG: Extracted Data: {data}")    
    return {"patient_data": data}

def retrieve_node(state: AgentState):
    """Node 2: JSON Retrieval"""
    print("--- 2. Retrieving Policy Rules ---")
    patient_data = state['patient_data']
    policy_id_target = patient_data.get('policy_id', '')
    if not policy_id_target:
        policy_id_target = patient_data.get('Policy ID', '') 
    
    matched_rules = []
   
    for policy in POLICY_DB:
        p_id = policy.get('policy_id', '')
        p_name = policy.get('policy_name', '')
        
       
        if (p_id and str(p_id) in str(policy_id_target)) or (p_name and str(p_name) in str(policy_id_target)):
            matched_rules.append(json.dumps(policy, indent=2))
            
    if not matched_rules:
        matched_rules = ["No specific policy matched in DB."]
        
    return {"retrieved_docs": matched_rules}

def reason_node(state: AgentState):
    """Node 3: Reasoning"""
    print("--- 3. Reasoning & Decision ---")
    data = state['patient_data']
    docs = "\n\n".join(state['retrieved_docs'])
    
    system_prompt = """You are a Senior Medical Reviewer.
    Data: {data}
    Rules: {docs}
    
    Task: Compare Patient Tenure vs Waiting Periods. Check Exclusions.
    Output JSON: {"final_decision": "APPROVED"|"DENIED", "final_reason": "..."}"""
    
    user_input = f"Patient Data: {json.dumps(data)}\nPolicy Rules: {docs}"
    
    response = call_llm(system_prompt, user_input)
    
    try:
        clean_text = response.replace("```json", "").replace("```", "").strip()
        final_json = json.loads(clean_text)
        return {
            "final_decision": final_json.get('final_decision', 'ERROR'), 
            "final_reason": final_json.get('final_reason', 'Parsing Error')
        }
    except:
        return {"final_decision": "ERROR", "final_reason": response}


workflow = StateGraph(AgentState)
workflow.add_node("extractor", extract_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("reasoner", reason_node)

workflow.set_entry_point("extractor")
workflow.add_edge("extractor", "retriever")
workflow.add_edge("retriever", "reasoner")
workflow.add_edge("reasoner", END)

app = workflow.compile()
