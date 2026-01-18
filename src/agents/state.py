from typing import TypedDict, List, Optional

class AgentState(TypedDict):
    patient_text: str
    patient_data: dict 
    retrieved_docs: List[str] 
    medical_necessity_check: str 
    policy_check: str 
    final_decision: str
    final_reason: str
