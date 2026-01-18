from src.agents.graph import app
import os
import glob

def run():
    files = glob.glob("data/patients/*.txt") + glob.glob("data/synthetic_patients/*.txt")
    
    for file_path in files:
        with open(file_path, "r") as f:
            text = f.read()
        
        initial_state = {"patient_text": text}
        final_state = app.invoke(initial_state)
        
        decision = final_state.get('final_decision', 'ERROR')
        reason = final_state.get('final_reason', 'No reason provided')
        
        print(f"✅  Decision: {decision}")
        print(f"📝  Reason: {reason}")
        print("-" * 50)

if __name__ == "__main__":
    run()