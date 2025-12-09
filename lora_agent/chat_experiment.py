from src.agent import agent_app
from langchain_core.messages import HumanMessage

def run_chat_session(user_query, patient_id, session_id):
    config = {"configurable": {"thread_id": session_id}}
    # Pass patient_id into the state so the agent knows who to focus on
    inputs = {
        "messages": [HumanMessage(content=user_query)],
        "patient_id": patient_id
    }
    final_state = agent_app.invoke(inputs, config=config)
    
    return final_state["messages"][-1].content

if __name__ == "__main__":
    print("--- Clinical Decision Support Experiment ---\n")

    # Patient IDs for testing
    patient_ids = ["115967097", "115967120", "115967111", "115967099", "115967122", "115967096"]

    tasks = [
        ("length_of_stay", "What is the predicted length of stay for this patient?"),
        ("pancreatic_cancer", "Assess the risk of pancreatic cancer for this patient."),
        ("anemia", "Does this patient show signs of anemia?")
    ]

    for pid in patient_ids:
        print(f"\n{'='*60}")
        print(f"Processing Patient ID: {pid}")
        print(f"{'='*60}")
        
        session_id = f"research_session_{pid}"
        
        # 1. Run all 3 clinical tasks
        for task_key, query in tasks:
            print(f"\n[Task: {task_key}]")
            response = run_chat_session(query, patient_id=pid, session_id=session_id)
            print(f"Agent: {response}")

        # 2. Follow-up Conversation (Memory Check)
        print(f"\n[Follow-up Conversation]")
        follow_up_1 = run_chat_session(
            "Based on all three results, what is the most concerning issue?", 
            patient_id=pid, 
            session_id=session_id
        )
        print(f"Agent: {follow_up_1}\n")
        
        follow_up_2 = run_chat_session(
            "Summarize the patient's overall status in one sentence.", 
            patient_id=pid, 
            session_id=session_id
        )
        print(f"Agent: {follow_up_2}\n")
