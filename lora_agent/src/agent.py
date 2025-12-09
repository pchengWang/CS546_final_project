import os
from typing import Annotated, Literal, TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph, START
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

from lora_backend import LoraEngine
from config import OPENAI_API_KEY, PATIENT_DATA_ROOT

engine = LoraEngine()

WINDOW_SIZE = 16 

def get_patient_context(patient_id: str) -> str:
    """
    Reads the patient history and slices it to the Demographics + Last 16 events.
    """
    file_path = os.path.join(PATIENT_DATA_ROOT, f"{patient_id}.txt")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Serialized context for {patient_id} not found.")

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Extract Demographics
    # first line is demographics
    # e.g., [DEMO] [AGE 65-74] [SEX=FEMALE]...
    demographics = ""
    events = []

    for line in lines:
        line = line.strip()
        if not line: continue
        
        if line.startswith("[DEMO]"):
            demographics = line
        else:
            events.append(line)

    if len(events) > WINDOW_SIZE:
        latest_window = events[-WINDOW_SIZE:]
    else:
        latest_window = events
        
    context_str = f"{demographics}\n" + "\n".join(latest_window)
    
    return context_str

def setup_tools():

    @tool
    def call_decision_model(patient_id: str, task_name: str) -> str:
        """
        Runs the clinical decision model for a specific patient and task.
        
        Args:
            patient_id: The unique ID (e.g., 'pt_101').
            task_name: One of ['length_of_stay', 'anemia', 'pancreatic_cancer'].
        """
        print(f"--- [Tool] Processing {task_name} for {patient_id} ---")
        
        try:
            history_context = get_patient_context(patient_id)
            
            outcome = engine.predict(
                patient_id=patient_id, 
                task_name=task_name,
                history_context=history_context
            )
            
            return (
                f"Model Prediction: {outcome['prediction']}\n"
                f"Confidence Score: {outcome['confidence']:.4f}\n"
                f"Full Probabilities: {outcome['all_probabilities']}"
            )

        except FileNotFoundError:
            return f"Error: Patient {patient_id} has no serialized record."
        except Exception as e:
            return f"System Error: {str(e)}"
    
    return [call_decision_model]
    
    
class State(TypedDict):
    messages: Annotated[list, add_messages]
    patient_id: str
    
    
tools = setup_tools()
tool_node = ToolNode(tools)
llm = ChatOpenAI(model="gpt-4.1-mini", OPENAI_API_KEY=OPENAI_API_KEY)
llm_with_tools = llm.bind_tools(tools)


def router_node(state: State):
    # Inject the patient_id into the system prompt so the LLM knows which patient it is handling
    pid = state.get("patient_id", "Unknown")
    system_message = SystemMessage(content=f"You are a clinical decision support agent. You are analyzing Patient ID: {pid}. Use this ID for all tool calls.")
    
    # We must prepend the system message to the history for the LLM call
    # And use llm_with_tools so the model can actually call the functions
    messages = [system_message] + state["messages"]
    
    return {"messages": [llm_with_tools.invoke(messages)]}

def should_continue(state: State) -> Literal["tools", END]:
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return END

memory = MemorySaver()

# 3. Build Workflow
workflow = StateGraph(State)

workflow.add_node("router", router_node)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "router")
workflow.add_conditional_edges("router", should_continue)
workflow.add_edge("tools", "router") # Loop back to router after tool use

# Export the compiled app
agent_app = workflow.compile(checkpointer=memory)

