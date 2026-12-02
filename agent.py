from datetime import datetime
from typing import Any

from langchain_core.messages import SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from api import create_llm
from tools import TOOL_KIT


class Agent:
    def __init__(self, instructions: str, model: str | None = None):
        llm = create_llm(model=model)

        model_with_tools = llm.bind_tools(TOOL_KIT)

        def call_model(state: MessagesState) -> dict[str, Any]:
            response = model_with_tools.invoke([SystemMessage(content=instructions), *state["messages"]])
            return {"messages": [response]}

        graph = StateGraph(MessagesState)
        graph.add_node("agent", call_model)
        graph.add_node("tools", ToolNode(TOOL_KIT))
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", tools_condition)
        graph.add_edge("tools", "agent")
        self.graph = graph.compile(name="energy_advisor")

    def invoke(self, question: str, context: str | None = None) -> dict[str, Any]:
        """
        Ask the Energy Advisor a question about energy optimization.
        
        Args:
            question (str): The user's question about energy optimization
            context (str | None): Optional location or other user context.
        
        Returns:
            dict: Graph response containing the conversation messages.
        """
        
        today = datetime.now().date().isoformat()
        messages = [("system", f"Current date in the system's local time: {today}.")]
        if context:
            messages.append(("system", context))
        messages.append(("user", question))
        return self.graph.invoke(input={"messages": messages})

    def get_agent_tools(self):
        """Get list of available tools for the Energy Advisor"""
        return [t.name for t in TOOL_KIT]

