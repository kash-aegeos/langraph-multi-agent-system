"""
LangGraph Agents with Tools and MCP Servers Example
==================================================

This example demonstrates how to create multiple agents with different tools
and integrate them with MCP servers for enhanced functionality.
"""

import asyncio
import json
from typing import Dict, List, Any, Optional
from datetime import datetime
import httpx
import sqlite3
from pathlib import Path

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor, ToolInvocation
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field

# =============================================================================
# 1. DEFINE AGENT STATE
# =============================================================================

class AgentState(BaseModel):
    """State shared across all agents in the graph"""
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    current_agent: Optional[str] = None
    task_context: Dict[str, Any] = Field(default_factory=dict)
    tools_used: List[str] = Field(default_factory=list)
    mcp_responses: Dict[str, Any] = Field(default_factory=dict)
    final_result: Optional[str] = None

# =============================================================================
# 2. CUSTOM TOOLS FOR AGENTS
# =============================================================================

@tool
def web_search_tool(query: str) -> str:
    """Search the web for information using a simulated search API"""
    # Simulate web search - in practice, integrate with real search APIs
    search_results = {
        "query": query,
        "results": [
            {"title": f"Result 1 for {query}", "snippet": f"Information about {query}..."},
            {"title": f"Result 2 for {query}", "snippet": f"More details on {query}..."},
        ],
        "timestamp": datetime.now().isoformat()
    }
    return json.dumps(search_results, indent=2)

@tool
def database_query_tool(sql_query: str) -> str:
    """Execute SQL queries against a local database"""
    try:
        # Create a simple in-memory database for demo
        conn = sqlite3.connect(':memory:')
        cursor = conn.cursor()
        
        # Create sample table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                name TEXT,
                email TEXT,
                role TEXT
            )
        ''')
        
        # Insert sample data
        sample_data = [
            (1, 'Alice Johnson', 'alice@company.com', 'engineer'),
            (2, 'Bob Smith', 'bob@company.com', 'manager'),
            (3, 'Carol Davis', 'carol@company.com', 'analyst')
        ]
        cursor.executemany('INSERT OR REPLACE INTO users VALUES (?, ?, ?, ?)', sample_data)
        
        # Execute the query
        cursor.execute(sql_query)
        results = cursor.fetchall()
        
        conn.close()
        return json.dumps({"query": sql_query, "results": results}, indent=2)
    
    except Exception as e:
        return f"Database error: {str(e)}"

@tool
def file_operations_tool(operation: str, filepath: str, content: str = "") -> str:
    """Perform file operations: read, write, or list files"""
    try:
        if operation == "read":
            with open(filepath, 'r') as f:
                return f.read()
        elif operation == "write":
            with open(filepath, 'w') as f:
                f.write(content)
            return f"Successfully wrote to {filepath}"
        elif operation == "list":
            path = Path(filepath)
            files = [str(f) for f in path.iterdir() if f.is_file()]
            return json.dumps(files, indent=2)
        else:
            return f"Unknown operation: {operation}"
    except Exception as e:
        return f"File operation error: {str(e)}"

@tool
def calculation_tool(expression: str) -> str:
    """Safely evaluate mathematical expressions"""
    try:
        # Simple safe evaluation - in practice, use a proper math parser
        allowed_chars = set('0123456789+-*/.() ')
        if all(c in allowed_chars for c in expression):
            result = eval(expression)
            return f"Result: {result}"
        else:
            return "Error: Invalid characters in expression"
    except Exception as e:
        return f"Calculation error: {str(e)}"

# =============================================================================
# 3. MCP SERVER INTEGRATION
# =============================================================================

class MCPServerClient:
    """Client for communicating with MCP servers"""
    
    def __init__(self, server_url: str):
        self.server_url = server_url
        self.client = httpx.AsyncClient()
    
    async def call_tool(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Call a tool on the MCP server"""
        try:
            response = await self.client.post(
                f"{self.server_url}/tools/{tool_name}",
                json={"parameters": parameters}
            )
            return response.json()
        except Exception as e:
            return {"error": f"MCP server error: {str(e)}"}
    
    async def list_tools(self) -> List[str]:
        """List available tools on the MCP server"""
        try:
            response = await self.client.get(f"{self.server_url}/tools")
            return response.json().get("tools", [])
        except Exception as e:
            return []

# =============================================================================
# 4. AGENT DEFINITIONS
# =============================================================================

class ResearchAgent:
    """Agent specialized in research and information gathering"""
    
    def __init__(self, llm: ChatOpenAI, mcp_client: Optional[MCPServerClient] = None):
        self.llm = llm
        self.mcp_client = mcp_client
        self.tools = [web_search_tool, database_query_tool]
        self.tool_executor = ToolExecutor(self.tools)
    
    async def execute(self, state: AgentState) -> AgentState:
        """Execute research tasks"""
        messages = state.messages
        
        # Add system message for research agent
        system_msg = SystemMessage(content="""
        You are a research agent specialized in gathering and analyzing information.
        You have access to web search and database query tools.
        Use these tools to find relevant information and provide comprehensive answers.
        """)
        
        # Get the latest human message
        if messages:
            latest_msg = messages[-1]
            
            # Create messages for LLM
            llm_messages = [system_msg, HumanMessage(content=latest_msg.get("content", ""))]
            
            # Get LLM response with tool calls
            response = await self.llm.ainvoke(llm_messages)
            
            # Execute any tool calls
            if hasattr(response, 'tool_calls') and response.tool_calls:
                for tool_call in response.tool_calls:
                    tool_result = await self.tool_executor.ainvoke(
                        ToolInvocation(
                            tool=tool_call["name"],
                            tool_input=tool_call["args"]
                        )
                    )
                    state.tools_used.append(tool_call["name"])
            
            # Add response to messages
            state.messages.append({
                "role": "assistant",
                "content": response.content,
                "agent": "research_agent",
                "timestamp": datetime.now().isoformat()
            })
        
        state.current_agent = "research_agent"
        return state

class AnalysisAgent:
    """Agent specialized in data analysis and processing"""
    
    def __init__(self, llm: ChatOpenAI, mcp_client: Optional[MCPServerClient] = None):
        self.llm = llm
        self.mcp_client = mcp_client
        self.tools = [calculation_tool, database_query_tool]
        self.tool_executor = ToolExecutor(self.tools)
    
    async def execute(self, state: AgentState) -> AgentState:
        """Execute analysis tasks"""
        messages = state.messages
        
        system_msg = SystemMessage(content="""
        You are an analysis agent specialized in data processing and mathematical calculations.
        You can perform calculations, analyze data patterns, and provide insights.
        Use the available tools to process numerical data and generate reports.
        """)
        
        if messages:
            latest_msg = messages[-1]
            llm_messages = [system_msg, HumanMessage(content=latest_msg.get("content", ""))]
            
            response = await self.llm.ainvoke(llm_messages)
            
            # Handle tool calls
            if hasattr(response, 'tool_calls') and response.tool_calls:
                for tool_call in response.tool_calls:
                    tool_result = await self.tool_executor.ainvoke(
                        ToolInvocation(
                            tool=tool_call["name"],
                            tool_input=tool_call["args"]
                        )
                    )
                    state.tools_used.append(tool_call["name"])
            
            state.messages.append({
                "role": "assistant",
                "content": response.content,
                "agent": "analysis_agent",
                "timestamp": datetime.now().isoformat()
            })
        
        state.current_agent = "analysis_agent"
        return state

class FileManagementAgent:
    """Agent specialized in file operations and document management"""
    
    def __init__(self, llm: ChatOpenAI, mcp_client: Optional[MCPServerClient] = None):
        self.llm = llm
        self.mcp_client = mcp_client
        self.tools = [file_operations_tool]
        self.tool_executor = ToolExecutor(self.tools)
    
    async def execute(self, state: AgentState) -> AgentState:
        """Execute file management tasks"""
        messages = state.messages
        
        system_msg = SystemMessage(content="""
        You are a file management agent specialized in document operations.
        You can read, write, and list files. Help users manage their documents efficiently.
        Always be careful with file operations and confirm destructive actions.
        """)
        
        if messages:
            latest_msg = messages[-1]
            llm_messages = [system_msg, HumanMessage(content=latest_msg.get("content", ""))]
            
            response = await self.llm.ainvoke(llm_messages)
            
            # Handle tool calls
            if hasattr(response, 'tool_calls') and response.tool_calls:
                for tool_call in response.tool_calls:
                    tool_result = await self.tool_executor.ainvoke(
                        ToolInvocation(
                            tool=tool_call["name"],
                            tool_input=tool_call["args"]
                        )
                    )
                    state.tools_used.append(tool_call["name"])
            
            state.messages.append({
                "role": "assistant",
                "content": response.content,
                "agent": "file_management_agent",
                "timestamp": datetime.now().isoformat()
            })
        
        state.current_agent = "file_management_agent"
        return state

# =============================================================================
# 5. COORDINATOR AGENT
# =============================================================================

class CoordinatorAgent:
    """Coordinator agent that routes tasks to appropriate specialized agents"""
    
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
    
    async def route_task(self, state: AgentState) -> str:
        """Determine which agent should handle the current task"""
        if not state.messages:
            return "research_agent"
        
        latest_msg = state.messages[-1]
        content = latest_msg.get("content", "").lower()
        
        # Simple routing logic - in practice, use more sophisticated NLP
        if any(word in content for word in ["calculate", "math", "analyze", "statistics"]):
            return "analysis_agent"
        elif any(word in content for word in ["file", "document", "read", "write", "save"]):
            return "file_management_agent"
        else:
            return "research_agent"

# =============================================================================
# 6. LANGGRAPH WORKFLOW
# =============================================================================

async def create_multi_agent_graph():
    """Create a multi-agent LangGraph workflow"""
    
    # Initialize LLM
    llm = ChatOpenAI(model="gpt-4", temperature=0.1)
    
    # Initialize MCP client (optional)
    mcp_client = MCPServerClient("http://localhost:8000")  # Adjust URL as needed
    
    # Initialize agents
    coordinator = CoordinatorAgent(llm)
    research_agent = ResearchAgent(llm, mcp_client)
    analysis_agent = AnalysisAgent(llm, mcp_client)
    file_agent = FileManagementAgent(llm, mcp_client)
    
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Define nodes
    async def coordinator_node(state: AgentState) -> AgentState:
        next_agent = await coordinator.route_task(state)
        state.current_agent = next_agent
        return state
    
    async def research_node(state: AgentState) -> AgentState:
        return await research_agent.execute(state)
    
    async def analysis_node(state: AgentState) -> AgentState:
        return await analysis_agent.execute(state)
    
    async def file_node(state: AgentState) -> AgentState:
        return await file_agent.execute(state)
    
    # Add nodes to graph
    workflow.add_node("coordinator", coordinator_node)
    workflow.add_node("research_agent", research_node)
    workflow.add_node("analysis_agent", analysis_node)
    workflow.add_node("file_management_agent", file_node)
    
    # Define routing logic
    def route_to_agent(state: AgentState) -> str:
        return state.current_agent or "research_agent"
    
    # Add edges
    workflow.set_entry_point("coordinator")
    workflow.add_conditional_edges(
        "coordinator",
        route_to_agent,
        {
            "research_agent": "research_agent",
            "analysis_agent": "analysis_agent", 
            "file_management_agent": "file_management_agent"
        }
    )
    
    # All agents can end the workflow
    workflow.add_edge("research_agent", END)
    workflow.add_edge("analysis_agent", END)
    workflow.add_edge("file_management_agent", END)
    
    # Add checkpointing for persistence
    checkpointer = SqliteSaver.from_conn_string(":memory:")
    
    # Compile the graph
    app = workflow.compile(checkpointer=checkpointer)
    
    return app

# =============================================================================
# 7. EXAMPLE USAGE AND TESTING
# =============================================================================

async def run_example():
    """Run example interactions with the multi-agent system"""
    
    # Create the graph
    app = await create_multi_agent_graph()
    
    # Example tasks
    tasks = [
        "Search for information about artificial intelligence trends in 2024",
        "Calculate the compound interest for $10000 at 5% annual rate for 10 years",
        "Create a summary report and save it to a file called 'ai_trends_summary.txt'",
        "Analyze the user data in our database and find patterns"
    ]
    
    for i, task in enumerate(tasks):
        print(f"\n{'='*60}")
        print(f"TASK {i+1}: {task}")
        print('='*60)
        
        # Create initial state
        initial_state = AgentState(
            messages=[{"role": "human", "content": task}],
            task_context={"task_id": i+1, "task": task}
        )
        
        # Run the workflow
        config = {"configurable": {"thread_id": f"task_{i+1}"}}
        
        try:
            result = await app.ainvoke(initial_state, config=config)
            
            print(f"Agent Used: {result.current_agent}")
            print(f"Tools Used: {result.tools_used}")
            print(f"Response: {result.messages[-1]['content'] if result.messages else 'No response'}")
            
        except Exception as e:
            print(f"Error executing task: {str(e)}")

# =============================================================================
# 8. MCP SERVER EXAMPLE
# =============================================================================

class SimpleMCPServer:
    """Simple MCP server implementation for demonstration"""
    
    def __init__(self):
        self.tools = {
            "weather_lookup": self.weather_lookup,
            "stock_price": self.stock_price,
            "translate_text": self.translate_text
        }
    
    async def weather_lookup(self, location: str) -> Dict[str, Any]:
        """Mock weather lookup tool"""
        return {
            "location": location,
            "temperature": "22°C",
            "condition": "Sunny",
            "humidity": "60%",
            "timestamp": datetime.now().isoformat()
        }
    
    async def stock_price(self, symbol: str) -> Dict[str, Any]:
        """Mock stock price lookup tool"""
        return {
            "symbol": symbol,
            "price": "$150.25",
            "change": "+2.5%",
            "timestamp": datetime.now().isoformat()
        }
    
    async def translate_text(self, text: str, target_language: str) -> Dict[str, Any]:
        """Mock translation tool"""
        return {
            "original_text": text,
            "translated_text": f"[Translated to {target_language}]: {text}",
            "target_language": target_language,
            "confidence": 0.95
        }
    
    async def handle_request(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Handle incoming tool requests"""
        if tool_name in self.tools:
            return await self.tools[tool_name](**parameters)
        else:
            return {"error": f"Unknown tool: {tool_name}"}

# =============================================================================
# 9. MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("🚀 Starting LangGraph Multi-Agent System with MCP Integration")
    print("=" * 70)
    
    # Run the example
    asyncio.run(run_example())
    
    print("\n✅ Multi-Agent System Demo Complete!")
    print("\nKey Features Demonstrated:")
    print("- Multiple specialized agents (Research, Analysis, File Management)")
    print("- Tool integration with each agent")
    print("- Coordinator agent for task routing")
    print("- State management across agents")
    print("- MCP server integration capability")
    print("- Checkpointing for conversation persistence")
