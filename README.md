# LangGraph Multi-Agent System with MCP Integration

This project demonstrates how to create sophisticated multi-agent systems using LangGraph with tool integration and Model Context Protocol (MCP) server support.

## 🚀 Features

- **Multiple Specialized Agents**: Research, Analysis, and File Management agents
- **Tool Integration**: Each agent has access to specialized tools
- **MCP Server Support**: Integration with external MCP servers for extended functionality
- **Intelligent Routing**: Coordinator agent routes tasks to appropriate specialists
- **State Management**: Persistent state across agent interactions
- **Checkpointing**: Conversation persistence using SQLite
- **Async Support**: Full async/await support for better performance

## 📋 Prerequisites

- Python 3.8+
- OpenAI API key (set as `OPENAI_API_KEY` environment variable)

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone https://github.com/kash-aegeos/langraph-multi-agent-system.git
cd langraph-multi-agent-system
```

2. **Create a virtual environment**:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**:
```bash
cp env.example .env
# Edit .env with your OpenAI API key
export OPENAI_API_KEY="your-openai-api-key-here"
```

## 🏗️ Architecture

### Agent Types

1. **Research Agent**
   - Web search capabilities
   - Database querying
   - Information gathering and synthesis

2. **Analysis Agent**
   - Mathematical calculations
   - Data analysis and processing
   - Statistical computations

3. **File Management Agent**
   - File read/write operations
   - Document management
   - Directory operations

4. **Coordinator Agent**
   - Task routing and delegation
   - Workflow orchestration
   - Agent coordination

### Tools Available

- `web_search_tool`: Search the web for information
- `database_query_tool`: Execute SQL queries
- `file_operations_tool`: Read, write, and list files
- `calculation_tool`: Perform mathematical calculations

### MCP Server Tools

- `weather_lookup`: Get weather information
- `stock_price`: Retrieve stock prices
- `translate_text`: Translate text between languages
- `sentiment_analysis`: Analyze text sentiment
- `code_executor`: Execute safe Python code
- `data_processor`: Process and analyze data

## 🚀 Quick Start

### 1. Run the Simple Demo

```bash
python simple_example.py
```

Choose option 1 for a pre-defined demo with example tasks.

### 2. Interactive Mode

```bash
python simple_example.py
```

Choose option 2 to interact with the system directly.

### 3. Start MCP Server (Optional)

In a separate terminal:

```bash
python mcp_server_example.py
```

The MCP server will start on `http://localhost:8000`.

### 4. Test the System

```bash
python simple_example.py
```

Choose option 3 for a quick system test.

## 📝 Usage Examples

### Basic Agent Interaction

```python
import asyncio
from langraph_agents_example import create_multi_agent_graph, AgentState

async def main():
    # Create the multi-agent system
    app = await create_multi_agent_graph()
    
    # Define a task
    task = "Calculate the square root of 144"
    
    # Create initial state
    initial_state = AgentState(
        messages=[{"role": "human", "content": task}]
    )
    
    # Execute the task
    result = await app.ainvoke(initial_state)
    print(f"Result: {result.messages[-1]['content']}")

asyncio.run(main())
```

### Custom Tool Creation

```python
from langchain_core.tools import tool

@tool
def custom_analysis_tool(data: str) -> str:
    """Perform custom analysis on data"""
    # Your custom logic here
    return f"Analysis result for: {data}"

# Add to your agent
agent.tools.append(custom_analysis_tool)
```

### MCP Server Integration

```python
from langraph_agents_example import MCPServerClient

# Connect to MCP server
mcp_client = MCPServerClient("http://localhost:8000")

# Use MCP tools
weather_data = await mcp_client.call_tool(
    "weather_lookup", 
    {"location": "San Francisco"}
)
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with:

```bash
OPENAI_API_KEY=your-openai-api-key-here
OPENAI_MODEL=gpt-4
OPENAI_TEMPERATURE=0.1
MCP_SERVER_URL=http://localhost:8000
```

### Agent Configuration

You can customize agent behavior in `config.py`:

```python
AGENT_CONFIG = {
    "research_agent": {
        "max_iterations": 5,
        "tools": ["web_search_tool", "database_query_tool"],
        "system_message": "Your custom system message here"
    }
}
```

## 🧪 Testing

Run the test suite:

```bash
pytest test_agents.py -v
```

Test individual components:

```bash
# Test MCP server
python mcp_server_example.py test

# Quick system test
python simple_example.py
# Choose option 3
```

## 📊 Monitoring and Debugging

### State Inspection

```python
# Check agent state
print(f"Current agent: {state.current_agent}")
print(f"Tools used: {state.tools_used}")
print(f"Message history: {state.messages}")
```

### Enable Debug Logging

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🔐 Security Considerations

- **Code Execution**: The code executor tool has limited capabilities for security
- **File Operations**: File tools should be restricted to safe directories
- **API Keys**: Store API keys securely using environment variables
- **Input Validation**: All tool inputs are validated before execution

## 📈 Performance Optimization

- **Async Operations**: All operations are async for better concurrency
- **Connection Pooling**: Database connections are pooled
- **Caching**: Results can be cached for repeated queries
- **Batch Processing**: Multiple operations can be batched

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 🆘 Troubleshooting

### Common Issues

1. **OpenAI API Key Not Set**
   ```bash
   export OPENAI_API_KEY="your-key-here"
   ```

2. **MCP Server Connection Failed**
   - Ensure the MCP server is running: `python mcp_server_example.py`
   - Check the URL in your configuration

3. **Import Errors**
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Activate your virtual environment

4. **Tool Execution Errors**
   - Verify tool parameters are correct
   - Check file permissions for file operations

### Getting Help

- Check the logs in `./logs/agents.log`
- Run the quick test: `python simple_example.py` (option 3)
- Review the example code in `simple_example.py`

## 📚 Additional Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [LangChain Tools](https://python.langchain.com/docs/modules/agents/tools/)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [OpenAI API Documentation](https://platform.openai.com/docs/)

## 📄 License

This project is licensed under the MIT License.

---

**Happy Building! 🎉**
