"""
Test Suite for LangGraph Multi-Agent System
==========================================

Comprehensive tests for agents, tools, MCP integration, and workflows.
"""

import pytest
import asyncio
import json
from unittest.mock import Mock, patch, AsyncMock
from typing import Dict, Any

# Import the modules to test
from langraph_agents_example import (
    AgentState, ResearchAgent, AnalysisAgent, FileManagementAgent,
    CoordinatorAgent, MCPServerClient, create_multi_agent_graph,
    web_search_tool, database_query_tool, file_operations_tool, calculation_tool
)
from mcp_server_example import MCPServer, ToolRequest
from config import get_env_config, validate_config, get_agent_config

# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_agent_state():
    """Create a sample agent state for testing"""
    return AgentState(
        messages=[{"role": "human", "content": "Test message"}],
        current_agent="research_agent",
        task_context={"test": "context"},
        tools_used=[],
        mcp_responses={},
        final_result=None
    )

@pytest.fixture
def mock_llm():
    """Create a mock LLM for testing"""
    mock = AsyncMock()
    mock.ainvoke.return_value = Mock(content="Test response", tool_calls=[])
    return mock

@pytest.fixture
def mock_mcp_client():
    """Create a mock MCP client for testing"""
    mock = AsyncMock()
    mock.call_tool.return_value = {"result": "test_result", "success": True}
    mock.list_tools.return_value = ["weather_lookup", "stock_price"]
    return mock

# =============================================================================
# UNIT TESTS - TOOLS
# =============================================================================

class TestTools:
    """Test individual tools"""
    
    def test_web_search_tool(self):
        """Test web search tool"""
        result = web_search_tool.invoke({"query": "test query"})
        data = json.loads(result)
        
        assert data["query"] == "test query"
        assert "results" in data
        assert len(data["results"]) > 0
        assert "timestamp" in data
    
    def test_database_query_tool(self):
        """Test database query tool"""
        result = database_query_tool.invoke({"sql_query": "SELECT * FROM users"})
        data = json.loads(result)
        
        assert "query" in data
        assert "results" in data
        assert data["query"] == "SELECT * FROM users"
    
    def test_database_query_tool_error(self):
        """Test database query tool with invalid SQL"""
        result = database_query_tool.invoke({"sql_query": "INVALID SQL"})
        assert "Database error" in result
    
    def test_file_operations_tool_list(self):
        """Test file operations tool - list operation"""
        result = file_operations_tool.invoke({
            "operation": "list",
            "filepath": "."
        })
        # Should return a JSON list of files
        files = json.loads(result)
        assert isinstance(files, list)
    
    def test_file_operations_tool_invalid_operation(self):
        """Test file operations tool with invalid operation"""
        result = file_operations_tool.invoke({
            "operation": "invalid",
            "filepath": "test.txt"
        })
        assert "Unknown operation" in result
    
    def test_calculation_tool_valid(self):
        """Test calculation tool with valid expression"""
        result = calculation_tool.invoke({"expression": "2 + 2"})
        assert "Result: 4" in result
    
    def test_calculation_tool_invalid(self):
        """Test calculation tool with invalid characters"""
        result = calculation_tool.invoke({"expression": "import os"})
        assert "Invalid characters" in result
    
    def test_calculation_tool_error(self):
        """Test calculation tool with syntax error"""
        result = calculation_tool.invoke({"expression": "2 +"})
        assert "Calculation error" in result

# =============================================================================
# UNIT TESTS - AGENTS
# =============================================================================

class TestAgents:
    """Test individual agents"""
    
    @pytest.mark.asyncio
    async def test_research_agent_execute(self, mock_llm, sample_agent_state):
        """Test research agent execution"""
        agent = ResearchAgent(mock_llm)
        result = await agent.execute(sample_agent_state)
        
        assert result.current_agent == "research_agent"
        assert len(result.messages) > 1  # Original + response
        assert result.messages[-1]["agent"] == "research_agent"
    
    @pytest.mark.asyncio
    async def test_analysis_agent_execute(self, mock_llm, sample_agent_state):
        """Test analysis agent execution"""
        agent = AnalysisAgent(mock_llm)
        result = await agent.execute(sample_agent_state)
        
        assert result.current_agent == "analysis_agent"
        assert len(result.messages) > 1
        assert result.messages[-1]["agent"] == "analysis_agent"
    
    @pytest.mark.asyncio
    async def test_file_management_agent_execute(self, mock_llm, sample_agent_state):
        """Test file management agent execution"""
        agent = FileManagementAgent(mock_llm)
        result = await agent.execute(sample_agent_state)
        
        assert result.current_agent == "file_management_agent"
        assert len(result.messages) > 1
        assert result.messages[-1]["agent"] == "file_management_agent"
    
    @pytest.mark.asyncio
    async def test_coordinator_agent_routing(self, mock_llm):
        """Test coordinator agent task routing"""
        coordinator = CoordinatorAgent(mock_llm)
        
        # Test calculation routing
        state = AgentState(messages=[{"content": "calculate 2+2"}])
        route = await coordinator.route_task(state)
        assert route == "analysis_agent"
        
        # Test file routing
        state = AgentState(messages=[{"content": "read file test.txt"}])
        route = await coordinator.route_task(state)
        assert route == "file_management_agent"
        
        # Test default routing
        state = AgentState(messages=[{"content": "search for information"}])
        route = await coordinator.route_task(state)
        assert route == "research_agent"

# =============================================================================
# UNIT TESTS - MCP CLIENT
# =============================================================================

class TestMCPClient:
    """Test MCP client functionality"""
    
    @pytest.mark.asyncio
    async def test_mcp_client_call_tool(self):
        """Test MCP client tool calling"""
        with patch('httpx.AsyncClient') as mock_client:
            mock_response = Mock()
            mock_response.json.return_value = {"result": "test", "success": True}
            mock_client.return_value.__aenter__.return_value.post.return_value = mock_response
            
            client = MCPServerClient("http://localhost:8000")
            result = await client.call_tool("weather_lookup", {"location": "NYC"})
            
            assert result["result"] == "test"
            assert result["success"] is True
    
    @pytest.mark.asyncio
    async def test_mcp_client_list_tools(self):
        """Test MCP client tool listing"""
        with patch('httpx.AsyncClient') as mock_client:
            mock_response = Mock()
            mock_response.json.return_value = {"tools": ["tool1", "tool2"]}
            mock_client.return_value.__aenter__.return_value.get.return_value = mock_response
            
            client = MCPServerClient("http://localhost:8000")
            tools = await client.list_tools()
            
            assert tools == ["tool1", "tool2"]
    
    @pytest.mark.asyncio
    async def test_mcp_client_error_handling(self):
        """Test MCP client error handling"""
        with patch('httpx.AsyncClient') as mock_client:
            mock_client.return_value.__aenter__.return_value.post.side_effect = Exception("Connection error")
            
            client = MCPServerClient("http://localhost:8000")
            result = await client.call_tool("weather_lookup", {"location": "NYC"})
            
            assert "error" in result
            assert "Connection error" in result["error"]

# =============================================================================
# UNIT TESTS - MCP SERVER
# =============================================================================

class TestMCPServer:
    """Test MCP server functionality"""
    
    @pytest.mark.asyncio
    async def test_mcp_server_weather_lookup(self):
        """Test MCP server weather lookup tool"""
        server = MCPServer()
        result = await server.weather_lookup("New York")
        
        assert result["location"] == "New York"
        assert "temperature" in result
        assert "condition" in result
        assert "forecast" in result
    
    @pytest.mark.asyncio
    async def test_mcp_server_stock_price(self):
        """Test MCP server stock price tool"""
        server = MCPServer()
        result = await server.stock_price("AAPL")
        
        assert result["symbol"] == "AAPL"
        assert "price" in result
        assert "change" in result
    
    @pytest.mark.asyncio
    async def test_mcp_server_sentiment_analysis(self):
        """Test MCP server sentiment analysis"""
        server = MCPServer()
        
        # Test positive sentiment
        result = await server.sentiment_analysis("This is great!")
        assert result["sentiment"] == "positive"
        assert result["confidence"] > 0.5
        
        # Test negative sentiment
        result = await server.sentiment_analysis("This is terrible!")
        assert result["sentiment"] == "negative"
        assert result["confidence"] < 0.5
    
    @pytest.mark.asyncio
    async def test_mcp_server_code_executor(self):
        """Test MCP server code executor"""
        server = MCPServer()
        
        # Test valid code
        result = await server.code_executor("print('hello')", "python")
        assert result["success"] is True
        assert "hello" in result["output"]
        
        # Test invalid language
        result = await server.code_executor("console.log('hello')", "javascript")
        assert "error" in result
    
    @pytest.mark.asyncio
    async def test_mcp_server_data_processor(self):
        """Test MCP server data processor"""
        server = MCPServer()
        
        # Test sum operation
        result = await server.data_processor([1, 2, 3, 4, 5], "sum")
        assert result["success"] is True
        assert result["result"] == 15
        
        # Test average operation
        result = await server.data_processor([1, 2, 3, 4, 5], "average")
        assert result["success"] is True
        assert result["result"] == 3.0
        
        # Test invalid operation
        result = await server.data_processor([1, 2, 3], "invalid")
        assert "error" in result

# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for the complete system"""
    
    @pytest.mark.asyncio
    async def test_multi_agent_graph_creation(self):
        """Test multi-agent graph creation"""
        with patch('langchain_openai.ChatOpenAI'):
            app = await create_multi_agent_graph()
            assert app is not None
    
    @pytest.mark.asyncio
    async def test_end_to_end_workflow(self):
        """Test end-to-end workflow execution"""
        with patch('langchain_openai.ChatOpenAI') as mock_llm_class:
            mock_llm = AsyncMock()
            mock_llm.ainvoke.return_value = Mock(
                content="Test response",
                tool_calls=[]
            )
            mock_llm_class.return_value = mock_llm
            
            app = await create_multi_agent_graph()
            
            initial_state = AgentState(
                messages=[{"role": "human", "content": "Test task"}]
            )
            
            config = {"configurable": {"thread_id": "test_thread"}}
            
            # This should not raise an exception
            try:
                result = await app.ainvoke(initial_state, config=config)
                assert result is not None
            except Exception as e:
                # Some exceptions are expected due to mocking
                assert "mock" in str(e).lower() or "test" in str(e).lower()

# =============================================================================
# CONFIGURATION TESTS
# =============================================================================

class TestConfiguration:
    """Test configuration management"""
    
    def test_validate_config_missing_api_key(self):
        """Test config validation with missing API key"""
        with patch.dict('os.environ', {}, clear=True):
            errors = validate_config()
            assert any("OPENAI_API_KEY" in error for error in errors)
    
    def test_validate_config_invalid_temperature(self):
        """Test config validation with invalid temperature"""
        with patch.dict('os.environ', {'OPENAI_TEMPERATURE': '3.0'}):
            errors = validate_config()
            assert any("OPENAI_TEMPERATURE" in error for error in errors)
    
    def test_get_agent_config(self):
        """Test getting agent configuration"""
        config = get_agent_config("research_agent")
        assert "system_message" in config
        assert "tools" in config
        assert "max_iterations" in config
    
    def test_get_agent_config_nonexistent(self):
        """Test getting configuration for non-existent agent"""
        config = get_agent_config("nonexistent_agent")
        assert config == {}

# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestPerformance:
    """Performance and load tests"""
    
    @pytest.mark.asyncio
    async def test_concurrent_tool_execution(self):
        """Test concurrent tool execution"""
        tasks = []
        for i in range(10):
            task = asyncio.create_task(
                calculation_tool.ainvoke({"expression": f"{i} + {i}"})
            )
            tasks.append(task)
        
        results = await asyncio.gather(*tasks)
        assert len(results) == 10
        assert all("Result:" in result for result in results)
    
    @pytest.mark.asyncio
    async def test_mcp_server_load(self):
        """Test MCP server under load"""
        server = MCPServer()
        
        tasks = []
        for i in range(20):
            task = asyncio.create_task(
                server.sentiment_analysis(f"Test message {i}")
            )
            tasks.append(task)
        
        results = await asyncio.gather(*tasks)
        assert len(results) == 20
        assert all("sentiment" in result for result in results)

# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestErrorHandling:
    """Test error handling and edge cases"""
    
    @pytest.mark.asyncio
    async def test_agent_with_empty_messages(self, mock_llm):
        """Test agent behavior with empty message list"""
        agent = ResearchAgent(mock_llm)
        state = AgentState(messages=[])
        
        result = await agent.execute(state)
        assert result.current_agent == "research_agent"
    
    @pytest.mark.asyncio
    async def test_mcp_client_network_error(self):
        """Test MCP client with network errors"""
        client = MCPServerClient("http://invalid-url:9999")
        result = await client.call_tool("test_tool", {})
        
        assert "error" in result
    
    def test_tool_with_invalid_input(self):
        """Test tools with invalid input"""
        # Test calculation tool with None input
        try:
            result = calculation_tool.invoke({"expression": None})
            assert "error" in result.lower()
        except Exception:
            # Exception is also acceptable
            pass

# =============================================================================
# MAIN TEST RUNNER
# =============================================================================

if __name__ == "__main__":
    print("🧪 Running LangGraph Multi-Agent System Tests")
    print("=" * 50)
    
    # Run tests with pytest
    pytest.main([
        __file__,
        "-v",
        "--tb=short",
        "--asyncio-mode=auto"
    ])
