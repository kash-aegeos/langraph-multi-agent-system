"""
MCP Server Implementation Example
================================

This is a standalone MCP (Model Context Protocol) server that can be used
with the LangGraph agents. It provides various tools and services.
"""

import asyncio
import json
from datetime import datetime
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# =============================================================================
# REQUEST/RESPONSE MODELS
# =============================================================================

class ToolRequest(BaseModel):
    parameters: Dict[str, Any]

class ToolResponse(BaseModel):
    result: Any
    success: bool
    timestamp: str
    tool_name: str

class ToolInfo(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any]

# =============================================================================
# MCP SERVER IMPLEMENTATION
# =============================================================================

class MCPServer:
    """Model Context Protocol Server with various tools"""
    
    def __init__(self):
        self.app = FastAPI(title="MCP Server", version="1.0.0")
        self.tools = {}
        self._register_tools()
        self._setup_routes()
    
    def _register_tools(self):
        """Register all available tools"""
        self.tools = {
            "weather_lookup": {
                "function": self.weather_lookup,
                "description": "Get weather information for a location",
                "parameters": {
                    "location": {"type": "string", "description": "City name or coordinates"}
                }
            },
            "stock_price": {
                "function": self.stock_price,
                "description": "Get current stock price for a symbol",
                "parameters": {
                    "symbol": {"type": "string", "description": "Stock symbol (e.g., AAPL)"}
                }
            },
            "translate_text": {
                "function": self.translate_text,
                "description": "Translate text to another language",
                "parameters": {
                    "text": {"type": "string", "description": "Text to translate"},
                    "target_language": {"type": "string", "description": "Target language code"}
                }
            },
            "sentiment_analysis": {
                "function": self.sentiment_analysis,
                "description": "Analyze sentiment of text",
                "parameters": {
                    "text": {"type": "string", "description": "Text to analyze"}
                }
            },
            "code_executor": {
                "function": self.code_executor,
                "description": "Execute safe Python code",
                "parameters": {
                    "code": {"type": "string", "description": "Python code to execute"},
                    "language": {"type": "string", "description": "Programming language (python)"}
                }
            },
            "data_processor": {
                "function": self.data_processor,
                "description": "Process and analyze data",
                "parameters": {
                    "data": {"type": "array", "description": "Data to process"},
                    "operation": {"type": "string", "description": "Operation to perform"}
                }
            }
        }
    
    def _setup_routes(self):
        """Setup FastAPI routes"""
        
        @self.app.get("/")
        async def root():
            return {"message": "MCP Server is running", "version": "1.0.0"}
        
        @self.app.get("/tools")
        async def list_tools():
            """List all available tools"""
            tool_list = []
            for name, info in self.tools.items():
                tool_list.append(ToolInfo(
                    name=name,
                    description=info["description"],
                    parameters=info["parameters"]
                ))
            return {"tools": [tool.dict() for tool in tool_list]}
        
        @self.app.post("/tools/{tool_name}")
        async def execute_tool(tool_name: str, request: ToolRequest):
            """Execute a specific tool"""
            if tool_name not in self.tools:
                raise HTTPException(status_code=404, detail=f"Tool '{tool_name}' not found")
            
            try:
                tool_function = self.tools[tool_name]["function"]
                result = await tool_function(**request.parameters)
                
                return ToolResponse(
                    result=result,
                    success=True,
                    timestamp=datetime.now().isoformat(),
                    tool_name=tool_name
                )
            
            except Exception as e:
                return ToolResponse(
                    result={"error": str(e)},
                    success=False,
                    timestamp=datetime.now().isoformat(),
                    tool_name=tool_name
                )
    
    # =========================================================================
    # TOOL IMPLEMENTATIONS
    # =========================================================================
    
    async def weather_lookup(self, location: str) -> Dict[str, Any]:
        """Get weather information for a location"""
        # Simulate API call - replace with real weather service
        weather_data = {
            "location": location,
            "temperature": "22°C",
            "condition": "Partly Cloudy",
            "humidity": "65%",
            "wind_speed": "10 km/h",
            "forecast": [
                {"day": "Today", "high": "25°C", "low": "18°C", "condition": "Sunny"},
                {"day": "Tomorrow", "high": "23°C", "low": "16°C", "condition": "Cloudy"},
                {"day": "Day After", "high": "26°C", "low": "19°C", "condition": "Sunny"}
            ]
        }
        
        # Simulate async delay
        await asyncio.sleep(0.1)
        return weather_data
    
    async def stock_price(self, symbol: str) -> Dict[str, Any]:
        """Get stock price information"""
        # Simulate stock API - replace with real financial data service
        stock_data = {
            "symbol": symbol.upper(),
            "price": 150.25,
            "change": 2.50,
            "change_percent": 1.69,
            "volume": 1234567,
            "market_cap": "2.5T",
            "pe_ratio": 28.5,
            "last_updated": datetime.now().isoformat()
        }
        
        await asyncio.sleep(0.1)
        return stock_data
    
    async def translate_text(self, text: str, target_language: str) -> Dict[str, Any]:
        """Translate text to target language"""
        # Simulate translation - replace with real translation service
        translations = {
            "es": f"[Spanish]: {text}",
            "fr": f"[French]: {text}",
            "de": f"[German]: {text}",
            "it": f"[Italian]: {text}",
            "pt": f"[Portuguese]: {text}"
        }
        
        translated = translations.get(target_language.lower(), f"[{target_language}]: {text}")
        
        result = {
            "original_text": text,
            "translated_text": translated,
            "source_language": "auto-detected",
            "target_language": target_language,
            "confidence": 0.95
        }
        
        await asyncio.sleep(0.2)
        return result
    
    async def sentiment_analysis(self, text: str) -> Dict[str, Any]:
        """Analyze sentiment of text"""
        # Simple sentiment analysis simulation
        positive_words = ["good", "great", "excellent", "amazing", "wonderful", "fantastic"]
        negative_words = ["bad", "terrible", "awful", "horrible", "disappointing", "poor"]
        
        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        if positive_count > negative_count:
            sentiment = "positive"
            score = 0.7 + (positive_count * 0.1)
        elif negative_count > positive_count:
            sentiment = "negative"
            score = 0.3 - (negative_count * 0.1)
        else:
            sentiment = "neutral"
            score = 0.5
        
        result = {
            "text": text,
            "sentiment": sentiment,
            "confidence": min(max(score, 0.0), 1.0),
            "positive_indicators": positive_count,
            "negative_indicators": negative_count
        }
        
        await asyncio.sleep(0.1)
        return result
    
    async def code_executor(self, code: str, language: str = "python") -> Dict[str, Any]:
        """Execute safe Python code"""
        if language.lower() != "python":
            return {"error": "Only Python code execution is supported"}
        
        # Simple safe code execution - very limited for security
        allowed_functions = ["print", "len", "sum", "max", "min", "abs", "round"]
        safe_globals = {name: globals()[name] for name in allowed_functions if name in globals()}
        safe_globals.update({"__builtins__": {}})
        
        try:
            # Capture output
            import io
            import sys
            old_stdout = sys.stdout
            sys.stdout = captured_output = io.StringIO()
            
            # Execute code
            exec(code, safe_globals)
            
            # Restore stdout
            sys.stdout = old_stdout
            output = captured_output.getvalue()
            
            result = {
                "code": code,
                "output": output,
                "success": True,
                "language": language
            }
            
        except Exception as e:
            result = {
                "code": code,
                "error": str(e),
                "success": False,
                "language": language
            }
        
        await asyncio.sleep(0.1)
        return result
    
    async def data_processor(self, data: List[Any], operation: str) -> Dict[str, Any]:
        """Process and analyze data"""
        try:
            if operation == "sum":
                result_value = sum(float(x) for x in data if isinstance(x, (int, float)))
            elif operation == "average":
                numeric_data = [float(x) for x in data if isinstance(x, (int, float))]
                result_value = sum(numeric_data) / len(numeric_data) if numeric_data else 0
            elif operation == "count":
                result_value = len(data)
            elif operation == "max":
                numeric_data = [float(x) for x in data if isinstance(x, (int, float))]
                result_value = max(numeric_data) if numeric_data else None
            elif operation == "min":
                numeric_data = [float(x) for x in data if isinstance(x, (int, float))]
                result_value = min(numeric_data) if numeric_data else None
            else:
                return {"error": f"Unknown operation: {operation}"}
            
            result = {
                "data": data,
                "operation": operation,
                "result": result_value,
                "data_count": len(data),
                "success": True
            }
            
        except Exception as e:
            result = {
                "data": data,
                "operation": operation,
                "error": str(e),
                "success": False
            }
        
        await asyncio.sleep(0.1)
        return result
    
    def run(self, host: str = "localhost", port: int = 8000):
        """Run the MCP server"""
        print(f"🚀 Starting MCP Server on {host}:{port}")
        print(f"📚 Available tools: {list(self.tools.keys())}")
        uvicorn.run(self.app, host=host, port=port)

# =============================================================================
# CLIENT EXAMPLE
# =============================================================================

async def test_mcp_client():
    """Test the MCP server with example requests"""
    import httpx
    
    base_url = "http://localhost:8000"
    
    async with httpx.AsyncClient() as client:
        # Test weather lookup
        response = await client.post(
            f"{base_url}/tools/weather_lookup",
            json={"parameters": {"location": "New York"}}
        )
        print("Weather Response:", response.json())
        
        # Test sentiment analysis
        response = await client.post(
            f"{base_url}/tools/sentiment_analysis",
            json={"parameters": {"text": "This is a great day!"}}
        )
        print("Sentiment Response:", response.json())
        
        # Test data processing
        response = await client.post(
            f"{base_url}/tools/data_processor",
            json={"parameters": {"data": [1, 2, 3, 4, 5], "operation": "average"}}
        )
        print("Data Processing Response:", response.json())

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # Run client test
        print("🧪 Testing MCP Server...")
        asyncio.run(test_mcp_client())
    else:
        # Run server
        server = MCPServer()
        server.run()
