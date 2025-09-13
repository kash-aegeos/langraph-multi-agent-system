"""
Configuration Management for LangGraph Multi-Agent System
========================================================

This module handles all configuration settings for the multi-agent system,
including environment variables, agent settings, and security configurations.
"""

import os
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =============================================================================
# ENVIRONMENT CONFIGURATION
# =============================================================================

@dataclass
class EnvironmentConfig:
    """Environment-specific configuration"""
    openai_api_key: str
    openai_model: str = "gpt-4"
    openai_temperature: float = 0.1
    mcp_server_url: str = "http://localhost:8000"
    database_url: str = "sqlite:///agents.db"
    log_level: str = "INFO"
    max_retries: int = 3
    timeout_seconds: int = 30

def get_env_config() -> EnvironmentConfig:
    """Get environment configuration from environment variables"""
    return EnvironmentConfig(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4"),
        openai_temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.1")),
        mcp_server_url=os.getenv("MCP_SERVER_URL", "http://localhost:8000"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///agents.db"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        max_retries=int(os.getenv("MAX_RETRIES", "3")),
        timeout_seconds=int(os.getenv("TIMEOUT_SECONDS", "30"))
    )

# =============================================================================
# AGENT CONFIGURATION
# =============================================================================

AGENT_CONFIG = {
    "research_agent": {
        "system_message": """
        You are a research agent specialized in gathering and analyzing information.
        You have access to web search and database query tools.
        Use these tools to find relevant information and provide comprehensive answers.
        Always cite your sources and provide accurate, up-to-date information.
        """,
        "tools": ["web_search_tool", "database_query_tool"],
        "max_iterations": 5,
        "temperature": 0.1,
        "max_tokens": 2000
    },
    
    "analysis_agent": {
        "system_message": """
        You are an analysis agent specialized in data processing and mathematical calculations.
        You can perform calculations, analyze data patterns, and provide insights.
        Use the available tools to process numerical data and generate reports.
        Always show your work and explain your reasoning.
        """,
        "tools": ["calculation_tool", "database_query_tool"],
        "max_iterations": 3,
        "temperature": 0.0,
        "max_tokens": 1500
    },
    
    "file_management_agent": {
        "system_message": """
        You are a file management agent specialized in document operations.
        You can read, write, and list files. Help users manage their documents efficiently.
        Always be careful with file operations and confirm destructive actions.
        Provide clear feedback about file operations performed.
        """,
        "tools": ["file_operations_tool"],
        "max_iterations": 3,
        "temperature": 0.1,
        "max_tokens": 1000
    },
    
    "coordinator_agent": {
        "system_message": """
        You are a coordinator agent responsible for routing tasks to appropriate specialists.
        Analyze the user's request and determine which agent is best suited to handle it.
        Consider the complexity and type of task when making routing decisions.
        """,
        "tools": [],
        "max_iterations": 1,
        "temperature": 0.2,
        "max_tokens": 500
    }
}

# =============================================================================
# TOOL CONFIGURATION
# =============================================================================

TOOL_CONFIG = {
    "web_search_tool": {
        "max_results": 10,
        "timeout": 30,
        "rate_limit": 10  # requests per minute
    },
    
    "database_query_tool": {
        "max_rows": 1000,
        "timeout": 15,
        "allowed_operations": ["SELECT", "INSERT", "UPDATE"]
    },
    
    "file_operations_tool": {
        "max_file_size": 10 * 1024 * 1024,  # 10MB
        "allowed_extensions": [".txt", ".json", ".csv", ".md", ".py"],
        "safe_directories": ["./data", "./output", "./temp"]
    },
    
    "calculation_tool": {
        "max_expression_length": 1000,
        "timeout": 5,
        "allowed_functions": ["sin", "cos", "tan", "log", "sqrt", "abs", "round"]
    }
}

# =============================================================================
# MCP SERVER CONFIGURATION
# =============================================================================

MCP_CONFIG = {
    "server_url": "http://localhost:8000",
    "timeout": 30,
    "max_retries": 3,
    "tools": {
        "weather_lookup": {"rate_limit": 60},  # per hour
        "stock_price": {"rate_limit": 100},    # per hour
        "translate_text": {"rate_limit": 1000}, # per hour
        "sentiment_analysis": {"rate_limit": 500},
        "code_executor": {"rate_limit": 50},
        "data_processor": {"rate_limit": 200}
    }
}

# =============================================================================
# SECURITY CONFIGURATION
# =============================================================================

SECURITY_CONFIG = {
    "rate_limiting": {
        "requests_per_minute": 60,
        "requests_per_hour": 1000,
        "burst_limit": 10
    },
    
    "allowed_domains": [
        "openai.com",
        "api.openai.com",
        "localhost",
        "127.0.0.1"
    ],
    
    "blocked_keywords": [
        "rm -rf",
        "del /f",
        "format c:",
        "sudo",
        "chmod 777"
    ],
    
    "file_restrictions": {
        "max_file_size": 10 * 1024 * 1024,  # 10MB
        "allowed_paths": ["./data", "./output", "./temp"],
        "blocked_paths": ["/etc", "/sys", "/proc", "C:\\Windows"]
    }
}

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        },
        "detailed": {
            "format": "%(asctime)s [%(levelname)s] %(name)s:%(lineno)d: %(message)s"
        }
    },
    "handlers": {
        "default": {
            "level": "INFO",
            "formatter": "standard",
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stdout"
        },
        "file": {
            "level": "DEBUG",
            "formatter": "detailed",
            "class": "logging.FileHandler",
            "filename": "logs/agents.log",
            "mode": "a"
        }
    },
    "loggers": {
        "": {
            "handlers": ["default", "file"],
            "level": "DEBUG",
            "propagate": False
        }
    }
}

# =============================================================================
# WORKFLOW CONFIGURATION
# =============================================================================

WORKFLOW_CONFIG = {
    "max_iterations": 10,
    "timeout_seconds": 300,  # 5 minutes
    "checkpoint_interval": 5,  # Save state every 5 steps
    "parallel_execution": True,
    "error_handling": {
        "max_retries": 3,
        "retry_delay": 1.0,
        "fallback_agent": "research_agent"
    }
}

# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

def validate_config() -> List[str]:
    """Validate configuration and return list of errors"""
    errors = []
    
    env_config = get_env_config()
    
    # Check required environment variables
    if not env_config.openai_api_key:
        errors.append("OPENAI_API_KEY is required")
    
    # Validate temperature range
    if not 0.0 <= env_config.openai_temperature <= 2.0:
        errors.append("OPENAI_TEMPERATURE must be between 0.0 and 2.0")
    
    # Validate timeout
    if env_config.timeout_seconds <= 0:
        errors.append("TIMEOUT_SECONDS must be positive")
    
    # Validate agent configurations
    for agent_name, config in AGENT_CONFIG.items():
        if "system_message" not in config:
            errors.append(f"Agent {agent_name} missing system_message")
        
        if "tools" not in config:
            errors.append(f"Agent {agent_name} missing tools configuration")
    
    return errors

def get_agent_config(agent_name: str) -> Dict[str, Any]:
    """Get configuration for a specific agent"""
    return AGENT_CONFIG.get(agent_name, {})

def get_tool_config(tool_name: str) -> Dict[str, Any]:
    """Get configuration for a specific tool"""
    return TOOL_CONFIG.get(tool_name, {})

# =============================================================================
# INITIALIZATION
# =============================================================================

def initialize_config():
    """Initialize configuration and create necessary directories"""
    import os
    
    # Create logs directory
    os.makedirs("logs", exist_ok=True)
    
    # Create data directories
    for directory in SECURITY_CONFIG["file_restrictions"]["allowed_paths"]:
        os.makedirs(directory, exist_ok=True)
    
    # Validate configuration
    errors = validate_config()
    if errors:
        raise ValueError(f"Configuration errors: {', '.join(errors)}")

# Initialize on import
if __name__ != "__main__":
    try:
        initialize_config()
    except Exception as e:
        print(f"Warning: Configuration initialization failed: {e}")

# =============================================================================
# MAIN EXECUTION (for testing)
# =============================================================================

if __name__ == "__main__":
    print("🔧 LangGraph Multi-Agent System Configuration")
    print("=" * 50)
    
    # Initialize configuration
    try:
        initialize_config()
        print("✅ Configuration initialized successfully")
    except Exception as e:
        print(f"❌ Configuration initialization failed: {e}")
        exit(1)
    
    # Display configuration summary
    env_config = get_env_config()
    print(f"\n📊 Environment Configuration:")
    print(f"  OpenAI Model: {env_config.openai_model}")
    print(f"  Temperature: {env_config.openai_temperature}")
    print(f"  MCP Server: {env_config.mcp_server_url}")
    print(f"  Log Level: {env_config.log_level}")
    
    print(f"\n🤖 Available Agents: {list(AGENT_CONFIG.keys())}")
    print(f"🛠️  Available Tools: {list(TOOL_CONFIG.keys())}")
    
    # Validate configuration
    errors = validate_config()
    if errors:
        print(f"\n❌ Configuration Errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print(f"\n✅ Configuration is valid")
