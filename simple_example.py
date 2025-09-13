"""
Simple Example and Demo for LangGraph Multi-Agent System
=======================================================

This script provides easy-to-use examples and demonstrations of the
multi-agent system capabilities.
"""

import asyncio
import json
import os
from datetime import datetime
from typing import List, Dict, Any

# Import our multi-agent system
from langraph_agents_example import create_multi_agent_graph, AgentState
from mcp_server_example import MCPServer
from config import get_env_config, validate_config

# =============================================================================
# DEMO SCENARIOS
# =============================================================================

DEMO_TASKS = [
    {
        "name": "Research Task",
        "description": "Search for information about artificial intelligence trends",
        "task": "What are the latest trends in artificial intelligence for 2024? Please provide a comprehensive overview.",
        "expected_agent": "research_agent"
    },
    {
        "name": "Analysis Task", 
        "description": "Perform mathematical calculations",
        "task": "Calculate the compound interest for an investment of $10,000 at 5% annual interest rate compounded annually for 10 years. Show the calculation steps.",
        "expected_agent": "analysis_agent"
    },
    {
        "name": "File Management Task",
        "description": "Create and manage files",
        "task": "Create a summary report of our findings and save it to a file called 'ai_trends_summary.txt'",
        "expected_agent": "file_management_agent"
    },
    {
        "name": "Mixed Task",
        "description": "Task requiring multiple agents",
        "task": "Research the current stock market trends, calculate the average performance of tech stocks, and save a report to 'market_analysis.txt'",
        "expected_agent": "research_agent"  # Will likely route through multiple agents
    }
]

# =============================================================================
# DEMO FUNCTIONS
# =============================================================================

async def run_demo_task(app, task: Dict[str, Any], task_number: int) -> Dict[str, Any]:
    """Run a single demo task and return results"""
    print(f"\n{'='*60}")
    print(f"DEMO TASK {task_number}: {task['name']}")
    print(f"Description: {task['description']}")
    print('='*60)
    print(f"Task: {task['task']}")
    print("-" * 60)
    
    # Create initial state
    initial_state = AgentState(
        messages=[{"role": "human", "content": task['task']}],
        task_context={
            "task_id": task_number,
            "task_name": task['name'],
            "expected_agent": task['expected_agent']
        }
    )
    
    # Run the workflow
    config = {"configurable": {"thread_id": f"demo_task_{task_number}"}}
    
    start_time = datetime.now()
    
    try:
        result = await app.ainvoke(initial_state, config=config)
        
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()
        
        print(f"✅ Task completed successfully!")
        print(f"⏱️  Execution time: {execution_time:.2f} seconds")
        print(f"🤖 Agent used: {result.current_agent}")
        print(f"🛠️  Tools used: {result.tools_used}")
        print(f"📝 Response: {result.messages[-1]['content'] if result.messages else 'No response'}")
        
        return {
            "success": True,
            "agent_used": result.current_agent,
            "tools_used": result.tools_used,
            "execution_time": execution_time,
            "response": result.messages[-1]['content'] if result.messages else 'No response'
        }
        
    except Exception as e:
        end_time = datetime.now()
        execution_time = (end_time - start_time).total_seconds()
        
        print(f"❌ Task failed: {str(e)}")
        print(f"⏱️  Execution time: {execution_time:.2f} seconds")
        
        return {
            "success": False,
            "error": str(e),
            "execution_time": execution_time
        }

async def run_all_demos():
    """Run all demo tasks"""
    print("🚀 Starting LangGraph Multi-Agent System Demo")
    print("=" * 70)
    
    # Validate configuration first
    print("🔧 Validating configuration...")
    errors = validate_config()
    if errors:
        print("❌ Configuration errors found:")
        for error in errors:
            print(f"  - {error}")
        print("\n💡 Please check your environment variables and try again.")
        return
    
    print("✅ Configuration is valid")
    
    # Create the multi-agent system
    print("🏗️  Creating multi-agent system...")
    try:
        app = await create_multi_agent_graph()
        print("✅ Multi-agent system created successfully")
    except Exception as e:
        print(f"❌ Failed to create multi-agent system: {e}")
        return
    
    # Run demo tasks
    results = []
    for i, task in enumerate(DEMO_TASKS, 1):
        result = await run_demo_task(app, task, i)
        results.append(result)
        
        # Small delay between tasks
        await asyncio.sleep(1)
    
    # Summary
    print(f"\n{'='*70}")
    print("📊 DEMO SUMMARY")
    print('='*70)
    
    successful_tasks = sum(1 for r in results if r['success'])
    total_time = sum(r['execution_time'] for r in results)
    
    print(f"✅ Successful tasks: {successful_tasks}/{len(results)}")
    print(f"⏱️  Total execution time: {total_time:.2f} seconds")
    print(f"📈 Average time per task: {total_time/len(results):.2f} seconds")
    
    # Agent usage statistics
    agent_usage = {}
    for result in results:
        if result['success']:
            agent = result['agent_used']
            agent_usage[agent] = agent_usage.get(agent, 0) + 1
    
    print(f"\n🤖 Agent Usage:")
    for agent, count in agent_usage.items():
        print(f"  - {agent}: {count} tasks")
    
    print(f"\n🎉 Demo completed!")

# =============================================================================
# INTERACTIVE MODE
# =============================================================================

async def interactive_mode():
    """Run in interactive mode for user input"""
    print("🎮 Interactive Mode - LangGraph Multi-Agent System")
    print("=" * 60)
    print("Type your tasks and the system will route them to appropriate agents.")
    print("Type 'quit' or 'exit' to stop.")
    print("-" * 60)
    
    # Validate configuration
    errors = validate_config()
    if errors:
        print("❌ Configuration errors:")
        for error in errors:
            print(f"  - {error}")
        return
    
    # Create the system
    try:
        app = await create_multi_agent_graph()
        print("✅ Multi-agent system ready!")
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        return
    
    task_counter = 1
    
    while True:
        print(f"\n💬 Task #{task_counter}")
        user_input = input("Enter your task: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not user_input:
            print("Please enter a task.")
            continue
        
        print(f"🔄 Processing task: {user_input}")
        
        # Create state and run task
        initial_state = AgentState(
            messages=[{"role": "human", "content": user_input}],
            task_context={"task_id": task_counter, "interactive": True}
        )
        
        config = {"configurable": {"thread_id": f"interactive_{task_counter}"}}
        
        try:
            start_time = datetime.now()
            result = await app.ainvoke(initial_state, config=config)
            end_time = datetime.now()
            
            execution_time = (end_time - start_time).total_seconds()
            
            print(f"✅ Completed in {execution_time:.2f}s")
            print(f"🤖 Agent: {result.current_agent}")
            print(f"🛠️  Tools: {result.tools_used}")
            print(f"📝 Response:")
            print("-" * 40)
            print(result.messages[-1]['content'] if result.messages else 'No response')
            print("-" * 40)
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
        
        task_counter += 1

# =============================================================================
# QUICK TEST
# =============================================================================

async def quick_test():
    """Run a quick test to verify the system works"""
    print("🧪 Quick System Test")
    print("=" * 30)
    
    # Check configuration
    print("1. Checking configuration...")
    errors = validate_config()
    if errors:
        print(f"   ❌ Configuration errors: {len(errors)}")
        return False
    print("   ✅ Configuration OK")
    
    # Test system creation
    print("2. Creating multi-agent system...")
    try:
        app = await create_multi_agent_graph()
        print("   ✅ System created")
    except Exception as e:
        print(f"   ❌ System creation failed: {e}")
        return False
    
    # Test simple task
    print("3. Testing simple calculation...")
    try:
        initial_state = AgentState(
            messages=[{"role": "human", "content": "Calculate 15 * 23"}]
        )
        config = {"configurable": {"thread_id": "quick_test"}}
        
        result = await app.ainvoke(initial_state, config=config)
        
        if result and result.messages:
            print("   ✅ Task completed")
            print(f"   🤖 Agent: {result.current_agent}")
            return True
        else:
            print("   ❌ No result returned")
            return False
            
    except Exception as e:
        print(f"   ❌ Task failed: {e}")
        return False

# =============================================================================
# MCP SERVER TEST
# =============================================================================

async def test_mcp_server():
    """Test the MCP server functionality"""
    print("🔌 Testing MCP Server")
    print("=" * 30)
    
    # Create and test MCP server
    server = MCPServer()
    
    # Test weather lookup
    print("1. Testing weather lookup...")
    try:
        result = await server.weather_lookup("San Francisco")
        print(f"   ✅ Weather: {result['condition']} at {result['temperature']}")
    except Exception as e:
        print(f"   ❌ Weather test failed: {e}")
    
    # Test sentiment analysis
    print("2. Testing sentiment analysis...")
    try:
        result = await server.sentiment_analysis("This is a great day!")
        print(f"   ✅ Sentiment: {result['sentiment']} (confidence: {result['confidence']:.2f})")
    except Exception as e:
        print(f"   ❌ Sentiment test failed: {e}")
    
    # Test data processing
    print("3. Testing data processing...")
    try:
        result = await server.data_processor([1, 2, 3, 4, 5], "average")
        print(f"   ✅ Average of [1,2,3,4,5]: {result['result']}")
    except Exception as e:
        print(f"   ❌ Data processing test failed: {e}")
    
    print("🔌 MCP Server test completed")

# =============================================================================
# MAIN MENU
# =============================================================================

def show_menu():
    """Show the main menu"""
    print("\n🎯 LangGraph Multi-Agent System - Simple Example")
    print("=" * 50)
    print("Choose an option:")
    print("1. Run Demo (Pre-defined tasks)")
    print("2. Interactive Mode (Enter your own tasks)")
    print("3. Quick Test (Verify system works)")
    print("4. Test MCP Server")
    print("5. Show Configuration")
    print("6. Exit")
    print("-" * 50)

def show_configuration():
    """Show current configuration"""
    print("\n🔧 Current Configuration")
    print("=" * 30)
    
    env_config = get_env_config()
    
    print(f"OpenAI Model: {env_config.openai_model}")
    print(f"Temperature: {env_config.openai_temperature}")
    print(f"MCP Server URL: {env_config.mcp_server_url}")
    print(f"Database URL: {env_config.database_url}")
    print(f"Log Level: {env_config.log_level}")
    print(f"Max Retries: {env_config.max_retries}")
    print(f"Timeout: {env_config.timeout_seconds}s")
    
    # Check API key
    if env_config.openai_api_key:
        print(f"OpenAI API Key: {'*' * 20}...{env_config.openai_api_key[-4:]}")
    else:
        print("OpenAI API Key: ❌ NOT SET")
    
    # Validate
    errors = validate_config()
    if errors:
        print(f"\n❌ Configuration Issues:")
        for error in errors:
            print(f"  - {error}")
    else:
        print(f"\n✅ Configuration is valid")

async def main():
    """Main function with menu system"""
    while True:
        show_menu()
        
        try:
            choice = input("Enter your choice (1-6): ").strip()
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        
        if choice == "1":
            await run_all_demos()
        elif choice == "2":
            await interactive_mode()
        elif choice == "3":
            success = await quick_test()
            if success:
                print("🎉 System is working correctly!")
            else:
                print("⚠️  System test failed. Please check configuration.")
        elif choice == "4":
            await test_mcp_server()
        elif choice == "5":
            show_configuration()
        elif choice == "6":
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1-6.")
        
        # Pause before showing menu again
        input("\nPress Enter to continue...")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("🚀 LangGraph Multi-Agent System - Simple Example")
    print("=" * 60)
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        print("Please check your configuration and try again.")
