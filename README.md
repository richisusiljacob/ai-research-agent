# AI Research Agent 🤖

A multi-agent AI research system built with LangGraph and Claude.

## Projects

### Project 1 — Single Agent Research Assistant
- ReAct pattern agent using Claude + Tavily web search
- System prompt persona
- Input + output guardrails
- Auto-saves reports

### Project 2 — Multi-Agent Pipeline
- Two specialised agents: Researcher + Writer
- LangGraph StateGraph orchestration
- Shared state between agents
- Input guardrails

## Tech Stack
- LangGraph + LangChain
- Anthropic Claude (claude-sonnet-4-5)
- Tavily Search API
- Python 3.9+

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install langchain langchain-anthropic langgraph tavily-python python-dotenv langchain-community
```

Create a `.env` file:
```
ANTHROPIC_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```

## Run
```bash
# Project 1
python3 agent.py

# Project 2
python3 multi_agent.py
```
