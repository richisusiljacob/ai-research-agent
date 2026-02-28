# ============================================
# Project 2 - Multi-Agent System with LangGraph
# Researcher Agent + Writer Agent
# ============================================

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import TypedDict, List

load_dotenv()

# ============================================
# 1. DEFINE SHARED STATE
#    This is what gets passed between agents
# ============================================
class ResearchState(TypedDict):
    topic: str                  # the user's topic
    research_findings: str      # Researcher agent fills this
    final_report: str           # Writer agent fills this
    messages: List              # conversation history

# ============================================
# 2. SET UP THE LLM
# ============================================
llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    temperature=0
)

search_tool = TavilySearchResults(max_results=3)

# ============================================
# 3. RESEARCHER AGENT NODE
#    Job: search the web, gather facts
# ============================================
def researcher_agent(state: ResearchState) -> ResearchState:
    print("🕵️  Researcher Agent: Searching the web...\n")
    
    topic = state["topic"]
    
    # Search for information
    search_results = search_tool.invoke(topic)
    
    # Format the raw results
    raw_findings = "\n\n".join([
        f"Source: {r['url']}\n{r['content']}" 
        for r in search_results
    ])
    
    # Ask Claude to summarise the findings
    response = llm.invoke([
        SystemMessage(content="""You are a research specialist. 
        Your job is to read raw search results and extract 
        the most important facts and insights. Be thorough and accurate."""),
        HumanMessage(content=f"""
        Topic: {topic}
        
        Raw search results:
        {raw_findings}
        
        Please summarise the key findings, facts, and insights from these results.
        """)
    ])
    
    print("✅ Researcher Agent: Findings ready\n")
    
    return {
        **state,
        "research_findings": response.content
    }

# ============================================
# 4. WRITER AGENT NODE
#    Job: take findings, write a polished report
# ============================================
def writer_agent(state: ResearchState) -> ResearchState:
    print("✍️  Writer Agent: Writing report...\n")
    
    response = llm.invoke([
        SystemMessage(content="""You are a professional report writer.
        Your job is to take research findings and turn them into 
        a clear, well-structured, engaging report.
        Use headers, bullet points, and a professional tone."""),
        HumanMessage(content=f"""
        Topic: {state["topic"]}
        
        Research findings:
        {state["research_findings"]}
        
        Please write a comprehensive, well-structured report on this topic.
        End with a 'Key Takeaways' section with 3-5 bullet points.
        """)
    ])
    
    print("✅ Writer Agent: Report complete\n")
    
    return {
        **state,
        "final_report": response.content
    }

# ============================================
# 5. BUILD THE GRAPH (this is LangGraph magic)
#    Researcher → Writer → END
# ============================================
def build_agent_graph():
    graph = StateGraph(ResearchState)
    
    # Add nodes (each agent is a node)
    graph.add_node("researcher", researcher_agent)
    graph.add_node("writer", writer_agent)
    
    # Add edges (define the flow)
    graph.set_entry_point("researcher")        # start with researcher
    graph.add_edge("researcher", "writer")     # researcher → writer
    graph.add_edge("writer", END)              # writer → done
    
    return graph.compile()

# ============================================
# 6. INPUT GUARDRAIL
# ============================================
BLOCKED_TOPICS = ["hack", "exploit", "illegal", "malware", "password"]

def input_guardrail(topic):
    for word in BLOCKED_TOPICS:
        if word in topic.lower():
            return False, f"⚠️  Guardrail triggered: Can't research '{word}' topics."
    if len(topic.strip()) < 5:
        return False, "⚠️  Please enter a more detailed topic."
    return True, None

# ============================================
# 7. RUN IT
# ============================================
agent_graph = build_agent_graph()

print("\n🤖 Multi-Agent Research System Ready!")
print("Agents: Researcher 🕵️  + Writer ✍️")
print("Guardrails: Active ✅")
print("Type a topic to research, or 'quit' to exit.\n")

while True:
    topic = input("Topic: ")
    
    if topic.lower() == "quit":
        print("Goodbye!")
        break
    
    # Guardrail check
    is_safe, reason = input_guardrail(topic)
    if not is_safe:
        print(f"\n{reason}\n")
        print("-" * 50 + "\n")
        continue
    
    print(f"\n🚀 Starting multi-agent pipeline for: '{topic}'\n")
    print("-" * 50)
    
    # Run the multi-agent graph
    result = agent_graph.invoke({
        "topic": topic,
        "research_findings": "",
        "final_report": "",
        "messages": []
    })
    
    print("\n" + "=" * 50)
    print("📄 FINAL REPORT")
    print("=" * 50 + "\n")
    print(result["final_report"])
    
    # Save to file
    with open("multi_agent_report.txt", "a") as f:
        f.write(f"TOPIC: {topic}\n")
        f.write("=" * 50 + "\n")
        f.write(result["final_report"])
        f.write("\n\n")
    
    print("\n💾 Report saved to multi_agent_report.txt\n")
    print("-" * 50 + "\n")