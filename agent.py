# ============================================
# AI Research Agent - Project 1 (Upgraded)
# ============================================

from dotenv import load_dotenv
import os
from langchain_anthropic import ChatAnthropic
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage

# ============================================
# 1. LOAD YOUR API KEYS from .env file
# ============================================
load_dotenv()

# ============================================
# 2. SET UP THE BRAIN (Claude LLM)
# ============================================
llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    temperature=0
)

# ============================================
# 3. SET UP THE TOOLS
# ============================================
search_tool = TavilySearchResults(max_results=3)
tools = [search_tool]

# ============================================
# 4. SYSTEM PROMPT — gives the agent a persona
#    This is how you control agent behaviour
# ============================================
system_prompt = SystemMessage(content="""
You are ResearchBot, an expert AI research assistant.

Your job is to:
- Search the web for accurate, up-to-date information
- Summarise findings in a clear, structured way
- Always cite where information came from
- Be concise but thorough

Always end your response with:
"📚 Sources searched via Tavily web search."
""")

# ============================================
# 5. INPUT GUARDRAIL — checks user input BEFORE
#    it reaches the agent (basic but real)
# ============================================
BLOCKED_TOPICS = ["password", "hack", "exploit", "malware", "illegal"]

def input_guardrail(user_input):
    """
    Guardrail: block harmful or off-topic requests
    before they reach the LLM.
    Returns (is_safe, reason)
    """
    lowered = user_input.lower()
    for topic in BLOCKED_TOPICS:
        if topic in lowered:
            return False, f"⚠️  Guardrail triggered: This agent doesn't handle requests related to '{topic}'."
    
    if len(user_input.strip()) < 5:
        return False, "⚠️  Please enter a more detailed question."
    
    return True, None

# ============================================
# 6. OUTPUT GUARDRAIL — checks response BEFORE
#    it reaches the user
# ============================================
def output_guardrail(response_text):
    """
    Guardrail: check the agent's response before
    showing it to the user.
    Returns (is_safe, reason)
    """
    if len(response_text.strip()) < 20:
        return False, "⚠️  Response too short — something may have gone wrong."
    
    return True, None

# ============================================
# 7. CREATE THE AGENT
# ============================================
agent = create_react_agent(llm, tools)

# ============================================
# 8. RUN THE AGENT
# ============================================
print("\n🤖 AI Research Agent Ready!")
print("System: ResearchBot with guardrails active ✅")
print("Type your research question and press Enter.")
print("Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")
    
    if user_input.lower() == "quit":
        print("Goodbye!")
        break
    
    # --- INPUT GUARDRAIL CHECK ---
    is_safe, reason = input_guardrail(user_input)
    if not is_safe:
        print(f"\n{reason}\n")
        print("-" * 50 + "\n")
        continue
    
    print("\n🔍 Researching...\n")
    
    # --- SEND TO AGENT ---
    response = agent.invoke({
        "messages": [system_prompt, {"role": "user", "content": user_input}]
    })
    
    final_answer = response["messages"][-1].content
    
    # --- OUTPUT GUARDRAIL CHECK ---
    is_safe, reason = output_guardrail(final_answer)
    if not is_safe:
        print(f"\n{reason}\n")
    else:
        print(f"Agent: {final_answer}\n")
                # Save report to file
        with open("research_report.txt", "a") as f:
            f.write(f"QUESTION: {user_input}\n")
            f.write(f"ANSWER:\n{final_answer}\n")
            f.write("-" * 50 + "\n")
    
    print("-" * 50 + "\n")