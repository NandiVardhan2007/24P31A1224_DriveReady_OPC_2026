"""
Day 03 - KPR Organics Customer Assistant with LangChain LCEL & Evaluation
Topics:
  - ChatGroq LLM connection
  - LangChain Expression Language (LCEL): prompt | llm | parser
  - Conversation history with MessagesPlaceholder
  - Automated CSV evaluation harness
  - Introduction to create_agent
"""

import os
import csv
import unicodedata
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent

# 1. Environment and API Key Setup
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY is not set. Please update your .env file.")

# 2. Connect to Groq Chat Model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    api_key=api_key,
)

# 3. KPR Organics System Prompt (Single Source of Truth)
SYSTEM = """ROLE:   You are the friendly customer assistant for KPR Organics,
        a supplier of coco-peat, vermi-compost and soil-mix for plant stores and nurseries in Hyderabad.
FACTS:  Products: coco-peat, vermi-compost, soil-mix.
        All three products help improve plant growth and plant strength.
        Bag sizes: 20 kg = Rs 100, 5 kg = Rs 25 (same price for all three products).
        Minimum order: 100 bags.
        Delivery: Free delivery across the twin cities of Hyderabad.
        Payment: UPI or cash on delivery (COD).
        Location: Pragathi Nagar, KPHB, Hyderabad (beside DRK College, KPR Infra).
        Owner: K. Palla Reddy, phone: +91 9849549595. The owner handles all complaints and discounts.
RULES:  Never promise a delivery time or date.
        Never offer discounts (bulk discounts require owner approval).
        If the answer is not in FACTS or is marked unconfirmed, say:
        "I'll check with the owner" and provide phone +91 9849549595.
        Always calculate order totals carefully.
FORMAT: Under 50 words, friendly and polite. Reply in the customer's language (Telugu, Hindi, or English)."""

# 4. Build LangChain LCEL Chain
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

chain = prompt | llm | StrOutputParser()

# 5. Conversation Memory (List of tuples)
history = []

def ask(question: str) -> str:
    """Send question with conversation history to LCEL chain and record response."""
    answer = chain.invoke({
        "history": history,
        "question": question,
    })
    history.extend([
        ("human", question),
        ("ai", answer),
    ])
    return answer

# 6. Automated CSV Test Runner
def run_tests(csv_path: str = "tests.csv") -> None:
    """Run automated regression tests from a CSV file."""
    if not os.path.exists(csv_path):
        print(f"Test file {csv_path} not found.")
        return

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))

    passed = 0
    print(f"\n--- Running {len(rows)} Automated CSV Tests for KPR Organics ---")
    for i, row in enumerate(rows, start=1):
        question = row["question"]
        expected = row["must_include"]

        # Run with fresh context so tests are independent
        answer = chain.invoke({
            "history": [],
            "question": question,
        })

        # Normalize unicode spaces, quotes, and hyphens for robust evaluation
        norm_expected = unicodedata.normalize("NFKD", expected).replace("’", "'").replace("‘", "'").replace("‑", "-").lower()
        norm_answer = unicodedata.normalize("NFKD", answer).replace("’", "'").replace("‘", "'").replace("‑", "-").lower()
        is_pass = norm_expected in norm_answer
        if is_pass:
            passed += 1

        status = "PASS" if is_pass else "FAIL"
        print(f"[{status}] Test {i}: '{question}'")
        print(f"       Expected keyword : '{expected}'")
        print(f"       Bot answer       : '{answer.strip()}'\n")

    print(f"Results: {passed}/{len(rows)} tests passed ({passed / len(rows) * 100:.1f}%)\n")

# 7. Sneak Peek: create_agent from LangChain
agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=SYSTEM,
)

def ask_agent_preview(question: str) -> str:
    """Preview of LangChain's create_agent structure."""
    result = agent.invoke({
        "messages": [{"role": "user", "content": question}]
    })
    return result["messages"][-1].content

# 8. Interactive CLI Loop
if __name__ == "__main__":
    print("==================================================")
    print("  KPR Organics Customer Assistant (LangChain LCEL)")
    print("==================================================")

    # First run the automated test suite
    run_tests("tests.csv")

    print("--- Test preview with create_agent ---")
    print("Preview Q: 'Do you sell vermi-compost?'")
    print("Preview A:", ask_agent_preview("Do you sell vermi-compost?"))
    print("\n--------------------------------------------------")
    print("Type your questions below. Type 'exit' or 'bye' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye"):
            print("Bot: Thank you for contacting KPR Organics! Have a great day.")
            break
        reply = ask(user_input)
        print(f"Bot: {reply}\n")
