"""
Day 06 - KPR Organics LangGraph Workflow & Intent Router
Topics:
  - Workflows vs Autonomous Agents
  - StateGraph, START, and END nodes in LangGraph
  - Shared State using TypedDict (Java: Context DTO)
  - Intent classification and conditional edge routing
  - Specialized multi-agent system: FAQ Agent vs. Order Agent
"""

import os
import csv
from typing import Literal
from typing_extensions import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END

# 1. Environment and Model Setup
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY is missing. Check your .env file.")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=api_key,
)

# 2. Business Catalog and Policies
PRODUCTS = ["coco-peat", "vermi-compost", "soil-mix"]
PRICES_PER_BAG = {"20kg": 100, "5kg": 25}
ORDERS_CSV = "kpr_organics_orders.csv"

# 3. Specialized Tools

@tool
def get_pricing_quote(product: str, bag_size: str, bags: int = 100) -> str:
    """Calculate the total price for KPR Organics bags. 20kg=Rs 100, 5kg=Rs 25. Min order 100 bags."""
    clean_p = product.lower().strip()
    clean_s = bag_size.lower().replace(" ", "").strip()
    if clean_p not in PRODUCTS:
        return f"'{product}' is not in stock. We sell: {', '.join(PRODUCTS)}."
    if clean_s not in PRICES_PER_BAG:
        return f"Invalid bag size '{bag_size}'. We offer only 20kg (Rs 100) and 5kg (Rs 25)."
    total = PRICES_PER_BAG[clean_s] * bags
    return f"Quote: {bags} bags of {clean_p} ({clean_s}) = Rs {total:,}."

@tool
def search_kpr_faq(query: str) -> str:
    """Search KPR Organics facts on business location, delivery area, owner contact, and product benefits."""
    facts = [
        "Location: Pragathi Nagar, KPHB, Hyderabad (beside DRK College, KPR Infra).",
        "Owner & Contact: K. Palla Reddy (+91 9849549595). The owner handles complaints and discounts.",
        "Delivery: Free delivery across the twin cities of Hyderabad. Minimum order 100 bags.",
        "Payment: UPI or cash on delivery (COD).",
        "Products: Coco-peat, vermi-compost, and soil-mix. All help improve plant growth and strength."
    ]
    matched = [f for f in facts if any(w.lower() in f.lower() for w in query.split() if len(w) > 3)]
    return "\n- ".join(matched if matched else facts[:3])

class KPROrder(BaseModel):
    customer_name: str
    nursery_name: str = "Retail Store"
    phone: str
    product: Literal["coco-peat", "vermi-compost", "soil-mix"]
    bag_size: Literal["20kg", "5kg"]
    bags: int = Field(ge=100)
    delivery_address: str
    payment_method: Literal["UPI", "cash on delivery", "COD"] = "UPI"

@tool
def log_kpr_order(
    customer_name: str,
    nursery_name: str,
    phone: str,
    product: str,
    bag_size: str,
    bags: int,
    delivery_address: str,
    payment_method: str = "UPI"
) -> str:
    """Save an approved order into KPR Organics register. Requires full customer and order details."""
    try:
        order = KPROrder(
            customer_name=customer_name, nursery_name=nursery_name, phone=phone,
            product=product.lower().strip(), bag_size=bag_size.lower().replace(" ", "").strip(),
            bags=bags, delivery_address=delivery_address, payment_method=payment_method
        )
    except ValidationError as err:
        return f"Order validation failed: {err}"

    total = PRICES_PER_BAG[order.bag_size] * order.bags
    file_exists = os.path.isfile(ORDERS_CSV)
    with open(ORDERS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(order.model_dump().keys()) + ["total_amount"])
        if not file_exists:
            writer.writeheader()
        row = order.model_dump()
        row["total_amount"] = total
        writer.writerow(row)

    return f"ORDER BOOKED: {order.customer_name} ({order.nursery_name}), {order.bags} bags of {order.product} ({order.bag_size}). Total: Rs {total:,}."

# 4. Create Two Focused Specialist Agents
faq_agent = create_agent(
    model=llm,
    tools=[get_pricing_quote, search_kpr_faq],
    system_prompt="""ROLE: You are the FAQ Specialist for KPR Organics.
Answer customer questions about prices, product benefits, location, delivery, and owner contact.
Use search_kpr_faq and get_pricing_quote tools. Under 50 words, friendly."""
)

order_agent = create_agent(
    model=llm,
    tools=[get_pricing_quote, log_kpr_order],
    system_prompt="""ROLE: You are the Order Desk Specialist for KPR Organics.
Collect customer orders: name, nursery name, phone, product, bag size (20kg or 5kg), bags (min 100), address, payment method.
If bags < 100, explain the minimum order. Call log_kpr_order once all details are confirmed."""
)

# 5. Define LangGraph State & Workflow
class KPRState(TypedDict):
    """Shared state dictionary passed between graph nodes."""
    customer_message: str
    intent: str
    response: str

def router_node(state: KPRState) -> dict:
    """Classifies the customer message into 'order' or 'faq'."""
    prompt = f"""Classify the intent of this customer message for KPR Organics into exactly one word: 'order' or 'faq'.
Message: "{state['customer_message']}"
Classification (order/faq):"""
    reply = llm.invoke(prompt).content.strip().lower()
    intent = "order" if "order" in reply else "faq"
    return {"intent": intent}

def faq_node(state: KPRState) -> dict:
    """Executes the FAQ Agent for informational inquiries."""
    result = faq_agent.invoke({
        "messages": [{"role": "user", "content": state["customer_message"]}]
    })
    return {"response": result["messages"][-1].content}

def order_node(state: KPRState) -> dict:
    """Executes the Order Agent for purchase and booking workflows."""
    result = order_agent.invoke({
        "messages": [{"role": "user", "content": state["customer_message"]}]
    })
    return {"response": result["messages"][-1].content}

def route_decision(state: KPRState) -> str:
    """Conditional edge decision maker."""
    return "order_node" if state["intent"] == "order" else "faq_node"

# 6. Build the LangGraph Graph
workflow = StateGraph(KPRState)

workflow.add_node("router_node", router_node)
workflow.add_node("faq_node", faq_node)
workflow.add_node("order_node", order_node)

workflow.add_edge(START, "router_node")
workflow.add_conditional_edges(
    "router_node",
    route_decision,
    {
        "faq_node": "faq_node",
        "order_node": "order_node",
    }
)
workflow.add_edge("faq_node", END)
workflow.add_edge("order_node", END)

# Compile executable workflow
kpr_graph = workflow.compile()

# 7. Automated Tests & Interactive CLI
def run_tests(csv_path: str = "tests.csv") -> None:
    """Run automated router and agent verification from CSV."""
    if not os.path.exists(csv_path):
        return
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(f"\n--- Running Day 6 LangGraph Router Tests ({len(rows)} cases) ---")
    passed = 0
    for i, row in enumerate(rows, start=1):
        msg = row["message"]
        exp_intent = row["expected_intent"].strip().lower()
        out = kpr_graph.invoke({"customer_message": msg})
        act_intent = out["intent"].strip().lower()
        is_pass = (exp_intent == act_intent)
        if is_pass:
            passed += 1
        print(f"[{'PASS' if is_pass else 'FAIL'}] Test {i}: '{msg}'")
        print(f"       Routed Intent: [{act_intent.upper()}] (Expected: [{exp_intent.upper()}])")
        print(f"       Agent Reply  : {out['response'].strip()}\n")
    print(f"Result: {passed}/{len(rows)} tests passed ({passed/len(rows)*100:.1f}%)\n")

if __name__ == "__main__":
    print("================================================================")
    print("  KPR Organics Multi-Agent LangGraph Workflow (Router + Nodes)")
    print("================================================================")
    run_tests("tests.csv")

    print("--- Interactive Session Started ---")
    print("Try asking general questions or placing an order. Type 'exit' to quit.\n")

    while True:
        user_input = input("Customer: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye"):
            print("KPR Organics Bot: Thank you for visiting us!")
            break

        out = kpr_graph.invoke({"customer_message": user_input})
        print(f"[{out['intent'].upper()} AGENT]: {out['response']}\n")
