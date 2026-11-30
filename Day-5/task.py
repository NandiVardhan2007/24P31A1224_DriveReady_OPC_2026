"""
Day 05 - KPR Organics AI Agent with Thread Memory & RAG (Retrieval-Augmented Generation)
Topics:
  - Three kinds of memory: Short-term, Thread-level (checkpointer), and Semantic/RAG
  - Vector database with ChromaDB for semantic knowledge retrieval
  - InMemorySaver and thread_id for stateful multi-turn sessions
  - RAG search_kpr_faq tool combined with pricing and order tools
"""

import os
import csv
import unicodedata
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

# 1. Environment and Model Setup
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY is not set. Check your .env file.")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    api_key=api_key,
)

# 2. Domain Data & Knowledge Base (from DETAILS.md)
PRODUCTS = ["coco-peat", "vermi-compost", "soil-mix"]
PRICES_PER_BAG = {"20kg": 100, "5kg": 25}
ORDERS_CSV = "kpr_organics_orders.csv"

KPR_FAQS = [
    "KPR Organics supplies coco-peat, vermi-compost, and soil-mix specifically for plant stores and nurseries.",
    "All KPR products help improve plant growth and plant strength.",
    "Prices are uniform across all three products: 20 kg bag costs Rs 100, and 5 kg bag costs Rs 25.",
    "The minimum order is 100 bags. Customers can order 100 bags of 20kg (Rs 10,000) or 100 bags of 5kg (Rs 2,500).",
    "Delivery is completely free across the twin cities of Hyderabad. Exact delivery dates and times are scheduled with dispatch.",
    "Accepted payment methods are UPI and Cash on Delivery (COD).",
    "KPR Organics is located at Pragathi Nagar, KPHB, Hyderabad, beside DRK College, KPR Infra.",
    "The business is owned by K. Palla Reddy, reachable at +91 9849549595. The owner handles all complaints and bulk discounts.",
    "Details such as raw material certification, custom mixing ratios, and advance credit are unconfirmed (TBD). For these, refer to the owner."
]

# 3. Setup Vector Database (ChromaDB) for RAG
try:
    import chromadb
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection(name="kpr_organics_faq")
    collection.upsert(
        ids=[f"faq_{i}" for i in range(len(KPR_FAQS))],
        documents=KPR_FAQS,
    )
    CHROMA_AVAILABLE = True
except Exception as e:
    CHROMA_AVAILABLE = False
    print(f"Notice: Running fallback in-memory RAG ({e})")

# 4. RAG Knowledge Search Tool
@tool
def search_kpr_faq(query: str) -> str:
    """Search KPR Organics knowledge base for store location, product benefits, delivery rules, and FAQs."""
    if CHROMA_AVAILABLE:
        results = collection.query(query_texts=[query], n_results=3)
        docs = results["documents"][0]
        if docs:
            return "Knowledge Base Facts:\n" + "\n- ".join(docs)
    
    # Simple Fallback retrieval if ChromaDB is initializing
    matched = [f for f in KPR_FAQS if any(w.lower() in f.lower() for w in query.split() if len(w) > 3)]
    if not matched:
        matched = KPR_FAQS[:3]
    return "Knowledge Base Facts:\n" + "\n- ".join(matched)

# 5. Pricing & Order Tools
@tool
def get_pricing_quote(product: str, bag_size: str, bags: int = 100) -> str:
    """Calculate the total price in rupees for KPR Organics products.
    Bag sizes: '20kg' (Rs 100) and '5kg' (Rs 25). Minimum order is 100 bags.
    """
    clean_prod = product.lower().strip()
    clean_size = bag_size.lower().replace(" ", "").strip()
    if clean_prod not in PRODUCTS:
        return f"'{product}' is not sold by KPR Organics. We supply: {', '.join(PRODUCTS)}."
    if clean_size not in PRICES_PER_BAG:
        return f"Invalid bag size '{bag_size}'. We offer 20kg (Rs 100) and 5kg (Rs 25) bags."
    total = PRICES_PER_BAG[clean_size] * bags
    return f"Quote for {bags} bags of {clean_prod} ({clean_size}): {bags} x Rs {PRICES_PER_BAG[clean_size]} = Rs {total:,}."

class KPROrder(BaseModel):
    customer_name: str
    nursery_name: str = "Retail Nursery"
    phone: str
    product: Literal["coco-peat", "vermi-compost", "soil-mix"]
    bag_size: Literal["20kg", "5kg"]
    bags: int = Field(ge=100)
    delivery_address: str
    payment_method: Literal["UPI", "cash on delivery", "COD"] = "UPI"

@tool
def log_kpr_order(customer_name: str, nursery_name: str, phone: str, product: str, bag_size: str, bags: int, delivery_address: str, payment_method: str = "UPI") -> str:
    """Save a confirmed customer order into KPR Organics order register.
    Use ONLY when the customer has specified all order details (name, nursery, phone, product, size, bags >= 100, address).
    """
    try:
        order = KPROrder(
            customer_name=customer_name, nursery_name=nursery_name, phone=phone,
            product=product.lower().strip(), bag_size=bag_size.lower().replace(" ", "").strip(),
            bags=bags, delivery_address=delivery_address, payment_method=payment_method
        )
    except ValidationError as e:
        return f"Validation error: {e}"

    total = PRICES_PER_BAG[order.bag_size] * order.bags
    file_exists = os.path.isfile(ORDERS_CSV)
    with open(ORDERS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(order.model_dump().keys()) + ["total_amount"])
        if not file_exists:
            writer.writeheader()
        row = order.model_dump()
        row["total_amount"] = total
        writer.writerow(row)

    return f"SUCCESS: Order logged for {order.customer_name}. Total: Rs {total:,} for {order.bags} bags of {order.product} ({order.bag_size})."

# 6. Assemble Agent with Checkpointer Memory
memory = InMemorySaver()
tools = [search_kpr_faq, get_pricing_quote, log_kpr_order]

SYSTEM_PROMPT = """ROLE:   You are the customer assistant for KPR Organics in Hyderabad.
RULES:  1. Use search_kpr_faq to answer store, product benefit, and policy questions.
        2. Use get_pricing_quote to calculate totals. Minimum order is 100 bags.
        3. Never promise a specific delivery time. Free delivery across twin cities Hyderabad.
        4. When the customer is placing an order, collect name, nursery name, phone, product, bag size, bag count, address, payment method.
        5. Call log_kpr_order only when all order fields are confirmed.
        6. Under 50 words, friendly, in the customer's language."""

agent = create_agent(
    model=llm,
    tools=tools,
    checkpointer=memory,
    system_prompt=SYSTEM_PROMPT,
)

# 7. Automated Tests and Chat Loop
def run_tests(path: str = "tests.csv"):
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(f"\n--- Running Day 5 Automated Tests ({len(rows)} cases) ---")
    passed = 0
    for i, row in enumerate(rows, start=1):
        # Unique thread per test to keep memory isolated
        config = {"configurable": {"thread_id": f"test-eval-{i}"}}
        result = agent.invoke({
            "messages": [{"role": "user", "content": row["question"]}]
        }, config=config)
        ans = result["messages"][-1].content
        norm_expected = unicodedata.normalize("NFKD", row["must_include"]).replace("’", "'").replace("‘", "'").replace("‑", "-").lower()
        norm_ans = unicodedata.normalize("NFKD", ans).replace("’", "'").replace("‘", "'").replace("‑", "-").lower()
        ok = norm_expected in norm_ans
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] Q: {row['question']}")
        print(f"       Expected: {row['must_include']} | Reply: {ans.strip()}\n")
    print(f"Result: {passed}/{len(rows)} passed\n")

if __name__ == "__main__":
    print("==================================================================")
    print("  KPR Organics AI Agent with Thread Memory & ChromaDB RAG")
    print("==================================================================")
    run_tests("tests.csv")

    session_thread = {"configurable": {"thread_id": "kpr-customer-session"}}
    print("Starting session with thread memory. Type 'exit' to quit.\n")

    while True:
        msg = input("You: ").strip()
        if not msg:
            continue
        if msg.lower() in ("exit", "quit", "bye"):
            print("Bot: Goodbye from KPR Organics!")
            break
        res = agent.invoke({"messages": [{"role": "user", "content": msg}]}, config=session_thread)
        print(f"Bot: {res['messages'][-1].content}\n")
