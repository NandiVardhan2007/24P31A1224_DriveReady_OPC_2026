"""
Day 04 - KPR Organics AI Agent with Tools, Structured Output & Order Logging
Topics:
  - Function calling and tool definitions with @tool
  - Pydantic models for structured data validation (like Java Bean Validation)
  - Tool execution in LangChain's create_agent
  - Order logging to CSV and Google Sheets (gspread)
"""

import os
import csv
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent

# 1. Load API Key
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY is not set. Check your .env file.")

# 2. Connect Groq Chat Model
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    api_key=api_key,
)

# 3. KPR Organics Catalog & Business Constants
PRODUCTS = ["coco-peat", "vermi-compost", "soil-mix"]
PRICES_PER_BAG = {"20kg": 100, "5kg": 25}
MIN_ORDER_BAGS = 100
ORDERS_CSV = "kpr_organics_orders.csv"

# 4. Pydantic Order Schema (Java: DTO with validation annotations)
class KPROrder(BaseModel):
    """Structured and validated order for KPR Organics products."""
    customer_name: str = Field(..., description="Customer's full name")
    nursery_name: str = Field(default="Retail Customer", description="Nursery or plant store name")
    phone: str = Field(..., description="Customer phone number (10 digits)")
    product: Literal["coco-peat", "vermi-compost", "soil-mix"] = Field(..., description="Organic product name")
    bag_size: Literal["20kg", "5kg"] = Field(..., description="Bag weight: '20kg' or '5kg'")
    bags: int = Field(..., ge=100, description="Number of bags (minimum 100 bags required)")
    delivery_address: str = Field(..., description="Complete delivery address in Hyderabad")
    payment_method: Literal["UPI", "cash on delivery", "COD"] = Field(default="UPI", description="Payment method: UPI or COD")

# 5. Define Tools with @tool Decorator

@tool
def get_pricing_quote(product: str, bag_size: str, bags: int = 100) -> str:
    """Calculate the total price in rupees for KPR Organics products.
    Use this whenever a customer asks about prices, totals, or estimates.
    Valid bag sizes: '20kg' (Rs 100) and '5kg' (Rs 25). Minimum order is 100 bags.
    """
    clean_product = product.lower().strip()
    clean_size = bag_size.lower().replace(" ", "").strip()

    if clean_product not in PRODUCTS:
        return f"'{product}' is not sold by KPR Organics. We supply: {', '.join(PRODUCTS)}."

    if clean_size not in PRICES_PER_BAG:
        return f"Invalid bag size '{bag_size}'. We offer only 20kg (Rs 100) and 5kg (Rs 25) bags."

    rate = PRICES_PER_BAG[clean_size]
    total = rate * bags
    note = " (Note: Minimum order is 100 bags for free delivery)" if bags < MIN_ORDER_BAGS else ""
    return f"Quote for {bags} bags of {clean_product} ({clean_size}): {bags} x Rs {rate} = Rs {total:,}{note}."

@tool
def check_product_catalog(product: str) -> str:
    """Check whether a product is available in KPR Organics catalogue and describe its benefits."""
    clean_product = product.lower().strip()
    if clean_product in PRODUCTS:
        return (
            f"Yes, {clean_product} is available at KPR Organics in 20kg (Rs 100) and 5kg (Rs 25) bags. "
            f"It helps improve plant growth and root strength."
        )
    return (
        f"Sorry, '{product}' is not in our catalogue. "
        f"KPR Organics specializes in: {', '.join(PRODUCTS)}."
    )

@tool
def get_delivery_and_policies() -> str:
    """Provides confirmed KPR Organics delivery, payment, and complaint policies."""
    return (
        "Delivery: Free delivery across the twin cities of Hyderabad. "
        "Minimum order: 100 bags. Delivery dates/times are arranged by the dispatch team. "
        "Payment: UPI or Cash on Delivery (COD). "
        "Complaints & Discounts: Handled exclusively by the owner, K. Palla Reddy (+91 9849549595)."
    )

@tool
def log_kpr_order(
    customer_name: str,
    nursery_name: str,
    phone: str,
    product: str,
    bag_size: str,
    bags: int,
    delivery_address: str,
    payment_method: str = "UPI",
) -> str:
    """Save a confirmed customer order into KPR Organics order register.
    Use ONLY when the customer has provided all required details:
    customer name, nursery/store name, phone, product, bag size, number of bags (>= 100),
    delivery address, and payment method.
    """
    clean_size = bag_size.lower().replace(" ", "").strip()
    clean_product = product.lower().strip()

    # Pydantic validation gate (checks minimum order >= 100, valid literals, etc.)
    try:
        order = KPROrder(
            customer_name=customer_name,
            nursery_name=nursery_name,
            phone=phone,
            product=clean_product,
            bag_size=clean_size,
            bags=bags,
            delivery_address=delivery_address,
            payment_method=payment_method,
        )
    except ValidationError as err:
        errors = [f"{e['loc'][0]}: {e['msg']}" for e in err.errors()]
        return f"Order validation failed: {'; '.join(errors)}. Please ask the customer to correct these."

    total_amount = PRICES_PER_BAG[order.bag_size] * order.bags

    # Write to local persistent CSV register
    file_exists = os.path.isfile(ORDERS_CSV)
    with open(ORDERS_CSV, "a", newline="", encoding="utf-8") as f:
        fieldnames = [
            "customer_name", "nursery_name", "phone", "product",
            "bag_size", "bags", "total_amount", "delivery_address", "payment_method"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        row = order.model_dump()
        row["total_amount"] = total_amount
        writer.writerow(row)

    # Optional: Google Sheets sync using gspread if service credentials are present
    gspread_msg = ""
    try:
        import gspread
        gc = gspread.service_account(filename="google_creds.json")
        sh = gc.open("KPR_Organics_Orders").sheet1
        sh.append_row([
            order.customer_name, order.nursery_name, order.phone,
            order.product, order.bag_size, order.bags, total_amount,
            order.delivery_address, order.payment_method
        ])
        gspread_msg = " (synced to Google Sheets)"
    except Exception:
        # Fall back cleanly to CSV without failing
        gspread_msg = " (saved to local orders CSV register)"

    return (
        f"SUCCESS: Order confirmed and booked for {order.customer_name} ({order.nursery_name})! "
        f"{order.bags} bags of {order.product} ({order.bag_size}). "
        f"Total: Rs {total_amount:,}. Payment: {order.payment_method}. "
        f"Delivery to: {order.delivery_address}{gspread_msg}."
    )

# 6. Assemble the Agent
TOOLS = [get_pricing_quote, check_product_catalog, get_delivery_and_policies, log_kpr_order]

SYSTEM_PROMPT = """ROLE:   You are the friendly order assistant for KPR Organics in Hyderabad.
FACTS:  Products: coco-peat, vermi-compost, soil-mix.
        Sizes & Prices: 20kg = Rs 100, 5kg = Rs 25 (same for all products).
        Minimum order: 100 bags (for free delivery in Hyderabad twin cities).
        Payment: UPI or Cash on Delivery.
        Owner: K. Palla Reddy (+91 9849549595) for complaints or special discounts.
RULES:  1. Use get_pricing_quote for pricing calculations.
        2. Use check_product_catalog to verify available products.
        3. Use get_delivery_and_policies for delivery questions. Never promise a specific delivery time.
        4. When the customer wants to order, ensure they provide:
           customer name, nursery name, phone, product, bag size, bag count (>= 100), address, and payment method.
           If bag count < 100, explain the 100-bag minimum order rule.
        5. Call log_kpr_order ONLY when all details are gathered and confirmed.
        6. Keep answers polite, professional, under 60 words, in the customer's language."""

agent = create_agent(
    model=llm,
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
)

# 7. Interactive Execution Loop
if __name__ == "__main__":
    print("=========================================================")
    print("  KPR Organics AI Order Agent (Tools + Pydantic + CSV)")
    print("=========================================================")
    print("Registered Tools:")
    for t in TOOLS:
        print(f"  - {t.name}: {t.description.splitlines()[0]}")
    print("---------------------------------------------------------")
    print("Chat with the agent. Type 'exit' to quit.\n")

    history_messages = []

    while True:
        user_msg = input("You: ").strip()
        if not user_msg:
            continue
        if user_msg.lower() in ("exit", "quit", "bye"):
            print("Bot: Thank you for visiting KPR Organics!")
            break

        history_messages.append({"role": "user", "content": user_msg})
        response = agent.invoke({"messages": history_messages})
        agent_reply = response["messages"][-1].content
        history_messages.append({"role": "assistant", "content": agent_reply})

        print(f"Bot: {agent_reply}\n")
