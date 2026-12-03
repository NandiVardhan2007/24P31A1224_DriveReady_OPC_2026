"""
agents.py - KPR Organics Specialist Workers: Sales, Marketing, Owner Approval, Operations (Day 8)
"""

import logging
from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langgraph.types import interrupt
from tools import (
    llm,
    get_price,
    search_faq,
    calculate_order_totals,
    save_order,
)

log = logging.getLogger("team")


class KPROrder(BaseModel):
    """A structured order extracted from a KPR Organics customer's message."""
    customer_name: str = Field(description="Customer's name")
    nursery_name: str = Field(default="Retail Store", description="Plant store or nursery name")
    phone: str = Field(default="Not provided", description="Customer phone number")
    product: Literal["coco-peat", "vermi-compost", "soil-mix"] = Field(
        description="Exact matching product from KPR Organics catalogue"
    )
    bag_size: Literal["20kg", "5kg"] = Field(
        description="Bag size: '20kg' (Rs 100) or '5kg' (Rs 25)"
    )
    bags: int = Field(description="Number of bags ordered (minimum 100)", ge=100)
    delivery_address: str = Field(description="Delivery address in Hyderabad twin cities")
    payment_method: Literal["UPI", "cash on delivery", "COD"] = Field(
        default="UPI",
        description="Payment method: UPI or cash on delivery (COD)",
    )
    notes: Optional[str] = Field(default=None, description="Optional delivery or packing notes")


class OrderCheck(BaseModel):
    """Checks whether a customer message contains a complete KPR Organics order."""
    complete: bool = Field(
        description=(
            "True ONLY if customer_name, product (coco-peat/vermi-compost/soil-mix), "
            "bag_size (20kg/5kg), bags (>= 100), and delivery_address are ALL given"
        )
    )
    order: Optional[KPROrder] = Field(
        default=None,
        description="Fill ONLY when complete is true",
    )


SALES_PROMPT = """You are Sales & Support for KPR Organics (Hyderabad).
Products: coco-peat, vermi-compost, soil-mix (20kg = Rs 100, 5kg = Rs 25; min order 100 bags).
Free delivery across the twin cities of Hyderabad. Payment: UPI or cash on delivery.
Owner: K. Palla Reddy (+91 9849549595). Never promise a delivery time or offer discounts.
Use get_price and search_faq; never guess prices or policies.
If the customer wants to order, ensure you have: customer_name, product, bag_size, bags (>= 100),
and delivery_address; ask for anything missing.
When an order is complete, state the total and say owner K. Palla Reddy will confirm it.
Keep replies friendly and under 60 words."""

sales_agent = create_agent(
    model=llm,
    tools=[get_price, search_faq],
    system_prompt=SALES_PROMPT,
)
checker = llm.with_structured_output(OrderCheck)


def sales(state: dict) -> dict:
    """Sales & Support: answer questions or collect and validate a complete order."""
    result = sales_agent.invoke({"messages": [{"role": "user", "content": state["message"]}]})
    update = {
        "reply": result["messages"][-1].content,
        "done": state.get("done", []) + ["sales"],
    }
    try:
        check = checker.invoke(state["message"])
    except Exception:
        check = None
    if check and check.complete and check.order:
        o = check.order.model_dump()
        o["notes"] = o.get("notes") or ""
        o.update(calculate_order_totals(o["bag_size"], o["bags"]))
        update["order"] = o
    log.info("sales: order=%s", update.get("order"))
    return update


def marketing(state: dict) -> dict:
    """Marketing: draft short promotional posts for KPR Organics (owner reviews before posting)."""
    post = llm.invoke([
        (
            "system",
            "You write short, warm Instagram/WhatsApp posts for KPR Organics in Hyderabad "
            "(coco-peat, vermi-compost, soil-mix for nurseries and plant stores). "
            "Under 45 words. Never invent prices, discounts, or offers the owner didn't give.",
        ),
        ("human", state["message"]),
    ]).content
    log.info("marketing: draft post written")
    return {
        "post": post,
        "reply": "Draft post for you to review:\n" + post,
        "done": state.get("done", []) + ["marketing"],
    }


def owner_approval(state: dict) -> dict:
    """Pause the graph and wait for owner K. Palla Reddy's yes / no."""
    decision = interrupt({"question": "Approve this KPR Organics order?", "order": state["order"]})
    approved = str(decision).strip().lower() in ("yes", "y")
    log.info("owner_approval: approved=%s", approved)
    return {"approved": approved}


def operations(state: dict) -> dict:
    """Operations: save approved order to data/orders.csv and generate an invoice."""
    o = state["order"]
    save_order(o)
    invoice = (
        f"INVOICE · KPR Organics (Pragathi Nagar, KPHB, Hyderabad)\n"
        f"{o['customer_name']} ({o['nursery_name']}) · {o['bags']} x {o['bag_size']} {o['product']} · "
        f"{o['delivery_address']} ({o['payment_method']})\n"
        f"Delivery: Free (Hyderabad) | Total: Rs {o['total']:,}"
    )
    log.info("operations: saved and invoiced Rs %s", o["total"])
    return {
        "invoice": invoice,
        "reply": f"Confirmed, {o['customer_name']}!\n{invoice}",
        "done": state.get("done", []) + ["operations"],
    }


def decline(state: dict) -> dict:
    """Politely inform the customer that the order could not be confirmed."""
    log.info("decline: owner said no")
    return {
        "reply": (
            "Sorry, we can't confirm this order right now. "
            "Owner K. Palla Reddy (+91 9849549595) will contact you shortly."
        )
    }
