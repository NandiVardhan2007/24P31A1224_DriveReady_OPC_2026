"""
graph.py - KPR Organics Human-in-the-Loop Order Approval Graph (Day 7)
"""

from typing import Literal, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from tools import llm, calculate_order_totals, save_order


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
    bags: int = Field(
        description="Number of bags ordered (minimum order is 100 bags)",
        ge=100,
    )
    delivery_address: str = Field(description="Delivery address in Hyderabad twin cities")
    payment_method: Literal["UPI", "cash on delivery", "COD"] = Field(
        default="UPI",
        description="Payment method: UPI or cash on delivery (COD)",
    )
    notes: Optional[str] = Field(default=None, description="Optional delivery or packing notes")


class KPRState(TypedDict, total=False):
    message: str     # raw customer message
    order: dict      # written by sales (Pydantic + pricing totals)
    approved: bool   # written by owner_approval
    reply: str       # written by operations or decline


extractor = llm.with_structured_output(KPROrder)


def sales(state: KPRState) -> dict:
    """Sales & Support: extract and validate the KPR Organics order, compute totals."""
    order = extractor.invoke(state["message"])
    totals = calculate_order_totals(order.bag_size, order.bags)
    return {
        "order": {
            **order.model_dump(),
            "notes": order.notes or "",
            **totals,
        }
    }


def owner_approval(state: KPRState) -> dict:
    """Human-in-the-loop: pause and wait for K. Palla Reddy's yes / no."""
    decision = interrupt(
        {"question": "Approve this KPR Organics order?", "order": state["order"]}
    )
    return {"approved": str(decision).strip().lower() in ("yes", "y")}


def operations(state: KPRState) -> dict:
    """Operations: save the confirmed order and send a confirmation reply."""
    o = state["order"]
    save_order(o)
    return {
        "reply": (
            f"Confirmed, {o['customer_name']} ({o['nursery_name']})! "
            f"{o['bags']} x {o['bag_size']} {o['product']} to {o['delivery_address']} "
            f"via {o['payment_method']} - Total Rs {o['total']:,} (Free Hyderabad delivery)."
        )
    }


def decline(state: KPRState) -> dict:
    """Politely inform the customer that the order could not be confirmed."""
    return {
        "reply": (
            "Sorry, we can't confirm this order right now. "
            "Owner K. Palla Reddy (+91 9849549595) will contact you shortly."
        )
    }


def after_approval(state: KPRState) -> str:
    """Conditional edge: route to operations (yes) or decline (no)."""
    return "operations" if state.get("approved") else "decline"


builder = StateGraph(KPRState)
builder.add_node("sales", sales)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "sales")
builder.add_edge("sales", "owner_approval")
builder.add_conditional_edges(
    "owner_approval",
    after_approval,
    {"operations": "operations", "decline": "decline"},
)
builder.add_edge("operations", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())
