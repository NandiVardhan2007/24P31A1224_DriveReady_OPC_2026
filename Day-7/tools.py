"""
tools.py - KPR Organics Domain Data, Pricing & Order Persistence (Day 7)
"""

import csv
import os
from dotenv import load_dotenv, find_dotenv
from langchain_groq import ChatGroq

load_dotenv(find_dotenv(), override=True)

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2, max_retries=3)

PRODUCTS = ["coco-peat", "vermi-compost", "soil-mix"]
BAG_PRICES = {"20kg": 100, "5kg": 25}
MIN_ORDER_BAGS = 100

ORDER_FIELDS = [
    "customer_name",
    "nursery_name",
    "phone",
    "product",
    "bag_size",
    "bags",
    "delivery_address",
    "payment_method",
    "unit_price",
    "delivery_fee",
    "total",
    "notes",
]


def calculate_order_totals(bag_size: str, bags: int) -> dict:
    """Compute unit_price, delivery_fee (free across Hyderabad), and final total."""
    unit_price = BAG_PRICES[bag_size]
    total = unit_price * bags
    return {
        "unit_price": unit_price,
        "delivery_fee": 0,  # Free delivery across the twin cities of Hyderabad
        "total": total,
    }


def save_order(order: dict, path: str = None) -> None:
    """Append one approved KPR Organics order to the CSV orders file."""
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "data", "orders.csv")
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ORDER_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: order.get(field, "") for field in ORDER_FIELDS})
