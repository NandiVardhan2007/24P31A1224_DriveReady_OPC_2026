"""
tools.py - KPR Organics Tools, Persistent ChromaDB FAQ & Order Persistence (Day 8)
"""

import csv
import os
import chromadb
from dotenv import load_dotenv, find_dotenv
from langchain.tools import tool
from langchain_groq import ChatGroq

load_dotenv(find_dotenv(), override=True)

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2, max_retries=3)

PRODUCTS = ["coco-peat", "vermi-compost", "soil-mix"]
BAG_PRICES = {"20kg": 100, "5kg": 25}
MIN_ORDER_BAGS = 100

KPR_FAQS = {
    "products": "KPR Organics supplies coco-peat, vermi-compost, and soil-mix for plant stores and nurseries in Hyderabad. All products improve plant growth and strength.",
    "pricing": "Prices are uniform across all products: 20kg bag costs Rs 100, and 5kg bag costs Rs 25.",
    "minimum_order": "The minimum order is 100 bags (e.g. 100 x 20kg = Rs 10,000 or 100 x 5kg = Rs 2,500).",
    "delivery": "Delivery is completely free across the twin cities of Hyderabad. Never promise a specific delivery time.",
    "payment": "Accepted payment methods are UPI and cash on delivery (COD).",
    "address": "KPR Organics is located at Pragathi Nagar, KPHB, Hyderabad, beside DRK College, KPR Infra.",
    "owner": "The owner is K. Palla Reddy, phone +91 9849549595. The owner handles all complaints and bulk discounts.",
    "discounts": "We do not offer discounts through the assistant; please contact owner K. Palla Reddy (+91 9849549595).",
}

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

_BASE_DIR = os.path.dirname(__file__)
_CHROMA_PATH = os.path.join(_BASE_DIR, "data", "chroma")
_chroma_client = chromadb.PersistentClient(path=_CHROMA_PATH)
_faq_collection = _chroma_client.get_or_create_collection(name="kpr_organics_faq")
_faq_collection.upsert(
    ids=list(KPR_FAQS.keys()),
    documents=list(KPR_FAQS.values()),
)


@tool
def get_price(product: str, bag_size: str = "20kg", bags: int = 100) -> str:
    """Look up the price of a KPR Organics product (coco-peat, vermi-compost, soil-mix) and calculate total."""
    clean_p = product.lower().strip()
    clean_s = bag_size.lower().replace(" ", "").strip()
    if clean_p not in PRODUCTS:
        return f"'{product}' is not sold by KPR Organics. We supply: {', '.join(PRODUCTS)}."
    if clean_s not in BAG_PRICES:
        return f"Invalid bag size '{bag_size}'. Available sizes: 20kg (Rs 100) and 5kg (Rs 25)."
    if bags < MIN_ORDER_BAGS:
        return (
            f"Minimum order is {MIN_ORDER_BAGS} bags (requested {bags}). "
            f"100 x {clean_s} {clean_p} = Rs {BAG_PRICES[clean_s] * MIN_ORDER_BAGS:,}."
        )
    total = BAG_PRICES[clean_s] * bags
    return f"{bags} x {clean_s} {clean_p} @ Rs {BAG_PRICES[clean_s]} = Rs {total:,} (Free Hyderabad delivery)."


@tool
def search_faq(question: str) -> str:
    """Search KPR Organics store FAQs (products, pricing, minimum order, Hyderabad delivery, payment, address, owner)."""
    hits = _faq_collection.query(query_texts=[question], n_results=2)["documents"][0]
    return "\n".join(hits)


def calculate_order_totals(bag_size: str, bags: int) -> dict:
    """Compute unit_price, delivery_fee (free across Hyderabad), and final total."""
    unit_price = BAG_PRICES[bag_size]
    total = unit_price * bags
    return {
        "unit_price": unit_price,
        "delivery_fee": 0,
        "total": total,
    }


def save_order(order: dict, path: str = None) -> None:
    """Append one approved KPR Organics order to the CSV orders file."""
    if path is None:
        path = os.path.join(_BASE_DIR, "data", "orders.csv")
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ORDER_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({field: order.get(field, "") for field in ORDER_FIELDS})
