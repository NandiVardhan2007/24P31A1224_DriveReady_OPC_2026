"""
test_team.py - Automated Sign-Off Tests for KPR Organics AI Workforce (Day 8).

Run from Day-8/:
    python test_team.py
"""

import csv
import logging
import os
import sys
import uuid

from langgraph.errors import GraphRecursionError
from langgraph.types import Command

_BASE_DIR = os.path.dirname(__file__)
LOG_FILE = os.path.join(_BASE_DIR, "team.log")
DATA_CSV = os.path.join(_BASE_DIR, "data", "orders.csv")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()],
)

from team import graph


def row_count() -> int:
    if not os.path.exists(DATA_CSV):
        return 0
    with open(DATA_CSV, encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def test_faq_question():
    """Customer question -> sales answers using search_faq -> FINISH, no approval."""
    before = row_count()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    res = graph.invoke({"message": "Do you deliver across Hyderabad for free?", "done": []}, cfg)
    assert "__interrupt__" not in res, "FAQ question should NOT trigger owner approval!"
    assert "reply" in res and len(res["reply"]) > 0
    assert row_count() == before
    print(f"  Reply: {res['reply']}")


def test_order_yes():
    """Complete KPR Organics order + owner YES -> operations saves & generates invoice."""
    before = row_count()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    res = graph.invoke(
        {
            "message": (
                "I'm Ravi from GreenLeaf Nursery, phone 9876543210. "
                "Please book 150 bags of 20kg coco-peat to Madhapur, Hyderabad via UPI."
            ),
            "done": [],
        },
        cfg,
    )
    assert "__interrupt__" in res, "Expected owner_approval interrupt!"
    o = res["__interrupt__"][0].value["order"]
    print(f"  [INTERRUPT] Approve {o['customer_name']} · {o['bags']} x {o['bag_size']} {o['product']} · Rs {o['total']:,}? -> yes")
    res = graph.invoke(Command(resume="yes"), cfg)

    assert "Confirmed, Ravi!" in res["reply"], f"Unexpected reply: {res['reply']}"
    assert "INVOICE" in res["reply"]
    assert row_count() == before + 1
    print(f"  Reply:\n{res['reply']}")


def test_order_no():
    """Complete KPR Organics order + owner NO -> decline, CSV unchanged."""
    before = row_count()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    res = graph.invoke(
        {
            "message": (
                "Hi, I'm Priya from Flora Garden, phone 9123456780. "
                "Book 100 bags of 5kg vermi-compost to Jubilee Hills, Hyderabad by cash on delivery."
            ),
            "done": [],
        },
        cfg,
    )
    assert "__interrupt__" in res, "Expected owner_approval interrupt!"
    o = res["__interrupt__"][0].value["order"]
    print(f"  [INTERRUPT] Approve {o['customer_name']} · {o['bags']} x {o['bag_size']} {o['product']} · Rs {o['total']:,}? -> no")
    res = graph.invoke(Command(resume="no"), cfg)

    assert "can't confirm" in res["reply"].lower()
    assert row_count() == before
    print(f"  Reply: {res['reply']}")


def test_marketing_request():
    """Owner request -> marketing drafts post -> FINISH."""
    before = row_count()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 15}
    res = graph.invoke(
        {"message": "Owner: write a monsoon offer post for our coco-peat and vermi-compost bags for Hyderabad nurseries", "done": []},
        cfg,
    )
    assert "__interrupt__" not in res
    assert "post" in res and len(res["post"]) > 0
    assert row_count() == before
    print(f"  Reply: {res['reply']}")


def test_logging_and_recursion_limit():
    """Verify team.log recorded supervisor decisions and confirm low recursion_limit catches loops."""
    assert os.path.exists(LOG_FILE), "team.log was not created!"
    with open(LOG_FILE, encoding="utf-8") as f:
        log_text = f.read()
    assert "supervisor ->" in log_text, "Supervisor decisions missing from team.log"

    caught = False
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 2}
    try:
        graph.invoke({"message": "What is the price of 5kg soil-mix?", "done": []}, cfg)
    except GraphRecursionError:
        caught = True
    assert caught, "Expected GraphRecursionError when recursion_limit=2!"
    print("  Verified: team.log records decisions & GraphRecursionError is caught cleanly.")


TESTS = [
    ("1. FAQ question (sales -> FINISH)", test_faq_question),
    ("2. Order + YES (sales -> owner -> ops)", test_order_yes),
    ("3. Order + NO  (sales -> owner -> decline)", test_order_no),
    ("4. Owner post  (marketing -> FINISH)", test_marketing_request),
    ("5. Logging & recursion_limit safety", test_logging_and_recursion_limit),
]


def main():
    print("=" * 64)
    print("KPR Organics AI Workforce - Day 8 Sign-Off Tests")
    print("=" * 64)
    passed = failed = 0
    for name, fn in TESTS:
        print(f"\n[TEST] {name}")
        try:
            fn()
            print("  PASS")
            passed += 1
        except Exception as exc:
            print(f"  FAIL: {exc}")
            failed += 1
    print("\n" + "=" * 64)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 64)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
