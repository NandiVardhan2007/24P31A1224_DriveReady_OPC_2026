"""
test_graph.py - Automated tests for the KPR Organics approval graph (Day 7).

Run from Day-7/:
    python test_graph.py
"""

import csv
import os
import uuid
import sys

from langgraph.types import Command
from graph import graph

DATA_CSV = os.path.join(os.path.dirname(__file__), "data", "orders.csv")


def row_count() -> int:
    if not os.path.exists(DATA_CSV):
        return 0
    with open(DATA_CSV, encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def invoke_with_approval(message: str, owner_answer: str):
    """Invoke the graph, automatically resume the interrupt with owner_answer."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"message": message}, config)

    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        order = payload["order"]
        print(f"  [INTERRUPT] {payload['question']}")
        print(
            f"              {order['customer_name']} · {order['bags']} x {order['bag_size']} {order['product']} · "
            f"{order['delivery_address']} · Rs {order['total']:,}"
        )
        print(f"  Owner answers: {owner_answer}")
        result = graph.invoke(Command(resume=owner_answer), config)

    return result


def test_yes_path():
    """Owner says yes -> KPR Organics order confirmed and saved."""
    before = row_count()
    result = invoke_with_approval(
        "I'm Ravi from GreenLeaf Nursery, phone 9876543210. "
        "Please book 150 bags of 20kg coco-peat to Madhapur, Hyderabad via UPI.",
        "yes",
    )
    after = row_count()
    assert result["reply"].startswith("Confirmed"), f"Unexpected reply: {result['reply']}"
    assert after == before + 1, f"Expected 1 new row, got {after - before}"
    print(f"  Reply  : {result['reply']}")
    print(f"  Saved  : {after} row(s) in {DATA_CSV}")


def test_no_path():
    """Owner says no -> polite decline, nothing saved."""
    before = row_count()
    result = invoke_with_approval(
        "Hi, I'm Priya from Flora Garden, phone 9123456780. "
        "Need 100 bags of 5kg vermi-compost to Jubilee Hills, Hyderabad by cash on delivery.",
        "no",
    )
    after = row_count()
    assert "can't confirm" in result["reply"].lower(), f"Unexpected reply: {result['reply']}"
    assert after == before, f"Expected no new rows, got {after - before}"
    print(f"  Reply  : {result['reply']}")
    print(f"  CSV rows unchanged at {after}")


def test_invalid_item_or_qty():
    """Invalid product or < 100 bags -> Pydantic/LLM rejects at sales; owner never asked."""
    before = row_count()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    try:
        result = graph.invoke(
            {"message": "I'm Kiran. Book 20 bags of chemical fertilizer to Secunderabad."},
            config,
        )
        if "__interrupt__" in result:
            raise AssertionError("Graph reached owner_approval with an invalid item/qty!")
    except AssertionError:
        raise
    except Exception as exc:
        print(f"  Validation error caught at sales node: {type(exc).__name__}")
    after = row_count()
    assert after == before, f"CSV must not change for invalid orders; got {after - before} new rows"
    print(f"  Owner was never asked. CSV still at {after} row(s).")


def test_break_on_purpose_explained():
    """
    Explain why save_order() must stay AFTER interrupt() (in operations, not owner_approval).
    On resume, LangGraph re-executes the interrupted node from its first line.
    """
    print("  Code-review: placing save_order() before interrupt() inside owner_approval")
    print("  causes duplicate writes (once before pause, once on resume) even if owner says 'no'.")
    print("  Keeping save_order() in operations guarantees only approved orders are persisted.")


TESTS = [
    ("1. YES path (approved -> saved)", test_yes_path),
    ("2. NO path (declined -> not saved)", test_no_path),
    ("3. Invalid product/qty (blocked at sales)", test_invalid_item_or_qty),
    ("4. Break-it explanation (node re-execution)", test_break_on_purpose_explained),
]


def main():
    print("=" * 60)
    print("KPR Organics Approval Graph - Day 7 Tests")
    print("=" * 60)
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
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
