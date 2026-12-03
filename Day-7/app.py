"""
app.py - KPR Organics Order Approval CLI (Day 7)

Run from Day-7/:
    python app.py

One thread per order. The graph pauses at owner_approval (interrupt),
shows the owner a summary, and continues only after a yes or no.
"""

import uuid
from langgraph.types import Command
from graph import graph


def run():
    print("KPR Organics - Order Approval System (Owner: K. Palla Reddy)")
    print("Products: coco-peat, vermi-compost, soil-mix | Sizes: 20kg (Rs 100), 5kg (Rs 25) | Min: 100 bags")
    print("Type 'quit' to exit.\n")

    while True:
        msg = input("Customer: ").strip()
        if msg.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}

        try:
            result = graph.invoke({"message": msg}, config)

            if "__interrupt__" in result:
                payload = result["__interrupt__"][0].value
                order = payload["order"]
                print(
                    f"\nOWNER (K. Palla Reddy) - Approve?  "
                    f"{order['customer_name']} ({order['nursery_name']}) · "
                    f"{order['bags']} x {order['bag_size']} {order['product']} · "
                    f"{order['delivery_address']} · {order['payment_method']} · Rs {order['total']:,}"
                )
                answer = input("yes / no: ").strip()
                result = graph.invoke(Command(resume=answer), config)

            print(f"Bot: {result['reply']}\n")

        except Exception as exc:
            print(
                "Bot: Sorry, I couldn't read that order. Please include your name, product "
                "(coco-peat/vermi-compost/soil-mix), bag size (20kg/5kg), quantity (min 100 bags), "
                "Hyderabad delivery address, and payment method."
            )
            print(f"     (error: {exc})\n")


if __name__ == "__main__":
    run()
