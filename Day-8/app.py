"""
app.py - KPR Organics AI Workforce CLI (Day 8)

Run from Day-8/:
    python app.py
"""

import logging
import os
import uuid
from langgraph.types import Command
from langgraph.errors import GraphRecursionError

_LOG_PATH = os.path.join(os.path.dirname(__file__), "team.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(_LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
)

from team import graph


def run():
    print("KPR Organics - AI Workforce (Supervisor + Sales + Marketing + Operations)")
    print("Type a customer message, or start with 'Owner:' for marketing requests. 'quit' to stop.\n")

    while True:
        msg = input("\n> ").strip()
        if msg.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        config = {
            "configurable": {"thread_id": str(uuid.uuid4())},
            "recursion_limit": 15,
        }
        try:
            result = graph.invoke({"message": msg, "done": []}, config)
            if "__interrupt__" in result:
                o = result["__interrupt__"][0].value["order"]
                print(
                    f"\nOWNER (K. Palla Reddy), approve? {o['customer_name']} ({o['nursery_name']}) · "
                    f"{o['bags']} x {o['bag_size']} {o['product']} · "
                    f"{o['delivery_address']} · Rs {o['total']:,}"
                )
                answer = input("yes / no: ").strip()
                result = graph.invoke(Command(resume=answer), config)
            print("Bot:", result["reply"])
        except GraphRecursionError:
            print("Bot: Sorry, that took longer than expected. Owner K. Palla Reddy (+91 9849549595) will reply personally.")
        except Exception:
            logging.getLogger("team").exception("error")
            print("Bot: Sorry, something went wrong. Please try again.")


if __name__ == "__main__":
    run()
