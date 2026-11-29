import os
import json
import functools
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError, AuthenticationError

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)
MODEL = "openai/gpt-oss-20b"

PRODUCTS = ["coco-peat", "vermi-compost", "soil-mix"]
BAG_PRICES = {"20kg": 100, "5kg": 25}

def log_call(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        print(f"   [log] {func.__name__}{args} -> {result!r}")
        return result
    return wrapper

@log_call
def get_total(product: str, bag_size: str, bags: int = 1) -> int:
    """Return the total price in rupees for a number of bags of a KPR Organics product."""
    product = product.lower().strip()
    if product not in PRODUCTS:
        raise ValueError(f"'{product}' is not a KPR product. We sell: {', '.join(PRODUCTS)}")
    return BAG_PRICES[bag_size] * bags

SYSTEM = f"""ROLE:   You are the friendly assistant for KPR Organics, a supplier of coco-peat,
        vermi-compost and soil-mix for plant stores and nurseries in Hyderabad.
FACTS:  Products: {', '.join(PRODUCTS)}.
        Price per bag (same for all products): {json.dumps(BAG_PRICES)} in rupees.
        Minimum order: 100 bags. Free delivery across the twin cities of Hyderabad.
        Payment: UPI or cash on delivery.
        Address: Pragathi Nagar, KPHB, Hyderabad, beside DRK College, KPR Infra.
        Owner: K. Palla Reddy, phone +91 9849549595. The owner handles complaints.
RULES:  Never promise a delivery time. Never offer discounts.
        If the answer is not in FACTS, say "I'll check with the owner" and share the phone number.
        Work out totals carefully. Remember the customer's name and order during the chat.
FORMAT: Under 50 words, friendly. Reply in the customer's language (Telugu, Hindi or English)."""

def call_model(messages: list, temperature: float = 0.2) -> str:
    """Send messages to the model; return the reply, or a polite message if something fails."""
    try:
        response = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=temperature)
        return response.choices[0].message.content
    except RateLimitError:
        return "We're a little busy. Please try again in a minute."
    except AuthenticationError:
        return "Setup problem: the API key isn't working. Please tell the owner."
    except APIConnectionError:
        return "I can't reach the server right now. Please try again shortly."

history = [{"role": "system", "content": SYSTEM}]
MAX_TURNS = 8

def chat(user_text: str) -> str:
    history.append({"role": "user", "content": user_text})
    recent = [history[0]] + history[1:][-MAX_TURNS:]
    reply = call_model(recent)
    history.append({"role": "assistant", "content": reply})
    return reply

def classify(message: str) -> str:
    messages = [
        {"role": "system", "content": "Label the customer message with one word: order, question or complaint."},
        {"role": "user", "content": "need 200 bags vermi-compost for friday"},   {"role": "assistant", "content": "order"},
        {"role": "user", "content": "what is the price of 5kg bag?"},            {"role": "assistant", "content": "question"},
        {"role": "user", "content": "the bags you sent were torn"},              {"role": "assistant", "content": "complaint"},
        {"role": "user", "content": message},
    ]
    return call_model(messages, temperature=0).strip().lower()

ORDER_SYSTEM = """Extract the order from the customer's message.
Return ONLY JSON, no other text, with these keys:
shop_name (text), product (text), bag_size ("20kg" or "5kg"), bags (number), address (text), delivery_date (text).
Use null for anything the customer did not say."""

def extract_order(message: str):
    reply = call_model([{"role": "system", "content": ORDER_SYSTEM},
                        {"role": "user", "content": message}], temperature=0)
    try:
        return json.loads(reply)
    except json.JSONDecodeError:
        print("Could not read JSON:", reply)
        return None

if __name__ == "__main__":
    print("Total for 150 bags of 20kg coco-peat:", get_total("coco-peat", "20kg", 150))
    print("\nKPR Organics bot. Type 'bye' to exit.\n")
    while True:
        text = input("You: ")
        if text.lower().strip() in ("bye", "exit", "quit"):
            print("Bot: Thank you for contacting KPR Organics!")
            break
        print("Bot:", chat(text))
