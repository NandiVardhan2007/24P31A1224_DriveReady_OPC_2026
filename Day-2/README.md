# Day 2 — KPR Organics Multi-Turn Bot

## 📌 Overview

Day 2 evolves the KPR Organics assistant into a proper **multi-turn conversational bot** with memory, intent classification, structured order extraction, and a pricing tool — all built for the same KPR Organics domain.

---

## 🏗️ What's Inside

### 1. Pricing Tool with `@log_call` Decorator
* `get_total(product, bag_size, bags)` — computes order totals in rupees and validates that the product is in the KPR catalogue.
* Wrapped with a `log_call` decorator that prints every tool invocation for transparency.

### 2. Few-Shot Intent Classifier
* `classify(message)` — labels any customer message as **order**, **question**, or **complaint** using 3-shot in-context examples.
* Runs at `temperature=0` for deterministic output.

### 3. Structured JSON Order Extraction
* `extract_order(message)` — parses free-text orders into a clean JSON object with keys: `shop_name`, `product`, `bag_size`, `bags`, `address`, `delivery_date`.
* Returns `null` for fields the customer didn't mention.

### 4. Stateful Multi-Turn Chat (Sliding Window Memory)
* `chat(user_text)` — maintains a full conversation `history` list.
* Keeps only the last `MAX_TURNS = 8` messages to avoid token overflow while preserving recent context.

### 5. Error Resilience
* Gracefully handles `RateLimitError`, `AuthenticationError`, and `APIConnectionError` with user-friendly messages instead of crashes.

---

## 📁 Folder Structure

```text
Day-2/
├── .env.example    # Environment variable template
├── .env            # Your actual key (git-ignored)
├── task.py         # KPR Organics multi-turn bot (all logic)
├── test_task.py    # Quick smoke-tests for classify & extract_order
└── README.md       # This file
```

---

## ⚙️ Setup & Run

### 1. Install Dependencies
```bash
pip install openai python-dotenv
```

### 2. Configure API Key
Copy `.env.example` to `.env` and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the Bot
```bash
python task.py
```
Type messages and chat with the KPR Organics bot. Type `bye` / `exit` / `quit` to end the session.

### 4. Run the Tests
```bash
python test_task.py
```
Tests the classifier and order extractor with real sample messages.

---

## 🌿 About KPR Organics

| Info | Detail |
|------|--------|
| **Products** | Coco-peat · Vermi-compost · Soil-mix |
| **Bag Sizes** | 20 kg @ ₹100 · 5 kg @ ₹25 (all products) |
| **Min Order** | 100 bags |
| **Delivery** | Free across Hyderabad twin cities |
| **Payment** | UPI or cash on delivery |
| **Address** | Pragathi Nagar, KPHB, beside DRK College, KPR Infra |
| **Owner** | K. Palla Reddy — +91 9849549595 |
