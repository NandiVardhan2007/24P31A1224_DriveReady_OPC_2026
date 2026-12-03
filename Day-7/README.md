# Day 7 — KPR Organics Human-in-the-Loop Order Approval Graph

## 📌 Overview

Day 7 introduces **Human-in-the-Loop (HITL)** approval workflows using **LangGraph `interrupt()`** and `Command(resume=...)` with `InMemorySaver` checkpointing for **KPR Organics**.

Before any order is persisted to `data/orders.csv`, the graph pauses at `owner_approval`, presents the structured order summary to owner **K. Palla Reddy**, and only writes to the CSV if approved (`yes`).

---

## 🏗️ Architecture

```text
START ──▶ sales ──▶ owner_approval (interrupt)
                          │
              ┌───────────┴───────────┐
           (yes)                    (no)
              ▼                       ▼
         operations                decline
              │                       │
              └──────────▶ END ◀──────┘
```

### Key Components
1. **Pydantic Order Extraction (`KPROrder`)** — Extracts `customer_name`, `nursery_name`, `phone`, `product` (`coco-peat` / `vermi-compost` / `soil-mix`), `bag_size` (`20kg` / `5kg`), `bags` (`>= 100`), `delivery_address`, and `payment_method` (`UPI` / `cash on delivery` / `COD`).
2. **Deterministic Pricing (`tools.py`)** — `calculate_order_totals()` computes `unit_price` (`₹100` for `20kg`, `₹25` for `5kg`), free Hyderabad delivery (`₹0`), and total.
3. **HITL Interrupt (`owner_approval`)** — Pauses execution via `langgraph.types.interrupt()`, preserving state in `InMemorySaver`.
4. **Safe Persistence (`operations`)** — Calls `save_order()` only after explicit owner approval.

---

## 📁 Folder Structure

```text
Day-7/
├── .env.example      # Environment variable template
├── requirements.txt  # Python dependencies
├── tools.py          # KPR Organics catalog, pricing & CSV persistence
├── graph.py          # LangGraph HITL workflow & KPROrder schema
├── app.py            # Interactive CLI approval loop
├── task.py           # Entry point (invokes app.run())
├── test_graph.py     # Automated YES / NO / invalid-order tests
└── README.md         # This documentation
```

---

## ⚙️ Setup & Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Key
Copy `.env.example` to `.env` and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the Interactive App
```bash
python task.py
# or
python app.py
```

### 4. Run Automated Tests
```bash
python test_graph.py
```
