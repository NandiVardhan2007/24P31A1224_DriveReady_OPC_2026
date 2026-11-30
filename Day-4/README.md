# Day 4 — KPR Organics AI Agent with Tools & Structured Output

## 📌 Overview

Day 4 transforms the KPR Organics assistant into a full **tool-calling agent**. The LLM no longer does mental math or assumes facts; it queries specialized Python tools via function calling and validates customer orders through **Pydantic** schemas before logging them to a persistent CSV register (and Google Sheets).

---

## 🏗️ What's Inside

### 1. Tool Creation with `@tool`
* Functions decorated with `@tool` become callable capabilities exposed to the LLM.
* The tool's **name**, **type annotations**, and **docstring** act as the LLM's user manual.
* Tools included:
  1. `get_pricing_quote`: Performs precise arithmetic calculations in Python for any bag quantity.
  2. `check_product_catalog`: Validates product names against KPR's official inventory.
  3. `get_delivery_and_policies`: Returns verified delivery, payment, and complaint guidelines.
  4. `log_kpr_order`: Validates complete orders and logs them to `kpr_organics_orders.csv`.

### 2. Structured Output Validation with Pydantic
* The `KPROrder` class inherits from `BaseModel`.
* **Java Comparison:** This behaves like a Java DTO with Jakarta Bean Validation (`@NotNull`, `@Min(100)`):
  ```python
  class KPROrder(BaseModel):
      bags: int = Field(..., ge=100) # Enforces minimum 100 bags
      product: Literal["coco-peat", "vermi-compost", "soil-mix"]
  ```

### 3. Persistent Order Storage
* Confirmed orders are appended to `kpr_organics_orders.csv` with columns:
  `customer_name, nursery_name, phone, product, bag_size, bags, total_amount, delivery_address, payment_method`.
* Supports optional cloud synchronization to Google Sheets via `gspread`.

---

## 📁 Folder Structure

```text
Day-4/
├── .env.example              # Environment variable template
├── .env                      # Your Groq API key
├── kpr_organics_orders.csv   # Auto-created order log
├── task.py                   # Complete Day 4 implementation
└── README.md                 # Documentation & study notes
```

---

## ⚙️ Setup & Run

### 1. Configure API Key
Ensure `.env` contains your key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 2. Run
```bash
python task.py
```
Try asking:
* *"How much for 150 bags of 20kg coco-peat?"* (Agent invokes `get_pricing_quote`)
* *"Do you sell neem cake?"* (Agent invokes `check_product_catalog`)
* *"I am Ramesh from Green Nursery, phone 9876543210. Book 100 bags of 20kg soil-mix to Pragathi Nagar, paying cash on delivery."* (Agent gathers details and calls `log_kpr_order`)
