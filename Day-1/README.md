# Day 1 — KPR Organics Customer Assistant

## 📌 Overview

Day 1 builds a **single-turn AI assistant** for **KPR Organics** — a Hyderabad-based supplier of coco-peat, vermi-compost and soil-mix for plant stores and nurseries. The assistant answers customer questions in English, Telugu or Hindi and strictly follows company rules.

---

## 🏗️ What's Inside

### System Prompt Engineering (4 Pillars)

| Pillar | Detail |
|--------|--------|
| **ROLE** | Customer assistant for KPR Organics |
| **FACTS** | Products, bag sizes & prices, minimum order, delivery, payment, address, owner contact |
| **RULES** | Never promise delivery time · Never offer discounts · Escalate unknowns to owner |
| **FORMAT** | ≤ 50 words · Friendly · Match customer's language (Telugu / Hindi / English) |

### Groq API Integration
* Uses the **OpenAI-compatible Groq endpoint** (`https://api.groq.com/openai/v1`) with the `openai` Python SDK.
* Model: `openai/gpt-oss-20b` at `temperature=0.2` for consistent, friendly responses.

---

## 📁 Folder Structure

```text
Day-1/
├── .env.example   # Environment variable template
├── .env           # Your actual key (git-ignored)
├── task.py        # KPR Organics single-turn assistant
└── README.md      # This file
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

### 3. Run
```bash
python task.py
```
Type your question when prompted and the bot replies instantly.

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
