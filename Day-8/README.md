# Day 8 — KPR Organics Multi-Agent AI Workforce

## 📌 Overview

Day 8 brings together all workshop concepts into a **supervisor-routed multi-agent AI workforce** for **KPR Organics** (Hyderabad):

- **Supervisor** (`team.py`): Routes each request using deterministic code rules first, falling back to LLM structured `Decision` (`marketing`, `sales`, `operations`, `FINISH`).
- **Sales & Support** (`agents.py`): ReAct agent equipped with `get_price` and `search_faq` (backed by persistent ChromaDB in `data/chroma/`), plus structured `OrderCheck` extraction.
- **Marketing** (`agents.py`): Drafts short, warm WhatsApp/Instagram posts when prompted with `Owner: ...`.
- **Owner Approval** (`agents.py`): LangGraph `interrupt()` gate for owner **K. Palla Reddy** before any order is finalized.
- **Operations & Decline** (`agents.py`): Persists approved orders to `data/orders.csv` and generates formatted invoices, or politely declines.
- **Safety & Observability**: `recursion_limit=15` loop guard (`GraphRecursionError`) and structured logging to `team.log`.

---

## 🏗️ Architecture

```text
START ──▶ supervisor ──▶ sales ──────────┐
               │                         │
               ├──▶ marketing ───────────┼──▶ supervisor ──▶ FINISH (END)
               │                         │
               └──▶ owner_approval ──────┘
                         │
               ┌─────────┴─────────┐
             (yes)                (no)
               ▼                   ▼
           operations           decline
```

---

## 📁 Folder Structure

```text
Day-8/
├── .env.example      # Environment variable template
├── requirements.txt  # Python dependencies
├── tools.py          # KPR Organics tools, pricing & persistent ChromaDB FAQ
├── agents.py         # Sales, Marketing, Owner Approval, Operations & Decline
├── team.py           # Supervisor StateGraph & routing logic
├── app.py            # Interactive CLI with logging & recursion_limit
├── task.py           # Entry point (invokes app.run())
├── test_team.py      # 5 automated sign-off tests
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

### 3. Run the AI Workforce CLI
```bash
python task.py
# or
python app.py
```

### 4. Run Automated Sign-Off Tests
```bash
python test_team.py
```
