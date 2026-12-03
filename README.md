# 24P31A1224 - DriveReady OPC 2026: Agentic AI Track

Repository tracking daily tasks, source code, and documentation for the **DriveReady OnePersonCompany (OPC 2026)** bootcamp program.

All tasks are unified under our custom enterprise domain: **KPR Organics** — a Hyderabad-based supplier of coco-peat, vermi-compost, and soil-mix for nurseries and plant stores.

---

## 📂 Repository Structure

```text
24P31A1224_DriveReady_OPC_2026/
├── Day-1/
│   ├── .env.example
│   ├── task.py
│   └── README.md
├── Day-2/
│   ├── .env.example
│   ├── task.py
│   ├── test_task.py
│   └── README.md
├── Day-3/
│   ├── .env.example
│   ├── tests.csv
│   ├── task.py
│   └── README.md
├── Day-4/
│   ├── .env.example
│   ├── tests.csv
│   ├── kpr_organics_orders.csv
│   ├── task.py
│   └── README.md
├── Day-5/
│   ├── .env.example
│   ├── tests.csv
│   ├── kpr_organics_orders.csv
│   ├── task.py
│   └── README.md
├── Day-6/
│   ├── .env.example
│   ├── tests.csv
│   ├── kpr_organics_orders.csv
│   ├── task.py
│   └── README.md
├── Day-7/
│   ├── .env.example
│   ├── requirements.txt
│   ├── tools.py
│   ├── graph.py
│   ├── app.py
│   ├── task.py
│   ├── test_graph.py
│   └── README.md
├── Day-8/
│   ├── .env.example
│   ├── requirements.txt
│   ├── tools.py
│   ├── agents.py
│   ├── team.py
│   ├── app.py
│   ├── task.py
│   ├── test_team.py
│   └── README.md
├── .gitignore
└── README.md
```

## 🗓️ Daily Tasks Summary

| Day | Project / Domain | Core Concepts | Files |
| :--- | :--- | :--- | :--- |
| **Day 1** | KPR Organics Customer Assistant | System Prompt Engineering (ROLE / FACTS / RULES / FORMAT), Groq API, Single-Turn Q&A, Multilingual Replies | [`Day-1/`](./Day-1/) |
| **Day 2** | KPR Organics Multi-Turn Bot | Few-Shot Intent Classification, Structured JSON Order Extraction, Pricing Tool, Sliding-Window Memory, Error Resilience | [`Day-2/`](./Day-2/) |
| **Day 3** | KPR Organics LCEL & Evaluation | LangChain Expression Language (`prompt \| llm \| parser`), `MessagesPlaceholder`, 15-Question CSV Test Harness, `create_agent` Preview | [`Day-3/`](./Day-3/) |
| **Day 4** | KPR Organics Tool-Calling Agent | `@tool` Decorators, Pydantic Schema Validation (`KPROrder`), Local CSV Order Logging, Google Sheets Fallback | [`Day-4/`](./Day-4/) |
| **Day 5** | KPR Organics Thread Memory & RAG | `InMemorySaver` Checkpointer (`thread_id`), ChromaDB Vector Store Knowledge Retrieval, 15-Question RAG Test Harness | [`Day-5/`](./Day-5/) |
| **Day 6** | KPR Organics LangGraph Workflow | `StateGraph`, Intent Router Node, Focused Specialist Agents (`faq_agent`, `order_agent`), 15-Question Router Evaluation | [`Day-6/`](./Day-6/) |
| **Day 7** | KPR Organics HITL Approval Graph | LangGraph `interrupt()` & `Command(resume=...)`, `InMemorySaver`, Pydantic `KPROrder`, Safe CSV Persistence | [`Day-7/`](./Day-7/) |
| **Day 8** | KPR Organics AI Workforce Team | Supervisor Routing, Sales + Marketing + Operations Workers, Persistent ChromaDB FAQ, `recursion_limit`, `team.log` | [`Day-8/`](./Day-8/) |

---

## 🌿 About KPR Organics (Business Truth)

* **Business Name:** KPR Organics
* **Owner:** K. Palla Reddy (`+91 9849549595`) — handles all complaints and bulk discounts
* **Location:** Pragathi Nagar, KPHB, Hyderabad (beside DRK College, KPR Infra)
* **Products:** Coco-peat, Vermi-compost, Soil-mix (all promote plant growth and root strength)
* **Bag Sizes & Pricing:** 20 kg @ ₹100 · 5 kg @ ₹25 (uniform across all three products)
* **Minimum Order:** 100 bags (e.g. 100 × 20kg = ₹10,000; 100 × 5kg = ₹2,500)
* **Delivery:** Free across Hyderabad twin cities (Secunderabad included); delivery dates/times coordinated with dispatch
* **Payment:** UPI and Cash on Delivery (COD)

---

## 🛠️ General Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/NandiVardhan2007/24P31A1224_DriveReady_OPC_2026.git
   cd 24P31A1224_DriveReady_OPC_2026
   ```

2. **Install required dependencies:**
   ```bash
   pip install openai langchain langchain-core langchain-groq langgraph chromadb pydantic python-dotenv
   ```

3. **Configure API Keys:**
   - In each day's directory (`Day-1/` through `Day-8/`), copy `.env.example` to `.env` and insert your Groq API key:
     ```env
     GROQ_API_KEY=your_groq_api_key_here
     ```

4. **Run any day:**
   ```bash
   cd Day-3   # or Day-4, Day-5, Day-6
   python task.py
   ```
