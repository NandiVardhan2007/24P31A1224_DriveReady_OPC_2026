# Day 5 — KPR Organics AI Agent with Thread Memory & ChromaDB RAG

## 📌 Overview

Day 5 introduces **Semantic Memory (RAG)** and **Thread-Level Conversation Memory**. Instead of cramming all background business manuals into the system prompt or losing context between messages, the agent retrieves grounded facts from a **ChromaDB vector database** and maintains conversational state across turns using LangGraph's `InMemorySaver` checkpointer with `thread_id`.

---

## 🏗️ What's Inside

### 1. Three Layers of Agent Memory
1. **Short-Term Memory:** Transient context within the active turn.
2. **Thread Memory (`InMemorySaver`):** Preserves multi-turn state per session identified by `thread_id` (e.g. `{"configurable": {"thread_id": "customer-101"}}`).
3. **Semantic Memory (RAG):** Fast vector retrieval over store facts, policies, locations, and FAQs via ChromaDB.

### 2. Retrieval-Augmented Generation (RAG) Architecture
* Embeds KPR Organics policies, location facts, and product knowledge from `Agent/DETAILS.md`.
* The `search_kpr_faq` tool performs nearest-neighbor vector search in ChromaDB.
* Grounded facts are returned to the agent loop to eliminate hallucination.

### 3. Integrated Pricing and Order Tools
* Reuses `get_pricing_quote` and `log_kpr_order` from Day 4.
* Orders are validated and logged to `kpr_organics_orders.csv`.

---

## 📁 Folder Structure

```text
Day-5/
├── .env.example              # Environment variable template
├── .env                      # Your Groq API key
├── tests.csv                 # Automated evaluation test cases
├── kpr_organics_orders.csv   # Auto-created order log
├── task.py                   # Complete Day 5 implementation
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
This runs automated tests on 5 core queries using isolated threads, and then launches the stateful session.
Try:
* *"Where is KPR Organics located?"* (Agent triggers `search_kpr_faq`)
* *"My name is Suresh. What are your products?"* (Agent answers)
* *"What is my name?"* (Agent recalls "Suresh" using `InMemorySaver` thread memory!)
