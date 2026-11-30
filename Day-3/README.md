# Day 3 — KPR Organics Customer Assistant with LangChain LCEL & Evaluation

## 📌 Overview

Day 3 refactors the KPR Organics assistant to use **LangChain Expression Language (LCEL)**, dynamic conversation memory via `MessagesPlaceholder`, and an **automated CSV regression testing harness**. It also introduces the architecture of LangChain's `create_agent`.

---

## 🏗️ What's Inside

### 1. LangChain Expression Language (LCEL)
* Replaces raw HTTP / OpenAI boilerplate with a composable pipeline:
  ```python
  chain = prompt | llm | StrOutputParser()
  ```
* **Java Analogy:** This is identical to Java Streams or Unix pipes:
  ```java
  Stream.of(input).map(prompt::format).map(llm::call).map(parser::parse)
  ```

### 2. Prompt Templates & `MessagesPlaceholder`
* `ChatPromptTemplate.from_messages(...)` standardizes structured message inputs.
* `MessagesPlaceholder("history")` injects conversation history dynamically into the prompt stream without manual string concatenation.

### 3. Automated CSV Regression Testing
* `run_tests("tests.csv")` reads test cases from a CSV file.
* Each test runs in an isolated thread (`history: []`) and verifies that required keywords (`must_include`) are present in the model's answer.

### 4. Sneak Peek: `create_agent`
* Previews LangChain's built-in agent runner `create_agent(model=llm, tools=[], system_prompt=SYSTEM)`.

---

## 📁 Folder Structure

```text
Day-3/
├── .env.example    # Environment variable template
├── .env            # Your Groq API key
├── tests.csv       # Automated evaluation test cases
├── task.py         # Complete Day 3 implementation
└── README.md       # Documentation & study notes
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
This will:
1. Run all 6 automated CSV test cases and report pass/fail status.
2. Run a smoke test with `create_agent`.
3. Open an interactive multi-turn chat session.

---

## 🌿 About KPR Organics
* **Products:** Coco-peat, Vermi-compost, Soil-mix
* **Bag Sizes & Pricing:** 20 kg = ₹100, 5 kg = ₹25 (same for all products)
* **Minimum Order:** 100 bags
* **Delivery:** Free across Hyderabad twin cities
* **Payment:** UPI or COD
* **Location:** Pragathi Nagar, KPHB, Hyderabad (beside DRK College, KPR Infra)
* **Owner:** K. Palla Reddy (+91 9849549595)
