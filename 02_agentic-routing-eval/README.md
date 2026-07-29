# Agentic Routing Evaluation: A CCCD Case Study

This project demonstrates an iterative approach to building and evaluating an LLM-based customer service router. It follows the **Continuous Calibration Continuous Development (CCCD)** framework, moving from a baseline prompt to a few-shot optimized system using local models and open-source observability tools.

## 🎯 Project Goal

To design, build, and systematically evaluate a "Router Agent" that categorizes customer inquiries into specific departments (Billing, Tech Support, Returns, etc.) with high accuracy, while maintaining low latency on consumer hardware.

## 🛠️ Tech Stack

- **Language:** Python (Type-hinted, Modular)
- **LLM Runtime:** Ollama (`deepseek-r1:1.5b`)
- **Client SDK:** OpenAI Python Library (configured for local endpoints)
- **Observability & Eval:** Arize Phoenix (OpenTelemetry-based tracing)
- **Environment:** VS Code + `uv` (for fast dependency management)

## 📂 Project Structure

```text
agentic-routing-eval/
├── .env                  # Environment variables (API keys, ports)
├── pyproject.toml        # Dependency management via uv
├── v1_action_autonomy.ipynb  # Router Agent development & evaluation
├── v2_planning_autonomy.ipynb # Planning Agent (Agentic workflows)
├── data/                 # Test datasets (30+ ground-truth cases)
└── assets/               # Course resources and diagrams
```

## 🚀 Key Engineering Concepts Demonstrated

### 1. Local-First AI Engineering

Migrated cloud-dependent tutorials to a fully local setup using **Ollama**. This involved handling custom base URLs, managing model context limits, and implementing robust JSON parsing for reasoning models (handling `<think>` tags).

### 2. Systematic Evaluation (CCCD)

Instead of relying on manual "spot checks," this project implements a rigorous evaluation pipeline:

- **Ground Truth Dataset:** 30 labeled test cases covering edge cases and ambiguous intents.
- **Automated Metrics:** Calculation of overall accuracy and per-department performance.
- **Observability:** Integration with **Arize Phoenix** to visualize traces, latency, and error patterns in real-time.

### 3. Iterative Prompt Calibration

The project documents three distinct stages of prompt engineering:

- **Prompt 1 (Baseline):** Minimal instructions. (Accuracy: ~26%)
- **Prompt 2 (Definitions):** Added detailed department descriptions. (Accuracy: ~33%)
- **Prompt 3 (Few-Shot):** Added concrete examples of correct routing. (Accuracy: ~47%)

### 4. Production-Grade Practices

- **Structured Outputs:** Use of Pydantic-style dataclasses and Enums for type safety.
- **Error Handling:** Robust fallbacks for JSON parsing failures and API timeouts.
- **Instrumentation:** Custom OpenTelemetry spans to track test IDs and expected vs. predicted outcomes.

## 📊 Evaluation Results Summary

| Metric                | Prompt 1 (Baseline) | Prompt 2 (Definitions) | Prompt 3 (Few-Shot) |
| :-------------------- | :-----------------: | :--------------------: | :-----------------: |
| **Overall Accuracy**  |        26.7%        |         33.3%          |      **46.7%**      |
| **Tech Support Acc.** |        33.3%        |         50.0%          |     **100.0%**      |
| **Billing Acc.**      |        0.0%         |         50.0%          |        0.0%         |
| **Avg. Latency**      |  High (Local 1.5B)  |          High          |        High         |

## 🔧 Setup & Installation

1.  **Install Dependencies:**
    ```bash
    uv sync
    ```
2.  **Start Ollama:**
    Ensure `deepseek-r1:1.5b` is pulled: `ollama pull deepseek-r1:1.5b`
3.  **Run Notebooks:**
    Open `v1_action_autonomy.ipynb` in VS Code and execute cells sequentially.
4.  **View Traces:**
    Click the link provided by Arize Phoenix (usually `http://localhost:6006`) to see the evaluation dashboard.

## 💡 Lessons Learned

- **Small Models need Examples:** A 1.5B parameter model struggles with abstract definitions but excels at pattern matching when provided with few-shot examples.
- **Observability is Key:** Without Phoenix traces, identifying _why_ the model confused "Billing" with "Tech Support" would have been nearly impossible.
- **Tradeoffs:** Increasing prompt complexity (Few-Shot) improved accuracy but increased token usage and latency, a critical consideration for production deployment.
