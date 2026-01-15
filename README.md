# OrderOps AI

OrderOps AI is an autonomous customer support agent designed to handle order inquiries, including status checks and refund processing, for food delivery platforms. It leverages LLMs with tool calling, RAG (Retrieval-Augmented Generation) for policy checks, and safety guardrails.

## Features

-   **Autonomous Decision Making**: Uses LangGraph to orchestrate a stateful agent that reasons and acts.
-   **Tool Use**: Capable of querying order details (`get_order_details`) and issuing refunds (`issue_refund`).
-   **RAG Integration**: Retrieves support policies from Qdrant to inform decisions.
-   **Safety Guardrails**: Intercepts high-value refund requests (>500 THB) for human escalation.
-   **Verification Suite**: Includes an automated evaluation script (`src/evaluate.py`) to measure success rates.

## Setup

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd orderops-ai
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure Environment**:
    Create a `.env` file with your OpenAI API Key:
    ```
    OPENAI_API_KEY=sk-...
    QDRANT_URL=localhost
    QDRANT_PORT=6333
    ```

## Usage

### Run the Web UI
Start the Streamlit interface:
```bash
streamlit run app.py
```

### Run Evaluation
Run the automated test suite to verify agent performance:
```bash
python -m src.evaluate
```
