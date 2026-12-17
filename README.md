# Document Assistant Project

A multi-agent document assistant built with LangChain and LangGraph. It answers questions about, summarizes, and performs calculations on financial and healthcare documents (invoices, contracts, insurance claims), and keeps conversation context across turns.

## Setup

Prerequisites: Python 3.9+ and an OpenAI API key.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # add OPENAI_API_KEY to .env
python main.py
```


## Project Structure

```
project/
├── src/
│   ├── schemas.py      # Pydantic models for structured LLM output and session state
│   ├── retrieval.py    # In-memory document store and retrieval (keyword, type, amount)
│   ├── tools.py        # LangChain tools: calculator, document search/reader/statistics
│   ├── prompts.py      # Intent classification and per-agent system prompts
│   ├── agent.py        # LangGraph state, nodes and workflow
│   └── assistant.py    # Session management and workflow invocation
├── logs/               # Tool-call logs, one file per session (generated at runtime)
├── sessions/           # Session histories, one JSON file per session (generated at runtime)
├── docs/               # Architecture diagram
└── main.py             # Interactive CLI entry point
└── requirements.txt    # Additional dependencies
```

## Architecture

![LangGraph agent architecture](./docs/langgraph_agent_architecture.png)

```
classify_intent --> [qa_agent | summarization_agent | calculation_agent] --> update_memory --> END
```

### 1. Intent classification and routing

`classify_intent` is the entry node. It sends the user input and the conversation history to the LLM with `with_structured_output(UserIntent)`, so the result is a validated object rather than free text. `intent_type` is restricted to `qa`, `summarization`, `calculation` or `unknown`, and `confidence` is bounded to 0–1.

The node sets `next_step` to the matching agent node. `unknown` falls back to `qa_agent`, the most general agent. A conditional edge (`should_continue`) reads `next_step` and routes to that node.

Routing by intent keeps each agent's prompt focused on one job: a dedicated system prompt and a dedicated response schema per task type, instead of one prompt that has to handle everything.

### 2. Specialist agents

All three agents follow the same pattern:

1. Build messages from the agent's chat prompt template (system prompt + chat history + user input).
2. Run a ReAct agent (`create_react_agent`) with the tools and a task-specific `response_format`.
3. Return the new messages, the tools used, the structured response, and `next_step = "update_memory"`.

| Agent | System prompt | Response schema |
|---|---|---|
| `qa_agent` | `QA_SYSTEM_PROMPT` – search before answering, cite document IDs | `AnswerResponse` |
| `summarization_agent` | `SUMMARIZATION_SYSTEM_PROMPT` – read documents, structured summary | `SummarizationResponse` |
| `calculation_agent` | `CALCULATION_SYSTEM_PROMPT` – read the document, build the expression, use the calculator for every calculation | `CalculationResponse` |

### 3. Tools

- `document_search` – keyword, type and amount-based search (over / under / between / approximate).
- `document_reader` – full content of a document by ID.
- `document_statistics` – collection-level counts and amount totals.
- `calculator` – evaluates an expression only after validating that it contains nothing but digits, whitespace, `+ - * /` and parentheses, so no names or function calls can reach `eval()`. Errors (invalid input, division by zero) are returned as strings instead of raising.

Every tool call is logged by `ToolLogger`. The logger is bound to the session ID in `start_session`, so each session writes to its own file: `logs/session_ab03f342-5f31-44c5-ab63-9286b39d335f.json`.

### 4. State and memory

`AgentState` uses two reducers:

- `messages: Annotated[List[BaseMessage], add_messages]` – new messages are merged into the history instead of replacing it.
- `actions_taken: Annotated[List[str], operator.add]` – each node appends its name, giving a trace of the nodes that ran.

The workflow is compiled with an `InMemorySaver` checkpointer. Each call to `process_message` passes `thread_id = session_id` in `config["configurable"]`, so LangGraph restores the previous state of that session before running. The LLM and tools are also passed via `configurable`, so the nodes do not depend on globals.

`update_memory` runs after every agent. It asks the LLM, with `UpdateMemoryResponse` as the schema, for a conversation summary and the document IDs relevant to the last message, and stores them in `conversation_summary` and `active_documents`. Follow-up questions such as "what is its total?" can then be resolved against the documents discussed earlier.

Session metadata and per-turn state are also written to `sessions/ab03f342-5f31-44c5-ab63-9286b39d335f.json`, so a session can be resumed with `start_session(user_id, session_id)`.

### 5. Structured output

Pydantic models in `schemas.py` define every LLM output:

- `UserIntent` – `intent_type` (Literal of the four categories), `confidence` (0–1), `reasoning`.
- `AnswerResponse` – `question`, `answer`, `sources` (defaults to an empty list), `confidence` (0–1), `timestamp` (auto-generated).
- `SummarizationResponse`, `CalculationResponse`, `UpdateMemoryResponse` – task-specific fields.

Values outside these constraints (for example `confidence=1.5` or an unknown intent label) raise a `ValidationError` instead of passing through silently.

## Example Conversations

The examples below are taken from a session run with `python main.py`. The full tool-call log and session history are in `logs/session_ab03f342-5f31-44c5-ab63-9286b39d335f.json` and `sessions/ab03f342-5f31-44c5-ab63-9286b39d335f.json`.

### Q&A with citations

```
Enter Message: Find documents with amounts over $50,000

Processing...

🤖 Assistant: I found one document with an amount over $50,000:

- **Document ID:** INV-002
- **Title:** Invoice #12346
- **Type:** Invoice
- **Amount:** $69,300.00
- **Date:** 2024-02-20
- **Client:** TechStart Inc.

If you need more details from this document, please let me know!

INTENT: qa

TOOLS USED: document_search

CONVERSATION SUMMARY: The user requested documents with amounts over $50,000. One document was found: Invoice #12346 (Document ID: INV-002) with an amount of $69,300.00, dated February 20, 2024, for the client TechStart Inc.
```

### Summarization

```
Enter Message: Summarize all contracts

Processing...

🤖 Assistant: Here is a summary of the contract document:

- **Document ID:** CON-001
- **Title:** Service Agreement
- **Type:** Contract
- **Total Amount:** $180,000.00
- **Date of Agreement:** January 1, 2024
- **Parties Involved:**
  - **Provider:** DocDacity Solutions Inc.
  - **Client:** Healthcare Partners LLC
- **Services Provided:**
  1. Document Processing Platform Access
  2. 24/7 Technical Support
  3. Monthly Data Analytics Reports
  4. Compliance Monitoring
- **Duration:** 12 months
- **Monthly Fee:** $15,000
- **Termination Clause:** Either party may terminate the agreement with 60 days written notice.

This contract outlines the services and terms agreed upon between the provider and the client for a year-long engagement. If you need further details, feel free to ask!

INTENT: summarization

TOOLS USED: document_search, document_search, document_reader

CONVERSATION SUMMARY: The conversation involved searching for documents with amounts over $50,000 and summarizing contracts. One invoice (ID: INV-002) was found with an amount of $69,300.00, dated February 20, 2024, for TechStart Inc. Additionally, a service agreement contract (ID: CON-001) was summarized, detailing a $180,000 agreement between DocDacity Solutions Inc. and Healthcare Partners LLC, effective January 1, 2024, for services including document processing and technical support over 12 months.
```

### Calculation

```
Enter Message: What's the total amount in invoice INV-001?

Processing...

🤖 Assistant: The total amount in Invoice INV-001 is $22,000. This includes a subtotal of $20,000 and a tax of $2,000.

INTENT: calculation

TOOLS USED: document_search, document_search, document_reader, document_reader

CONVERSATION SUMMARY: The conversation involved searching for documents with amounts over $50,000, resulting in the identification of Invoice #12346 (Document ID: INV-002) with an amount of $69,300. Additionally, a summary of a contract (Document ID: CON-001) was provided, detailing a service agreement between DocDacity Solutions Inc. and Healthcare Partners LLC, valued at $180,000. Lastly, the total amount for Invoice #12345 (Document ID: INV-001) was calculated to be $22,000, including a subtotal of $20,000 and tax of $2,000.
```

### Multi-turn follow-up (memory)

```
Enter Message: Summarize the insurance claim

Processing...

🤖 Assistant: Here is a summary of the insurance claim document:

- **Document ID:** CLM-001
- **Title:** Insurance Claim #78901
- **Type:** Claim
- **Total Claim Amount:** $2,450.00
- **Date of Incident:** February 10, 2024
- **Policy Number:** POL-456789
- **Claimant:** John Doe
- **Type of Claim:** Medical Expense Reimbursement
- **Expenses:**
  - Hospital Visit: $1,200
  - Diagnostic Tests: $800
  - Medication: $150
  - Follow-up Consultation: $300
- **Status:** Under Review

This document details a medical expense reimbursement claim filed by John Doe, currently under review. If you need more information, please let me know!

INTENT: summarization

TOOLS USED: document_search, document_search, document_reader, document_reader, document_search, document_reader

CONVERSATION SUMMARY: The conversation involved searching for documents with amounts over $50,000, summarizing contracts, calculating the total amount in an invoice, and summarizing an insurance claim. Key documents referenced include an invoice (ID: INV-002) with an amount of $69,300, a service agreement contract (ID: CON-001) valued at $180,000, an invoice (ID: INV-001) totaling $22,000, and an insurance claim (ID: CLM-001) for $2,450. Important findings include the details of the service agreement and the breakdown of the insurance claim expenses. All questions were resolved with no outstanding issues.

Enter Message: What is the sum of its expenses?

Processing...

🤖 Assistant: The sum of the expenses listed in the insurance claim is $2,450.

INTENT: calculation

TOOLS USED: document_search, document_search, document_reader, document_reader, document_search, document_reader, calculator

CONVERSATION SUMMARY: The user requested information about documents with amounts over $50,000, and one invoice (ID: INV-002) was found with an amount of $69,300. The user also asked for a summary of all contracts, and one service agreement (ID: CON-001) was summarized, detailing a total contract value of $180,000 between DocDacity Solutions Inc. and Healthcare Partners LLC. Additionally, the user inquired about the total amount in invoice INV-001, which was found to be $22,000. Lastly, an insurance claim (ID: CLM-001) was summarized, showing a total claim amount of $2,450 for medical expenses incurred by John Doe, currently under review. The sum of the expenses in this claim was confirmed to be $2,450.
```