# AI Engineer Portfolio

**Author:** Aman Najeeb Koori Parambil  
**Email:** amannajeebkp@gmail.com  
**Location:** Dubai, UAE

Production-focused AI systems for banking use cases. Built with LangGraph, Azure AI, and enterprise-grade guardrails.

## Projects

### 1. Agentic IDP System (Intelligent Document Processing)

LangGraph-based multi-agent system for cheque processing in banking.

**Architecture:**
```
Router → Extractor → Validator → HITL Gate → Upserter
```

**Features:**
- Multi-agent workflow orchestration with LangGraph
- MICR code extraction and validation
- Schema-validated cheque data extraction
- Human-in-the-loop confidence gating
- Input/output guardrails (injection detection, PII masking)
- Retry logic with exponential backoff

**Tech Stack:** LangGraph, LangChain, Python, Pydantic

### 2. LLM Extraction Pipelines

Production-grade LLM pipelines with structured output and governance.

**Features:**
- Structured extraction with Pydantic schemas
- Prompt versioning and governance
- Input guardrails (injection, length, encoding)
- Output guardrails (schema validation, confidence thresholds)
- PII detection and masking
- Human-in-the-loop review queues

**Tech Stack:** LangChain, Pydantic, Python

### 3. RAG System with Azure AI

Retrieval-Augmented Generation system demonstrating Azure AI integration.

**Features:**
- Document chunking (recursive, semantic, fixed-size)
- Vector embedding and similarity search
- Azure AI Search integration
- Hybrid search (semantic + keyword)
- Citation tracking
- Confidence scoring

**Tech Stack:** Azure AI Search, NumPy, Python

### 4. AI Evaluation Framework

Comprehensive model evaluation with production monitoring.

**Features:**
- Classification metrics (F1, precision, recall, accuracy)
- Calibration analysis (ECE, MCE, reliability diagrams)
- Regression testing for CI/CD
- Production monitoring with alerts
- Per-class reporting

**Tech Stack:** NumPy, scikit-learn, Python

## Skills Demonstrated

| Requirement | Implementation |
|-------------|----------------|
| Agentic AI Systems | LangGraph multi-agent workflow |
| LLM Pipelines | Structured extraction with governance |
| HITL Mechanisms | Confidence-based review gates |
| AI Safety Guardrails | Input/output/PII guardrails |
| Prompt Engineering | Versioned prompt registry |
| Azure AI Services | Azure AI Search integration |
| Schema Validation | Pydantic models with field validation |
| Debugging Non-deterministic Systems | Logging, retry logic, error handling |
| Banking Domain | Cheque processing, IDP use case |

## Installation

```bash
git clone https://github.com/aman-najeeb/ai-engineer-portfolio.git
cd ai-engineer-portfolio
pip install -e .
```

## Usage

```python
from agentic_idp import ChequeProcessor

processor = ChequeProcessor()
result = processor.process("Cheque for $1,234.56 pay to John Doe")
print(result["final_output"])
```

## Testing

```bash
pytest tests/ -v
```

## Project Structure

```
ai-engineer-portfolio/
├── agentic_idp/          # LangGraph-based cheque processing
│   └── __init__.py
├── llm_pipelines/        # LLM extraction with guardrails
│   └── __init__.py
├── rag_system/           # RAG with Azure AI
│   └── __init__.py
├── evaluation_framework/ # Model evaluation metrics
│   └── __init__.py
├── tests/                # Test suite
├── docs/                 # Documentation
├── pyproject.toml        # Project config
└── README.md
```

## License

MIT
