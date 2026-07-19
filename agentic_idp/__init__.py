"""
Agentic Intelligent Document Processing (IDP) System
====================================================

LangGraph-based multi-agent system for cheque processing in banking.
Demonstrates: agent orchestration, tool integration, HITL, guardrails.

Architecture:
    ┌─────────────┐
    │  Router      │  → Routes document type
    └──────┬──────┘
           │
    ┌──────▼──────┐
    │  Extractor   │  → Extracts fields from cheque image
    └──────┬──────┘
           │
    ┌──────▼──────┐
    │  Validator   │  → Validates extracted data against schema
    └──────┬──────┘
           │
    ┌──────▼──────┐
    │  HITL Gate   │  → Human review if confidence < threshold
    └──────┬──────┘
           │
    ┌──────▼──────┐
    │  Upserter    │  → Writes to database/system
    └─────────────┘
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode


# =============================================================================
# State Definitions
# =============================================================================


class DocumentType(str, Enum):
    CHEQUE = "cheque"
    PAYMENT_SLIP = "payment_slip"
    UNKNOWN = "unknown"


class ProcessingStatus(str, Enum):
    PENDING = "pending"
    EXTRACTING = "extracting"
    VALIDATING = "validating"
    HITL_REQUIRED = "hitl_required"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ChequeData:
    """Structured cheque data after extraction."""

    micr_code: str = ""
    cheque_number: str = ""
    bank_code: str = ""
    branch_code: str = ""
    account_number: str = ""
    amount_words: str = ""
    amount_digits: float = 0.0
    date: str = ""
    payee_name: str = ""
    drawer_signature_present: bool = False
    confidence_score: float = 0.0
    raw_text: str = ""


@dataclass
class ExtractionResult:
    """Result from extraction agent."""

    data: ChequeData
    confidence: float
    warnings: list[str] = field(default_factory=list)
    needs_human_review: bool = False


class AgentState(TypedDict):
    """Main state for the LangGraph workflow."""

    document_type: DocumentType
    raw_input: str
    extraction_result: ExtractionResult | None
    validation_result: dict[str, Any]
    hitl_decision: str | None
    final_output: dict[str, Any]
    status: ProcessingStatus
    error: str | None
    retry_count: int
    max_retries: int


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class PipelineConfig:
    """Configuration for the IDP pipeline."""

    hitl_confidence_threshold: float = 0.85
    max_retries: int = 3
    enable_guardrails: bool = True
    log_level: str = "INFO"
    azure_endpoint: str = ""
    azure_key: str = ""


# =============================================================================
# Tools (MCP-style)
# =============================================================================


@tool
def extract_micr(text: str) -> dict[str, str]:
    """Extract MICR code from cheque text using pattern matching.

    MICR code format: ⑆routing⑆ ⑇account⑇ ⑈serial⑈
    """
    import re

    micr_pattern = r"[\⑆⑇⑈](\d{9})[\⑆⑇⑈]"
    matches = re.findall(micr_pattern, text)

    result = {"routing": "", "account": "", "serial": ""}
    if len(matches) >= 1:
        result["routing"] = matches[0]
    if len(matches) >= 2:
        result["account"] = matches[1]
    if len(matches) >= 3:
        result["serial"] = matches[2]

    return result


@tool
def extract_amount(text: str) -> dict[str, Any]:
    """Extract amount from cheque text (both words and digits)."""
    import re

    digit_pattern = r"\$?[\d,]+\.?\d*"
    digit_matches = re.findall(digit_pattern, text)

    amount_digits = 0.0
    if digit_matches:
        clean = digit_matches[-1].replace("$", "").replace(",", "")
        try:
            amount_digits = float(clean)
        except ValueError:
            pass

    return {
        "amount_digits": amount_digits,
        "raw_matches": digit_matches,
    }


@tool
def extract_date(text: str) -> str:
    """Extract date from cheque text."""
    import re

    date_patterns = [
        r"\d{2}/\d{2}/\d{4}",
        r"\d{2}-\d{2}-\d{4}",
        r"\w+ \d{1,2},? \d{4}",
    ]

    for pattern in date_patterns:
        match = re.search(pattern, text)
        if match:
            return match.group()

    return ""


@tool
def validate_cheque_data(data: str) -> dict[str, Any]:
    """Validate extracted cheque data against business rules."""
    import json

    try:
        cheque = json.loads(data)
    except json.JSONDecodeError:
        return {"valid": False, "errors": ["Invalid JSON format"]}

    errors = []

    if not cheque.get("account_number") or len(cheque["account_number"]) < 8:
        errors.append("Account number must be at least 8 digits")

    if cheque.get("amount_digits", 0) <= 0:
        errors.append("Amount must be positive")

    if not cheque.get("date"):
        errors.append("Date is required")

    if not cheque.get("payee_name"):
        errors.append("Payee name is required")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "confidence_penalty": len(errors) * 0.1,
    }


@tool
def hitl_review(data: str, confidence: float) -> str:
    """Request human-in-the-loop review for low-confidence extractions.

    In production, this would send to a review queue.
    Here we simulate the decision.
    """
    if confidence >= 0.9:
        return "approved"
    elif confidence >= 0.7:
        return "needs_minor_correction"
    else:
        return "needs_full_review"


# =============================================================================
# Agent Nodes
# =============================================================================


def router_node(state: AgentState) -> dict[str, Any]:
    """Route document to appropriate processing pipeline."""
    raw_input = state.get("raw_input", "")

    doc_type = DocumentType.UNKNOWN
    if "cheque" in raw_input.lower() or "check" in raw_input.lower():
        doc_type = DocumentType.CHEQUE
    elif "payment" in raw_input.lower() or "slip" in raw_input.lower():
        doc_type = DocumentType.PAYMENT_SLIP

    return {
        "document_type": doc_type,
        "status": ProcessingStatus.EXTRACTING if doc_type != DocumentType.UNKNOWN else ProcessingStatus.FAILED,
        "error": None if doc_type != DocumentType.UNKNOWN else "Unsupported document type",
    }


def extractor_node(state: AgentState) -> dict[str, Any]:
    """Extract structured data from document using tools."""
    raw_input = state.get("raw_input", "")

    micr = extract_micr.invoke(raw_input)
    amount = extract_amount.invoke(raw_input)
    date = extract_date.invoke(raw_input)

    cheque_data = ChequeData(
        micr_code=str(micr),
        cheque_number=micr.get("serial", ""),
        bank_code=micr.get("routing", ""),
        account_number=micr.get("account", ""),
        amount_digits=amount.get("amount_digits", 0.0),
        date=date,
        raw_text=raw_input,
    )

    confidence = 0.5
    warnings = []

    if micr.get("routing"):
        confidence += 0.15
    else:
        warnings.append("MICR routing number not found")

    if micr.get("account"):
        confidence += 0.15
    else:
        warnings.append("MICR account number not found")

    if amount.get("amount_digits", 0) > 0:
        confidence += 0.1
    else:
        warnings.append("Amount not extracted")

    if date:
        confidence += 0.1
    else:
        warnings.append("Date not found")

    needs_review = confidence < PipelineConfig().hitl_confidence_threshold

    result = ExtractionResult(
        data=cheque_data,
        confidence=min(confidence, 1.0),
        warnings=warnings,
        needs_human_review=needs_review,
    )

    return {
        "extraction_result": result,
        "status": ProcessingStatus.VALIDATING,
    }


def validator_node(state: AgentState) -> dict[str, Any]:
    """Validate extracted data against schema and business rules."""
    import json

    extraction = state.get("extraction_result")
    if not extraction:
        return {
            "validation_result": {"valid": False, "errors": ["No extraction result"]},
            "status": ProcessingStatus.FAILED,
        }

    data_dict = {
        "micr_code": extraction.data.micr_code,
        "cheque_number": extraction.data.cheque_number,
        "bank_code": extraction.data.bank_code,
        "account_number": extraction.data.account_number,
        "amount_digits": extraction.data.amount_digits,
        "date": extraction.data.date,
        "payee_name": extraction.data.payee_name,
    }

    validation = validate_cheque_data.invoke(json.dumps(data_dict))

    new_confidence = extraction.confidence - validation.get("confidence_penalty", 0)
    extraction.confidence = max(new_confidence, 0.0)

    if not validation["valid"]:
        extraction.warnings.extend(validation["errors"])

    needs_hitl = extraction.confidence < PipelineConfig().hitl_confidence_threshold

    return {
        "validation_result": validation,
        "extraction_result": extraction,
        "status": ProcessingStatus.HITL_REQUIRED if needs_hitl else ProcessingStatus.COMPLETED,
    }


def hitl_node(state: AgentState) -> dict[str, Any]:
    """Handle human-in-the-loop review decision."""
    extraction = state.get("extraction_result")
    if not extraction:
        return {"hitl_decision": "rejected", "status": ProcessingStatus.FAILED}

    if extraction.confidence >= 0.9:
        decision = "approved"
    elif extraction.confidence >= 0.7:
        decision = "needs_minor_correction"
    else:
        decision = "needs_full_review"

    return {
        "hitl_decision": decision,
        "status": ProcessingStatus.COMPLETED if decision == "approved" else ProcessingStatus.FAILED,
    }


def upserter_node(state: AgentState) -> dict[str, Any]:
    """Final output formatting (simulates DB write)."""
    extraction = state.get("extraction_result")
    if not extraction:
        return {"final_output": {}, "status": ProcessingStatus.FAILED}

    output = {
        "document_type": state.get("document_type", "").value,
        "cheque_data": {
            "micr_code": extraction.data.micr_code,
            "cheque_number": extraction.data.cheque_number,
            "bank_code": extraction.data.bank_code,
            "account_number": extraction.data.account_number,
            "amount": extraction.data.amount_digits,
            "date": extraction.data.date,
            "payee_name": extraction.data.payee_name,
        },
        "confidence": extraction.confidence,
        "warnings": extraction.warnings,
        "hitl_decision": state.get("hitl_decision"),
        "status": "processed",
    }

    return {"final_output": output, "status": ProcessingStatus.COMPLETED}


# =============================================================================
# Graph Construction
# =============================================================================


def build_idp_graph() -> StateGraph:
    """Build the LangGraph workflow for IDP processing."""
    workflow = StateGraph(AgentState)

    workflow.add_node("router", router_node)
    workflow.add_node("extractor", extractor_node)
    workflow.add_node("validator", validator_node)
    workflow.add_node("hitl_gate", hitl_node)
    workflow.add_node("upserter", upserter_node)

    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        lambda state: "extractor" if state["status"] == ProcessingStatus.EXTRACTING else END,
        {"extractor": "extractor", END: END},
    )

    workflow.add_edge("extractor", "validator")

    workflow.add_conditional_edges(
        "validator",
        lambda state: (
            "hitl_gate" if state["status"] == ProcessingStatus.HITL_REQUIRED else "upserter"
        ),
        {"hitl_gate": "hitl_gate", "upserter": "upserter"},
    )

    workflow.add_edge("hitl_gate", "upserter")
    workflow.add_edge("upserter", END)

    return workflow.compile()


# =============================================================================
# Main Pipeline
# =============================================================================


class ChequeProcessor:
    """Main entry point for cheque processing."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.graph = build_idp_graph()

    def process(self, document_text: str) -> dict[str, Any]:
        """Process a cheque document end-to-end."""
        initial_state: AgentState = {
            "document_type": DocumentType.UNKNOWN,
            "raw_input": document_text,
            "extraction_result": None,
            "validation_result": {},
            "hitl_decision": None,
            "final_output": {},
            "status": ProcessingStatus.PENDING,
            "error": None,
            "retry_count": 0,
            "max_retries": self.config.max_retries,
        }

        result = self.graph.invoke(initial_state)
        return result

    async def process_async(self, document_text: str) -> dict[str, Any]:
        """Async version for production use."""
        initial_state: AgentState = {
            "document_type": DocumentType.UNKNOWN,
            "raw_input": document_text,
            "extraction_result": None,
            "validation_result": {},
            "hitl_decision": None,
            "final_output": {},
            "status": ProcessingStatus.PENDING,
            "error": None,
            "retry_count": 0,
            "max_retries": self.config.max_retries,
        }

        result = await self.graph.ainvoke(initial_state)
        return result


# =============================================================================
# Guardrails
# =============================================================================


class InputGuardrail:
    """Validate inputs before processing."""

    MAX_INPUT_LENGTH = 10_000
    BLOCKED_PATTERNS = [
        r"<script>",
        r"javascript:",
        r"DROP TABLE",
        r"ignore\s+(previous|all|above)\s+instructions",
        r"you\s+are\s+now",
        r"system\s+prompt",
    ]

    def check(self, input_text: str) -> tuple[bool, str]:
        if len(input_text) > self.MAX_INPUT_LENGTH:
            return False, "Input too long"

        import re
        for pattern in self.BLOCKED_PATTERNS:
            if re.search(pattern, input_text, re.IGNORECASE):
                return False, f"Blocked pattern detected: {pattern}"

        return True, ""


class OutputGuardrail:
    """Validate outputs before returning."""

    SENSITIVE_FIELDS = ["account_number", "micr_code"]

    def check(self, output: dict[str, Any]) -> tuple[bool, str]:
        cheque_data = output.get("cheque_data", {})

        for field_name in self.SENSITIVE_FIELDS:
            value = cheque_data.get(field_name, "")
            if isinstance(value, str) and len(value) > 0:
                cheque_data[field_name] = self._mask(value)

        if output.get("confidence", 0) < 0.3:
            return False, "Confidence too low for output"

        return True, ""

    def _mask(self, value: str) -> str:
        if len(value) <= 4:
            return "*" * len(value)
        return value[:2] + "*" * (len(value) - 4) + value[-2:]
