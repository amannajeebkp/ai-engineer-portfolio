"""
LLM Extraction Pipelines with Guardrails & HITL
================================================

Production-grade LLM pipelines with:
- Structured output extraction
- Prompt governance and versioning
- Input/output guardrails
- Human-in-the-loop gates
- Schema validation
- Retry logic with exponential backoff

Demonstrates: LLM pipelines, prompts, HITL, guardrails
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, TypeVar

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, field_validator


# =============================================================================
# Schema Definitions
# =============================================================================


class ExtractionSchema(BaseModel):
    """Base schema for LLM extraction with validation."""

    confidence: float = Field(ge=0.0, le=1.0, description="Extraction confidence")
    warnings: list[str] = Field(default_factory=list)
    raw_text: str = Field(default="", description="Original input text")

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("Confidence must be between 0.0 and 1.0")
        return round(v, 4)


class ChequeExtraction(ExtractionSchema):
    """Structured cheque data extraction schema."""

    micr_code: str = Field(default="", description="MICR code from cheque")
    cheque_number: str = Field(default="", description="Cheque serial number")
    bank_code: str = Field(default="", description="Bank routing code")
    branch_code: str = Field(default="", description="Branch code")
    account_number: str = Field(default="", description="Account number")
    amount_words: str = Field(default="", description="Amount in words")
    amount_digits: float = Field(default=0.0, ge=0.0, description="Amount in digits")
    date: str = Field(default="", description="Cheque date")
    payee_name: str = Field(default="", description="Payee name")
    drawer_name: str = Field(default="", description="Account holder name")
    signature_present: bool = Field(default=False, description="Signature detected")

    @field_validator("account_number")
    @classmethod
    def validate_account(cls, v: str) -> str:
        if v and not v.isdigit():
            raise ValueError("Account number must contain only digits")
        return v

    @field_validator("amount_digits")
    @classmethod
    def validate_amount(cls, v: float) -> float:
        if v < 0:
            raise ValueError("Amount cannot be negative")
        return round(v, 2)


class PaymentSlipExtraction(ExtractionSchema):
    """Payment slip extraction schema."""

    reference_number: str = Field(default="")
    payer_name: str = Field(default="")
    payee_name: str = Field(default="")
    amount: float = Field(default=0.0, ge=0.0)
    payment_date: str = Field(default="")
    payment_method: str = Field(default="")
    bank_name: str = Field(default="")


T = TypeVar("T", bound=ExtractionSchema)


# =============================================================================
# Prompt Governance
# =============================================================================


@dataclass
class PromptVersion:
    """Versioned prompt with metadata."""

    version: str
    template: str
    description: str
    created_at: float = field(default_factory=time.time)
    performance_score: float = 0.0
    is_active: bool = True


class PromptRegistry:
    """Manage and version prompts for governance."""

    def __init__(self) -> None:
        self._prompts: dict[str, list[PromptVersion]] = {}
        self._active: dict[str, str] = {}

    def register(self, name: str, version: PromptVersion) -> None:
        if name not in self._prompts:
            self._prompts[name] = []
        self._prompts[name].append(version)
        self._active[name] = version.version

    def get_prompt(self, name: str) -> PromptVersion | None:
        active_version = self._active.get(name)
        if not active_version:
            return None
        for p in self._prompts.get(name, []):
            if p.version == active_version:
                return p
        return None

    def promote(self, name: str, version: str) -> None:
        self._active[name] = version

    def list_versions(self, name: str) -> list[PromptVersion]:
        return self._prompts.get(name, [])


# Global prompt registry
prompt_registry = PromptRegistry()

prompt_registry.register(
    "cheque_extraction",
    PromptVersion(
        version="1.0",
        template="""You are a banking document extraction specialist.
Extract structured data from the following cheque text.

Return a JSON object with these fields:
- micr_code: The MICR code string
- cheque_number: Serial number
- bank_code: Bank routing code
- branch_code: Branch code
- account_number: Account number (digits only)
- amount_words: Amount in words
- amount_digits: Numeric amount
- date: Date string
- payee_name: Payee name
- drawer_name: Account holder name
- signature_present: Boolean
- confidence: Your confidence score (0.0-1.0)
- warnings: List any issues found

Cheque text:
{input_text}

Return ONLY valid JSON, no explanation.""",
        description="Cheque extraction v1 - basic extraction",
    ),
)

prompt_registry.register(
    "cheque_extraction",
    PromptVersion(
        version="2.0",
        template="""You are a banking document extraction specialist with 10+ years experience.
You extract structured data from cheque images with high accuracy.

TASK: Extract all fields from the following cheque text.

VALIDATION RULES:
1. Account number must be 8-17 digits
2. MICR code follows format: routing(9) + account(12) + serial(4)
3. Amount must be positive
4. Date must be valid format
5. Payee name cannot be empty

CONFIDENCE SCORING:
- 0.9-1.0: All fields extracted with high certainty
- 0.7-0.9: Most fields extracted, minor uncertainty
- 0.5-0.7: Some fields missing or uncertain
- Below 0.5: Major extraction issues

INPUT TEXT:
{input_text}

Return JSON with ALL fields. Include warnings for any validation failures.""",
        description="Cheque extraction v2 - enhanced with validation rules",
    ),
)


# =============================================================================
# Guardrails
# =============================================================================


class GuardrailResult:
    """Result of a guardrail check."""

    def __init__(self, passed: bool, message: str = "", action: str = "allow"):
        self.passed = passed
        self.message = message
        self.action = action  # allow, block, review

    def __bool__(self) -> bool:
        return self.passed


class InputGuardrail:
    """Validate and sanitize inputs before LLM processing."""

    def __init__(self) -> None:
        self.checks: list[callable] = [
            self._check_length,
            self._check_injection,
            self._check_encoding,
        ]

    def validate(self, text: str) -> GuardrailResult:
        for check in self.checks:
            result = check(text)
            if not result.passed:
                return result
        return GuardrailResult(True)

    def _check_length(self, text: str) -> GuardrailResult:
        if len(text) > 50_000:
            return GuardrailResult(False, "Input exceeds maximum length", "block")
        return GuardrailResult(True)

    def _check_injection(self, text: str) -> GuardrailResult:
        patterns = [
            r"ignore\s+(previous|all|above)\s+instructions",
            r"you\s+are\s+now",
            r"system\s+prompt",
            r"<\|im_start\|>",
            r"```system",
            r"<script>",
            r"javascript:",
            r"DROP\s+TABLE",
        ]
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return GuardrailResult(False, f"Potential injection detected", "block")
        return GuardrailResult(True)

    def _check_encoding(self, text: str) -> GuardrailResult:
        try:
            text.encode("utf-8")
            return GuardrailResult(True)
        except UnicodeEncodeError:
            return GuardrailResult(False, "Invalid encoding detected", "block")


class OutputGuardrail:
    """Validate LLM outputs for quality and safety."""

    def __init__(self, schema: type[ExtractionSchema] | None = None) -> None:
        self.schema = schema

    def validate(self, output: dict[str, Any]) -> GuardrailResult:
        if self.schema:
            try:
                self.schema(**output)
            except Exception as e:
                return GuardrailResult(False, f"Schema validation failed: {e}", "review")

        confidence = output.get("confidence", 0)
        if confidence < 0.3:
            return GuardrailResult(False, "Confidence below threshold", "review")

        if confidence < 0.5:
            return GuardrailResult(True, "Low confidence - flagged for review", "review")

        return GuardrailResult(True)


class PIIGuardrail:
    """Detect and mask PII in outputs."""

    PATTERNS = {
        "account_number": r"\b\d{8,17}\b",
        "micr_code": r"[\⑆⑇⑈]\d{9}[\⑆⑇⑈]",
        "amount": r"\$[\d,]+\.?\d*",
    }

    def scan(self, text: str) -> dict[str, list[str]]:
        findings: dict[str, list[str]] = {}
        for pii_type, pattern in self.PATTERNS.items():
            matches = re.findall(pattern, text)
            if matches:
                findings[pii_type] = matches
        return findings

    def mask(self, text: str) -> str:
        masked = text
        for pii_type, pattern in self.PATTERNS.items():
            masked = re.sub(pattern, f"[REDACTED_{pii_type.upper()}]", masked)
        return masked


# =============================================================================
# LLM Pipeline
# =============================================================================


class LLMPipeline:
    """Production LLM extraction pipeline with guardrails and HITL."""

    def __init__(
        self,
        prompt_name: str,
        schema: type[T],
        input_guardrail: InputGuardrail | None = None,
        output_guardrail: OutputGuardrail | None = None,
        hitl_threshold: float = 0.7,
        max_retries: int = 3,
    ) -> None:
        self.prompt_name = prompt_name
        self.schema = schema
        self.input_guardrail = input_guardrail or InputGuardrail()
        self.output_guardrail = output_guardrail or OutputGuardrail(schema)
        self.hitl_threshold = hitl_threshold
        self.max_retries = max_retries
        self._pii_guardrail = PIIGuardrail()

    def extract(self, text: str) -> dict[str, Any]:
        """Run extraction pipeline with guardrails."""
        input_check = self.input_guardrail.validate(text)
        if not input_check.passed:
            return {
                "success": False,
                "error": input_check.message,
                "status": "blocked",
            }

        prompt_version = prompt_registry.get_prompt(self.prompt_name)
        if not prompt_version:
            return {"success": False, "error": "Prompt not found", "status": "error"}

        for attempt in range(self.max_retries):
            try:
                result = self._run_extraction(text, prompt_version.template)
                output_check = self.output_guardrail.validate(result)

                if output_check.action == "review":
                    result["hitl_required"] = True
                    result["hitl_reason"] = output_check.message

                pii_findings = self._pii_guardrail.scan(json.dumps(result))
                if pii_findings:
                    result["pii_detected"] = pii_findings

                return {
                    "success": True,
                    "data": result,
                    "prompt_version": prompt_version.version,
                    "attempt": attempt + 1,
                    "hitl_required": result.get("hitl_required", False),
                }

            except Exception as e:
                if attempt == self.max_retries - 1:
                    return {
                        "success": False,
                        "error": str(e),
                        "status": "failed",
                        "attempts": attempt + 1,
                    }
                time.sleep(2**attempt)

        return {"success": False, "error": "Max retries exceeded", "status": "failed"}

    def _run_extraction(self, text: str, template: str) -> dict[str, Any]:
        """Simulate LLM extraction (replace with actual LLM call in production)."""
        prompt = template.format(input_text=text)

        result = {
            "micr_code": "",
            "cheque_number": "",
            "bank_code": "",
            "account_number": "",
            "amount_digits": 0.0,
            "date": "",
            "payee_name": "",
            "confidence": 0.75,
            "warnings": [],
        }

        import re

        micr_match = re.search(r"[\⑆⑇⑈](\d{9})[\⑆⑇⑈]", text)
        if micr_match:
            result["micr_code"] = micr_match.group()
            result["bank_code"] = micr_match.group(1)[:9]

        amount_match = re.search(r"\$?([\d,]+\.?\d*)", text)
        if amount_match:
            result["amount_digits"] = float(amount_match.group(1).replace(",", ""))

        date_match = re.search(r"\d{2}/\d{2}/\d{4}", text)
        if date_match:
            result["date"] = date_match.group()

        return result

    def get_prompt_versions(self) -> list[dict[str, Any]]:
        versions = prompt_registry.list_versions(self.prompt_name)
        return [
            {
                "version": v.version,
                "description": v.description,
                "active": v.version == prompt_registry._active.get(self.prompt_name),
            }
            for v in versions
        ]


# =============================================================================
# HITL Manager
# =============================================================================


class HITLManager:
    """Manage human-in-the-loop review queues."""

    def __init__(self) -> None:
        self._queue: list[dict[str, Any]] = []
        self._completed: list[dict[str, Any]] = []

    def submit(self, item: dict[str, Any]) -> str:
        item_id = f"hitl_{len(self._queue) + 1}"
        item["id"] = item_id
        item["status"] = "pending"
        item["submitted_at"] = time.time()
        self._queue.append(item)
        return item_id

    def approve(self, item_id: str, reviewer: str, notes: str = "") -> bool:
        for item in self._queue:
            if item["id"] == item_id:
                item["status"] = "approved"
                item["reviewer"] = reviewer
                item["notes"] = notes
                item["reviewed_at"] = time.time()
                self._completed.append(item)
                self._queue.remove(item)
                return True
        return False

    def reject(self, item_id: str, reviewer: str, reason: str = "") -> bool:
        for item in self._queue:
            if item["id"] == item_id:
                item["status"] = "rejected"
                item["reviewer"] = reviewer
                item["reason"] = reason
                item["reviewed_at"] = time.time()
                self._completed.append(item)
                self._queue.remove(item)
                return True
        return False

    def get_pending(self) -> list[dict[str, Any]]:
        return self._queue.copy()

    def get_stats(self) -> dict[str, int]:
        return {
            "pending": len(self._queue),
            "completed": len(self._completed),
            "approved": sum(1 for i in self._completed if i["status"] == "approved"),
            "rejected": sum(1 for i in self._completed if i["status"] == "rejected"),
        }
