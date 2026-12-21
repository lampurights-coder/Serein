from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import os


@dataclass(frozen=True, slots=True)
class Policy:
    owner: str
    enabled: bool = False
    version: str = "shadow-v1"
    task: str = "all"
    damage_type: str | None = None
    authority: str = "shadow"
    approval_reference: str | None = None
    effective_time: str | None = None
    budget_usd: Decimal | None = None
    max_call_usd: Decimal | None = None

    @classmethod
    def configured(cls, owner):
        enabled = os.environ.get("SEREIN_REVIEW_EXTERNAL") == "1"
        budget = os.environ.get("SEREIN_REVIEW_BUDGET_USD")
        bound = os.environ.get("SEREIN_REVIEW_CALL_BOUND_USD")
        return cls(
            owner=owner,
            enabled=enabled,
            budget_usd=Decimal(budget) if budget else None,
            max_call_usd=Decimal(bound) if bound else None,
            approval_reference=os.environ.get("SEREIN_REVIEW_APPROVAL"),
            effective_time=datetime.now(timezone.utc).isoformat(),
        )

    def record_approval(self, *, task, damage_type, evidence, decision, owner, approval_reference):
        """Produce an offline promotion record without modifying the live policy."""
        if owner != self.owner or not approval_reference or decision != "eligible for owner approval":
            raise ValueError("A passing task result and explicit owner approval are required")
        if task not in {"damage", "confidence", "assign_part", "rename_part", "joint", "missing"}:
            raise ValueError("Unknown review task")
        if not isinstance(evidence, dict) or not evidence or (task == "damage" and not damage_type):
            raise ValueError("Evidence and a damage type are required for the selected task")
        return {
            "owner": owner,
            "task": task,
            "damage_type": damage_type,
            "evidence": evidence,
            "owner_approval": approval_reference,
            "authority": "shadow",
            "policy_version": self.version,
        }

    def may_dispatch(self, owner):
        return (
            self.enabled
            and self.authority == "shadow"
            and self.owner == owner
            and bool(self.approval_reference)
        )
