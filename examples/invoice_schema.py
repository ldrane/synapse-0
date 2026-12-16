import math
from typing import ClassVar

from pydantic import BaseModel, Field, model_validator


class Output(BaseModel):
    units: int = Field(gt=0)
    unit_price: float = Field(gt=0)
    discount_pct: float = Field(ge=0, le=100)
    tax_pct: float = Field(ge=0, le=100)
    total_net: float = Field(gt=0)
    urgent: bool

    # Derived fields: computed by the SYSTEM from the extracted semantics,
    # never trusted to the oracle LLM (extraction is pure; math is ours).
    DERIVED_FIELDS: ClassVar[tuple] = ("total_net",)

    @classmethod
    def derive(cls, data: dict) -> dict:
        """System-side derivation for oracle answers: recompute derived fields
        deterministically when all base fields are present. Applied by
        shadow_audit and the fallback path before schema validation."""
        bases = ("units", "unit_price", "discount_pct", "tax_pct")
        if all(k in data for k in bases):
            data["total_net"] = (
                data["units"] * data["unit_price"]
                * (1 - data["discount_pct"] / 100.0)
                * (1 + data["tax_pct"] / 100.0)
            )
        return data

    @model_validator(mode="after")
    def _arithmetic_contract(self) -> "Output":
        """Tier-0 domain contract: total_net must be the canonical formula.
        A wrong-but-typed extraction (e.g. digits truncated by a regex) that
        breaks the arithmetic is rejected here, not just type-checked."""
        expected = (
            self.units * self.unit_price
            * (1 - self.discount_pct / 100.0)
            * (1 + self.tax_pct / 100.0)
        )
        if not math.isclose(self.total_net, expected, rel_tol=1e-6):
            raise ValueError(
                f"total_net={self.total_net} violates the domain contract "
                f"units*unit_price*(1-discount_pct/100)*(1+tax_pct/100)={expected}"
            )
        return self