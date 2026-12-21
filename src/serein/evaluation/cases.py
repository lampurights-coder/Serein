"""Independently labeled evaluation data."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    vehicle_case_group: str
    source_provenance: str
    reference_human_labels: tuple
    exclusion_flags: tuple = ()
    reviewer_agreement: str | None = None
    adjudication: str | None = None
    split: str | None = None
    reference_joints: tuple = ()
    reference_missing: tuple = ()

    def allowed_holdout(self):
        return (
            not self.exclusion_flags
            and self.source_provenance == "independent_human"
            and bool(self.vehicle_case_group)
        )


def label_template(case_ids):
    """Rows for an independent reviewer. Boxes use upright x, y, width, height."""
    return [
        {
            "id": case,
            "vehicle_case_group": "",
            "source_provenance": "independent_human",
            "exclusion_flags": [],
            "reviewer_agreement": None,
            "adjudication": None,
            "reference_human_labels": [],
            "reference_joints": [],
            "reference_missing": [],
        }
        for case in case_ids
    ]
