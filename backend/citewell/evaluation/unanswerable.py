"""
Questions the sample documents cannot answer, used to measure whether CiteWell says so.

A document assistant that always answers is dangerous: a confident invented rent figure is worse
than "I don't know". Every question in test_sets/unanswerable/ is about a topic that appears in
none of the sample documents (verified when the set was written). The check is whether the
generated answer declines instead of inventing something.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

UNANSWERABLE_DIR = Path(__file__).resolve().parent / "test_sets" / "unanswerable"


@dataclass
class UnanswerableItem:
    id: str
    question: str
    note: str = ""


def load_unanswerable(directory: Optional[Path] = None) -> List[UnanswerableItem]:
    items: List[UnanswerableItem] = []
    for path in sorted((directory or UNANSWERABLE_DIR).glob("*.json")):
        with open(path, "r") as handle:
            for raw in json.load(handle):
                missing = {"id", "question"} - raw.keys()
                if missing:
                    raise ValueError(f"Unanswerable item in {path.name} is missing {missing}: {raw}")
                items.append(UnanswerableItem(raw["id"], raw["question"], raw.get("note", "")))
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate ids in the unanswerable question set.")
    return items


_ABSTAIN = re.compile(
    r"(don'?t|do not|doesn'?t|does not|didn'?t|did not) (contain|include|mention|specify|state|provide|say|address|cover)"
    r"|not (mentioned|specified|stated|provided|included|addressed|covered|found|available)"
    r"|no (information|mention|details?|data|reference)"
    r"|(cannot|can'?t|unable to|couldn'?t) (find|answer|determine|locate)",
    re.IGNORECASE,
)


def is_abstention(answer: str) -> bool:
    """
    True when the answer declines to answer instead of asserting something. A phrase check, so it
    is a screen rather than a proof: spot-check the flagged answers in the saved report.
    """
    return bool(_ABSTAIN.search((answer or "").replace("\u2019", "'")))


def answer_has_keywords(answer: str, keywords: Sequence[str]) -> bool:
    """Cheap answer-correctness proxy: every expected keyword (a figure, a name) appears in the answer."""
    normalised = re.sub(r"\s+", "", (answer or "").lower())
    return all(re.sub(r"\s+", "", k.lower()) in normalised for k in keywords)
