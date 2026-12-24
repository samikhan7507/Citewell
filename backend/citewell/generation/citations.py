"""Find which numbered sources an answer cites. Pure Python, no model call."""

import re
from typing import Set

# Matches "Source 2", "Sources 1 and 3", "Source 1, 2" (numbers are 1-2 digits).
_CITATION_RE = re.compile(r"Sources?\s+(\d{1,2}(?:\s*(?:,|and|&)\s*(?:Source\s+)?\d{1,2})*)")


def extract_cited_source_numbers(answer_text: str) -> Set[int]:
    """
    Return the "Source N" numbers an answer mentions, e.g. {1, 3} from
    "...(Source 1)... (Source 3).", including grouped forms such as "Sources 1 and 3".

    Retrieval returns top_k passages but the answer usually cites only some of them;
    separating "used" from "also retrieved" is a much clearer signal than presenting every
    passage as equally relevant. Parsing the model's own output avoids a second model call.
    """
    cited: Set[int] = set()
    for match in _CITATION_RE.finditer(answer_text or ""):
        cited.update(int(n) for n in re.findall(r"\d{1,2}", match.group(1)))
    return cited
