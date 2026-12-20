"""Count categorical ratings from exported MLH_FEEDBACK records, ignoring other log data."""

import sys
from collections import Counter
from json import JSONDecoder

from backend.main import Feedback


def totals(lines):
    counts = Counter()
    for line in lines:
        if "MLH_FEEDBACK " not in line:
            continue
        try:
            data, _ = JSONDecoder().raw_decode(
                line.split("MLH_FEEDBACK ", 1)[1].strip()
            )
            item = Feedback.model_validate(data)
        except ValueError:
            continue
        counts[item.rating, item.law_id or "-", item.number or "-", item.language] += 1
    return counts


if __name__ == "__main__":
    for row, n in totals(sys.stdin).most_common():
        print(n, *row)
