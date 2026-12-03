#!/usr/bin/env python3
"""One place that explains a missing IEMOCAP input, instead of a bare traceback.

IEMOCAP is licensed individually by USC SAIL, which does not permit
redistribution, and the prompt files, source dialogues and baseline transcript
trees all quote its transcripts verbatim. None of them is published here. MELD
is CC BY 4.0 and wholly unaffected, but most scripts in this repository cover
both datasets, so they explain the gap and skip IEMOCAP rather than silently
reporting zero matches.

Every IEMOCAP number in the paper is still checkable without these files: the
prediction dumps carry label indices, utterance ids, metrics and confusion
matrices -- no transcripts -- so the results tables and every McNemar test
recompute from this repository alone. Only the analyses that key on prompt text
need the withheld inputs, and their results are committed as outputs.

`require()` raises FileNotFoundError after printing the explanation, so a caller
that already handles a missing dataset (scripts/paired_tests.py does) carries on
with MELD. For a caller that does not, the excepthook installed below turns the
uncaught exception into a clean exit instead of a traceback -- the explanation
has already been printed, and a traceback adds nothing a reader needs.
"""
import sys
from pathlib import Path

__all__ = ["require", "WithheldInput", "WITHHELD"]


class WithheldInput(FileNotFoundError):
    """A deliberately unpublished input. Subclasses FileNotFoundError so that
    existing `except FileNotFoundError` handlers keep working unchanged."""


WITHHELD = """
{rel}
is not in this repository.

It carries IEMOCAP transcripts verbatim, and IEMOCAP is licensed individually by
USC SAIL, which does not permit redistribution. MELD is CC BY 4.0 and
unaffected, but this script covers both datasets and reaches IEMOCAP here.

This analysis's IEMOCAP results are committed under
    {outputs}
so the paper's numbers can be checked without re-running it. Scripts that take a
dataset argument can still recompute the MELD half, e.g.

    python scripts/paired_tests.py --datasets meld

To recompute the IEMOCAP half, add your own licensed copy of the file above and
re-run. See data/README.md for the format and the full list of withheld inputs.
"""

_announced = set()


def require(path, outputs, root=None):
    """Return `path` if it exists; otherwise explain it is withheld and raise."""
    p = Path(path)
    if p.exists():
        return p
    rel = p
    if root is not None:
        try:
            rel = p.relative_to(root)
        except ValueError:
            pass
    key = str(rel)
    if key not in _announced:          # one explanation per file, not per call
        _announced.add(key)
        print(WITHHELD.format(rel=rel, outputs=outputs), file=sys.stderr)
    raise WithheldInput(f"withheld input: {rel}")


def _excepthook(exc_type, exc, tb, _prev=sys.excepthook):
    if issubclass(exc_type, WithheldInput):
        sys.exit(1)                     # the explanation is already on stderr
    _prev(exc_type, exc, tb)


sys.excepthook = _excepthook
