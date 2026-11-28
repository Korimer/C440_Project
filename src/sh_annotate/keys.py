"""Stdlib-only helper shared by annotate.py and export.py."""
import hashlib


def turn_fingerprint(speaker: str, text: str) -> str:
    """Short hash of what the model actually sees for a turn (speaker + text).

    Stored on every label so a label is only reused/exported for a turn whose
    content is unchanged, even when turn ids (= first fragment id) are reused
    by a different merge.
    """
    return hashlib.sha1(f"{speaker}\x1f{text}".encode()).hexdigest()[:12]
