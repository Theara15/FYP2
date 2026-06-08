"""Preprocessing package for the Cambodian English News Classification project.

Implements the three-step text-cleaning pipeline from IMPLEMENTATION_GUIDE.md
section 2.1 (lower-case → HTML/URL/email/number/punctuation noise stripping →
English + domain stop-word removal).
"""

from .clean import preprocess

__all__ = ["preprocess"]
