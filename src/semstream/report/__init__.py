"""Automated LaTeX tables, vector figures, number macros, and claim verification (E19)."""

from semstream.report.figures import generate_all_figures
from semstream.report.numbers import format_macro_name, write_numbers_tex
from semstream.report.tables import build_full_report
from semstream.report.verify_claims import ClaimViolation, verify_paper_claims

__all__ = [
    "ClaimViolation",
    "build_full_report",
    "format_macro_name",
    "generate_all_figures",
    "verify_paper_claims",
    "write_numbers_tex",
]
