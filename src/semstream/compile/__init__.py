"""SHACL-to-JSON-Schema compiler, fragment reporting, and differential verification (E04)."""

from semstream.compile.fragment import (
    ConstructEntry,
    FragmentReport,
    UnsupportedConstraint,
    write_fragment_report_all,
)
from semstream.compile.shacl2schema import (
    compile_shape,
    compile_shape_graph,
    fragment_report,
)

__all__ = [
    "ConstructEntry",
    "FragmentReport",
    "UnsupportedConstraint",
    "compile_shape",
    "compile_shape_graph",
    "fragment_report",
    "write_fragment_report_all",
]
