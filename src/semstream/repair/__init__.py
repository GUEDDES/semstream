"""Shape-derived generic SHACL repair (E09) and legacy WDC Product heuristic baseline."""

from semstream.repair.product_heuristics import tier1_heuristic_repair
from semstream.repair.shape_repair import repair

__all__ = ["repair", "tier1_heuristic_repair"]
