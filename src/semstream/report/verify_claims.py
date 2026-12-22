"""Static verifier rejecting hardcoded result numbers & undefined macros in `paper/` (E19)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MACRO_DEF_RE = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}")
MACRO_USE_RE = re.compile(r"\\(ss[A-Z][A-Za-z]+)\b")

# Hardcoded result patterns forbidden in manuscript prose/tables outside `paper/generated/`:
# - percentages like `97.3%` or `97.3\%` or `100%`
# - decimals like `0.5227`, `1.007`, `4.85` (excluding LaTeX lengths like `0.9\textwidth`, `1.5cm`)
# - explicit metric assignments like `F1 = 0.5`, `p = 0.01`, `AUC = 0.87`
RESULT_NUMBER_RE = re.compile(
    r"(?<![A-Za-z\\{])"
    r"(?:"
    r"\d+(?:\.\d+)?\s*\\%"
    r"|\d+\.\d+(?!\s*(?:\\textwidth|\\linewidth|\\columnwidth|pt|cm|mm|em|ex|in\b))"
    r"|(?:F1|AUC|p|rho|kappa|alpha)\s*[=<>]\s*\d+(?:\.\d+)?"
    r")"
)

# Lines safe to ignore (preamble, comments, LaTeX layout commands, citations, dates/versions)
SKIP_LINE_RE = re.compile(
    r"^\s*(?:%|\\documentclass|\\usepackage|\\geometry|\\hypersetup|\\bibliographystyle|"
    r"\\bibliography|\\input|\\include|\\label|\\includegraphics|\\vspace|\\hspace|"
    r"\\setlength|\\renewcommand|\\newcommand)"
)


@dataclass(frozen=True)
class ClaimViolation:
    file: str
    line_no: int
    reason: str
    snippet: str


def _load_defined_macros(numbers_tex: Path) -> set[str]:
    if not numbers_tex.exists():
        return set()
    return set(MACRO_DEF_RE.findall(numbers_tex.read_text(encoding="utf-8")))


def verify_paper_claims(
    paper_dir: Path,
    *,
    numbers_tex: Path | None = None,
) -> list[ClaimViolation]:
    """Scan non-generated `.tex` files in `paper_dir` for hardcoded numbers or undefined macros."""
    paper_dir = Path(paper_dir)
    num_path = numbers_tex or (paper_dir / "generated" / "numbers.tex")
    defined = _load_defined_macros(num_path)
    if numbers_tex is None:
        for extra_num in sorted((paper_dir / "generated").glob("numbers_*.tex")):
            defined |= _load_defined_macros(extra_num)
    violations: list[ClaimViolation] = []

    if not num_path.exists():
        violations.append(
            ClaimViolation(
                file=str(num_path),
                line_no=0,
                reason="Missing generated numbers.tex",
                snippet="Run `semstream report` first.",
            )
        )
        return violations

    gen_dir = (paper_dir / "generated").resolve()
    for tex in sorted(paper_dir.rglob("*.tex")):
        if gen_dir in tex.resolve().parents or tex.resolve() == gen_dir:
            continue
        lines = tex.read_text(encoding="utf-8").splitlines()
        for idx, raw_line in enumerate(lines, 1):
            # Strip inline LaTeX comments (unescaped `%`)
            line = re.split(r"(?<!\\)%", raw_line, maxsplit=1)[0]
            if not line.strip() or SKIP_LINE_RE.match(line):
                continue

            # Check undefined \ss... macros
            for m in MACRO_USE_RE.finditer(line):
                mname = m.group(1)
                if mname not in defined:
                    violations.append(
                        ClaimViolation(
                            file=tex.relative_to(paper_dir).as_posix(),
                            line_no=idx,
                            reason=f"Undefined generated macro \\{mname}",
                            snippet=line.strip()[:100],
                        )
                    )

            # Ignore allowlisted pragma comment `% verify-claims: ignore`
            if "verify-claims: ignore" in raw_line:
                continue

            # Strip \cite{...}, \ref{...}, \label{...}, \url{...}, \texttt{...} before number check
            scrubbed = re.sub(
                r"\\(?:cite|citep|citet|ref|eqref|label|url|href|texttt)\{[^}]*\}",
                "",
                line,
            )
            for match in RESULT_NUMBER_RE.finditer(scrubbed):
                violations.append(
                    ClaimViolation(
                        file=tex.relative_to(paper_dir).as_posix(),
                        line_no=idx,
                        reason=f"Hardcoded result number {match.group(0)!r}; use numbers.tex macro",
                        snippet=line.strip()[:100],
                    )
                )

    return violations
