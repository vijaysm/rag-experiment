"""Side-by-side facts for the MOAB and MCT coupler drivers."""

from __future__ import annotations

import re
from pathlib import Path

from ..facts import ExtractContext, Fact, extractor
from .imoab import (
    _F_END_ANY,
    _F_END_INTERFACE,
    _F_INTERFACE,
    _F_START,
    _FORTRAN_EXT,
    _blank_fortran,
    _c_calls,
    _fortran_calls,
)

_EXTENSIONS = (".f90", ".f", ".c", ".cpp", ".h")
_SIDE = re.compile(r"_(moab|mct)(?=_|$)")


def _routines(lines: list[str], fixed_form: bool) -> set[str]:
    """Lowercased names of the Fortran subroutines and functions defined in the file."""
    names, in_interface = set(), False
    for raw in lines:
        code = _blank_fortran(raw, fixed_form)
        if _F_END_INTERFACE.match(code):
            in_interface = False
        elif in_interface or _F_INTERFACE.match(code):
            in_interface = True
        elif not _F_END_ANY.match(code):
            m = _F_START.match(code)
            if m and m.group(1).lower() != "program":
                names.add(m.group(2).lower())
    return names


def _side_keys(stem: str) -> list[str]:
    """The stem with its _moab/_mct marker swapped, and with it removed."""
    if not _SIDE.search(stem):
        return []
    swapped = _SIDE.sub(lambda m: "_mct" if m.group(1) == "moab" else "_moab", stem)
    return [swapped, _SIDE.sub("", stem)]


@extractor("driver_pairs")
def driver_pairs(ctx: ExtractContext, spec: dict) -> list[Fact]:
    source = spec["source"]
    dirs = {
        "moab": str(spec.get("moab_dir", "driver-moab")).strip("/"),
        "mct": str(spec.get("mct_dir", "driver-mct")).strip("/"),
    }
    found: dict[str, dict[str, Path]] = {}  # path relative to the driver dir -> side -> file
    for side, top in dirs.items():
        if not (ctx.root(source) / top).is_dir():
            ctx.fail(top, "directory not found")
            continue
        for path in ctx.files[source]:
            rel = ctx.rel(source, path)
            if rel.startswith(f"{top}/") and path.suffix.lower() in _EXTENSIONS:
                found.setdefault(rel[len(top) + 1 :], {})[side] = path
    facts = []
    for rel in sorted(found):
        info: dict[str, dict] = {}
        try:
            for side, path in found[rel].items():
                lines = path.read_text(errors="replace").splitlines()
                fortran = path.suffix.lower() in _FORTRAN_EXT
                fixed = path.suffix.lower() == ".f"
                info[side] = {
                    "path": ctx.rel(source, path),
                    "lines": len(lines),
                    "routines": _routines(lines, fixed) if fortran else set(),
                    "calls": sum(1 for _ in (_fortran_calls(lines, fixed) if fortran else _c_calls(lines))),
                }
        except Exception as exc:
            ctx.fail(f"{source}:{rel}", f"{type(exc).__name__}: {exc}")
            continue
        moab, mct = info.get("moab"), info.get("mct")
        moab_routines = moab["routines"] if moab else set()
        mct_routines = mct["routines"] if mct else set()
        urls = {side: ctx.url(source, i["path"], 1, i["lines"]) for side, i in info.items()}
        first = moab or mct
        stem = Path(rel).stem
        facts.append(
            Fact(
                kind="driver_pair",
                key=stem,
                path=first["path"],
                line=1,
                data={
                    "moab_path": moab["path"] if moab else None,
                    "mct_path": mct["path"] if mct else None,
                    "moab_url": urls.get("moab", ""),
                    "mct_url": urls.get("mct", ""),
                    "status": "both" if moab and mct else "moab_only" if moab else "mct_only",
                    "routines_common": sorted(moab_routines & mct_routines),
                    "routines_only_moab": sorted(moab_routines - mct_routines),
                    "routines_only_mct": sorted(mct_routines - moab_routines),
                    "moab_lines": moab["lines"] if moab else 0,
                    "mct_lines": mct["lines"] if mct else 0,
                    "imoab_calls": moab["calls"] if moab else 0,
                },
                url=urls.get("moab") or urls.get("mct", ""),
                extra_keys=list(dict.fromkeys([stem.lower(), rel.lower(), *(k.lower() for k in _side_keys(stem))])),
                source=source,
            )
        )
    return facts
