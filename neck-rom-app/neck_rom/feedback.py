"""Short comments for the result screen, built from the measured angles.

Wording rules: describe, do not diagnose; be gentle; suggest a doctor or
physiotherapist only when a movement is clearly small, or as "if it hurts".
The comparison is with the COMMON ADULT reference values in session.MOVEMENTS,
and older adults are usually somewhat lower, which the text says.

`notes(results)` returns language-independent Note objects (i18n key + params)
so the logic can be unit-tested; `render(note, tr)` turns one into text.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .session import MOVEMENTS

OK_FRAC = 0.75        # >= 75 % of the reference: within the usual range (green)
LOW_FRAC = 0.50       # <  50 %: clearly smaller (red); in between: a little smaller
ASYM_MIN_DEG = 10.0   # left / right differ by at least this many degrees ...
ASYM_FRAC = 0.20      # ... and by at least 20 % of the larger side
PAIRS = (("tilt_left", "tilt_right"), ("rot_left", "rot_right"))
MAX_NOTES = 5

_REF = {mv.key: mv.ref for mv in MOVEMENTS}
_ORDER = [mv.key for mv in MOVEMENTS]


@dataclass
class Note:
    key: str                                 # i18n key
    params: dict = field(default_factory=dict)
    level: str = "info"                      # good | warn | info  (bullet colour)
    priority: int = 0                        # 0 = most important (dropped last if no room)


def _get(r, k):
    if r is None:
        return None
    return r.get(k) if isinstance(r, dict) else getattr(r, k, None)


def rom_of(r) -> float | None:
    """Reported value (trunk-corrected when available); None if not measured."""
    if r is None or _get(r, "skipped") or _get(r, "no_motion"):
        return None
    v = _get(r, "rom")
    if v is None:   # MovementResult has .rom as a property, dicts store it
        neck = _get(r, "rom_neck")
        v = neck if (_get(r, "compensation") and neck is not None) else _get(r, "rom_head")
    return v


def status(rom: float | None, ref: float) -> str | None:
    """'ok' | 'mid' | 'low' | None (not measured)."""
    if rom is None:
        return None
    pct = rom / ref if ref else 0.0
    if pct >= OK_FRAC:
        return "ok"
    if pct >= LOW_FRAC:
        return "mid"
    return "low"


def notes(results) -> list[Note]:
    by_key = {_get(r, "key"): r for r in results}
    measured = {k: rom_of(by_key.get(k)) for k in _ORDER}
    measured = {k: v for k, v in measured.items() if v is not None}
    missing = [k for k in _ORDER if k not in measured]
    if not measured:
        return [Note("fb_none", level="warn")]

    st = {k: status(v, _REF[k]) for k, v in measured.items()}
    limited = [k for k in _ORDER if st.get(k) in ("mid", "low")]
    low = [k for k in _ORDER if st.get(k) == "low"]

    items: list[tuple[int, int, Note]] = []    # (priority, display order, note)
    if limited:
        items.append((0, 0, Note("fb_limited", {"names": limited}, "warn")))
    else:
        items.append((0, 0, Note("fb_all_good" if not missing else "fb_measured_good",
                                 level="good")))

    asym = []
    for a, b in PAIRS:
        if a in measured and b in measured:
            va, vb = round(measured[a]), round(measured[b])
            d = abs(va - vb)
            if d >= ASYM_MIN_DEG and d >= ASYM_FRAC * max(va, vb):
                lo, hi = (a, b) if va < vb else (b, a)
                asym.append(Note("fb_asym", {"lo": lo, "hi": hi, "vlo": min(va, vb),
                                             "vhi": max(va, vb), "d": d}, "warn"))
    asym.sort(key=lambda n: -n.params["d"])
    for i, n in enumerate(asym):
        items.append((2 + 2 * i, 1 + i, n))

    comp = [k for k in _ORDER if k in measured and _get(by_key.get(k), "compensation")]
    if comp:
        items.append((3, 4, Note("fb_comp", {"names": comp}, "warn")))
    if missing:
        items.append((5, 5, Note("fb_missing", {"names": missing}, "info")))

    if low:
        items.append((1, 6, Note("fb_advice_pro", level="info")))
    elif limited or asym:      # stretching + posture + "if it hurts, see a professional"
        items.append((1, 6, Note("fb_advice_stretch", level="info")))
    else:
        items.append((1, 6, Note("fb_advice_keep", level="good")))

    items.sort(key=lambda it: it[0])
    kept = sorted(items[:MAX_NOTES], key=lambda it: it[1])
    for p, _, n in kept:
        n.priority = p
    return [n for _, _, n in kept]


def drop_least_important(ns: list[Note]) -> list[Note]:
    """The same notes minus the least important one (for a panel that is too small)."""
    if len(ns) <= 1:
        return list(ns)
    worst = max(range(len(ns)), key=lambda i: (ns[i].priority, i))
    return ns[:worst] + ns[worst + 1:]


def render(note: Note, tr) -> str:
    """Text of one note in the current language of `tr` (i18n.T)."""
    kw = {}
    for k, v in note.params.items():
        if k == "names":
            kw[k] = tr("list_sep").join(tr(n + "_n") for n in v)
        elif k in ("lo", "hi"):
            kw[k] = tr(v + "_n")
        else:
            kw[k] = v
    s = tr(note.key, **kw)
    return s[:1].upper() + s[1:]
