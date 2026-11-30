"""Result-screen comments (feedback.py) and the i18n tables."""
import re
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from neck_rom import feedback as FB  # noqa: E402
from neck_rom.i18n import STRINGS, T  # noqa: E402
from neck_rom.session import MOVEMENTS, MovementResult  # noqa: E402

REF = {mv.key: mv.ref for mv in MOVEMENTS}


def results(**rom):
    """MovementResults; default = 90 % of the reference for every movement."""
    out = []
    for mv in MOVEMENTS:
        v = rom.get(mv.key, 0.9 * mv.ref)
        if v == "skip":
            out.append(MovementResult(mv.key, skipped=True))
        elif v == "none":
            out.append(MovementResult(mv.key, no_motion=True))
        else:
            out.append(MovementResult(mv.key, rom_head=float(v), valid_frames=50, total_frames=50))
    return out


def keys(notes):
    return [n.key for n in notes]


# ---- i18n --------------------------------------------------------------------
def _fields(s):
    return {f for _, f, _, _ in string.Formatter().parse(s) if f}


def test_every_string_exists_in_both_languages_with_the_same_fields():
    assert set(STRINGS["zh"]) == set(STRINGS["en"])
    for k in STRINGS["zh"]:
        assert _fields(STRINGS["zh"][k]) == _fields(STRINGS["en"][k]), k


def test_feedback_and_movement_keys_exist():
    zh = STRINGS["zh"]
    for mv in MOVEMENTS:
        for suffix in ("_s", "_n"):
            assert mv.key + suffix in zh
        assert "do_" + mv.key in zh
    src = Path(FB.__file__).read_text(encoding="utf-8")
    for k in set(re.findall(r'"(fb_[a-z_]+)"', src)):
        assert k in zh, k


# ---- rules -------------------------------------------------------------------
def test_all_good():
    n = FB.notes(results())
    assert keys(n) == ["fb_all_good", "fb_advice_keep"]
    assert n[0].level == "good"


def test_slightly_limited_gets_gentle_stretching_advice():
    n = FB.notes(results(extension=0.6 * REF["extension"], rot_left=0.7 * REF["rot_left"]))
    assert keys(n)[0] == "fb_limited"
    assert n[0].params["names"] == ["extension", "rot_left"]
    assert "fb_advice_stretch" in keys(n)
    assert "fb_advice_pro" not in keys(n)


def test_clearly_limited_suggests_a_professional():
    n = FB.notes(results(flexion=0.3 * REF["flexion"]))
    assert "fb_advice_pro" in keys(n)
    assert "fb_advice_stretch" not in keys(n)


def test_left_right_asymmetry():
    n = FB.notes(results(rot_left=50, rot_right=75))
    a = next(x for x in n if x.key == "fb_asym")
    assert a.params == {"lo": "rot_left", "hi": "rot_right", "vlo": 50, "vhi": 75, "d": 25}
    # small differences are normal
    assert "fb_asym" not in keys(FB.notes(results(rot_left=70, rot_right=78)))
    # 10 deg on two large values (< 20 %) is not reported either
    assert "fb_asym" not in keys(FB.notes(results(rot_left=80, rot_right=90)))


def test_asymmetry_alone_gives_advice_but_not_alarm():
    n = FB.notes(results(tilt_left=42, tilt_right=30))     # both >= 50 %, 12 deg apart
    assert "fb_asym" in keys(n)
    assert "fb_advice_pro" not in keys(n)


def test_compensation_and_missing():
    rs = results(tilt_right="skip", rot_right="none")
    rs[4].compensation = True          # rot_left
    n = FB.notes(rs)
    comp = next(x for x in n if x.key == "fb_comp")
    assert comp.params["names"] == ["rot_left"]
    miss = next(x for x in n if x.key == "fb_missing")
    assert miss.params["names"] == ["tilt_right", "rot_right"]
    assert keys(n)[0] == "fb_measured_good"


def test_nothing_measured():
    rs = results(**{mv.key: "skip" for mv in MOVEMENTS})
    assert keys(FB.notes(rs)) == ["fb_none"]
    assert keys(FB.notes([])) == ["fb_none"]


def test_at_most_max_notes_and_most_important_first():
    rs = results(flexion=10, tilt_left=40, tilt_right=20, rot_left=30, rot_right=70,
                 extension="skip")
    rs[4].compensation = True
    n = FB.notes(rs)
    assert len(n) <= FB.MAX_NOTES
    ks = keys(n)
    assert ks[0] == "fb_limited" and "fb_advice_pro" in ks and "fb_asym" in ks


def test_works_with_saved_json_dicts():
    rs = [r.to_dict() for r in results(rot_left=50, rot_right=75)]
    assert "fb_asym" in keys(FB.notes(rs))


# ---- text --------------------------------------------------------------------
def test_render_both_languages():
    rs = results(flexion=0.3 * REF["flexion"], rot_left=40, rot_right=70, tilt_left="none")
    rs[4].compensation = True
    for lang in ("zh", "en"):
        tr = T(lang)
        for note in FB.notes(rs):
            s = FB.render(note, tr)
            assert s and "{" not in s and "_" not in s, s
    tr = T("zh")
    a = next(x for x in FB.notes(rs) if x.key == "fb_asym")
    assert FB.render(a, tr) == "左轉（40°）比右轉（70°）少 30°，左右差得比較多。"
    tr = T("en")
    assert FB.render(a, tr).startswith("Left rotation (40°) is 30° less than right rotation")


def test_wording_is_not_diagnostic():
    for lang, forbidden in (("zh", ("診斷", "疾病", "異常", "病")), ("en", ("diagnos", "disease", "abnormal"))):
        for k, s in STRINGS[lang].items():
            if k.startswith("fb_"):
                for w in forbidden:
                    assert w not in s.lower(), (lang, k)
