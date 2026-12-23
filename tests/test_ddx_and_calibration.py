"""Ranked free-text differential parsing (F14), seeded graph prompts (F8) and readout calibration helpers (F4)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

from clinblueprint.models.prompts import ddx_messages, parse_ddx, seeded_kg_text


def test_parse_ddx_numbered_with_qualifiers():
    text = ("The rash began after a new drug, so a hypersensitivity reaction leads.\n\n"
            "Differential:\n"
            "1. Drug-induced hypersensitivity reaction (most likely given timing)\n"
            "2. Contact dermatitis\n"
            "3. Scleroderma renal crisis (SRC)\n"
            "4. Herpes zoster (though the distribution is atypical)\n"
            "5. Cellulitis (secondary to the skin breakdown)\n")
    assert parse_ddx(text) == ["Drug-induced hypersensitivity reaction", "Contact dermatitis",
                               "Scleroderma renal crisis (SRC)", "Herpes zoster", "Cellulitis"]


def test_parse_ddx_uses_last_header_bold_bullets_dedup_and_k():
    text = ("Differential:\n1. Draft A\n\nOn reflection:\n**Differential:**\n"
            "- **Pulmonary embolism**\n- Pneumonia - less likely\n- pulmonary embolism\n- Pneumothorax\n"
            "Overall the first is most likely.\n- Ignored after prose\n")
    assert parse_ddx(text) == ["Pulmonary embolism", "Pneumonia", "Pneumothorax"]
    assert parse_ddx(text, k=2) == ["Pulmonary embolism", "Pneumonia"]


def test_parse_ddx_drops_long_parentheticals_and_handles_absence():
    text = "Differential:\n1. Sepsis (from a urinary source in an older woman)\n2. Anaemia (iron deficiency)\n"
    assert parse_ddx(text) == ["Sepsis", "Anaemia (iron deficiency)"]
    assert parse_ddx("No list here.") == []
    assert parse_ddx("") == [] and parse_ddx(None) == []


def test_ddx_messages_and_seeded_text():
    msgs = ddx_messages("A 60-year-old with chest pain.")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "A 60-year-old with chest pain." in msgs[1]["content"] and "Differential:" in msgs[1]["content"]
    s = seeded_kg_text(["Pulmonary embolism", "Pneumonia"])
    assert "category 'open'" in s and s.endswith("Pulmonary embolism; Pneumonia)")


def _calib():
    p = Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "readout_calibration.py"
    spec = importlib.util.spec_from_file_location("readout_calibration", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["readout_calibration"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_unlisted_mass_lowers_confidence_and_keeps_ranking():
    m = _calib()
    rows = [{"scores": np.array([3.0, 1.0, 0.0]), "correct": 1}, {"scores": np.array([2.0, 2.0]), "correct": 0}]
    plain = m.conf(rows, 1.0)
    with_unlisted = m.conf(rows, 1.0, 2.0)
    assert np.allclose(plain, [np.exp(3) / (np.exp(3) + np.exp(1) + 1), 0.5])
    assert np.all(with_unlisted < plain)
    assert np.isclose(with_unlisted[1], np.exp(2) / (3 * np.exp(2)))
    # a very negative unlisted score recovers the plain softmax
    assert np.allclose(m.conf(rows, 1.0, -50.0), plain)
