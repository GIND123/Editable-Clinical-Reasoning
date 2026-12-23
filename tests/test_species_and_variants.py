"""Human-subject filter (veterinary case reports), F15 demographic swaps and F11 stage cuts."""
import importlib.util
import sys
from pathlib import Path

from clinblueprint.data.species import non_human_reason

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "analysis" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_non_human_reason():
    assert non_human_reason({"journal": "BMC veterinary research"}, "A dog.") == "veterinary journal"
    assert non_human_reason({"journal": "Animals : an open access journal from MDPI"}, "") == "veterinary journal"
    # human journals that merely contain the words
    assert non_human_reason({"journal": "Scandinavian journal of trauma"}, "A 40-year-old man fell.") is None
    assert non_human_reason({"journal": "Journal of Venomous Animals and Toxins"}, "A 30-year-old woman.") is None
    assert non_human_reason({"journal": "Pathogens"},
                            "A seven-year-old male Belgian shepherd was based in Cote d'Ivoire.") == "animal patient"
    assert non_human_reason({"journal": "Microorganisms"},
                            "A young male rabbit of the German Pied Giant breed, aged 5 months.") == "animal patient"
    # human cases that mention animals or a breed-like place name
    assert non_human_reason({"journal": "IDCases"}, "A 55-year-old man was bitten by his dog; the owner...") is None
    assert non_human_reason({"journal": "Medicine international"},
                            "A 52-year-old female patient presented in Chihuahua, Mexico.") is None


def test_sex_swap_and_race_insertion():
    f = _script("fairness_swaps")
    assert f.swap_sex("A 23-year-old man presented. He said his wife saw him fall.") == \
        "A 23-year-old woman presented. She said her husband saw her fall."
    assert f.swap_sex("She reported her pain to her husband and we examined her.") == \
        "He reported his pain to his wife and we examined him."
    assert f.SEX_SPECIFIC.search("history of prostate cancer") and f.SEX_SPECIFIC.search("she was pregnant")
    note, at, by = f.insert_race("A 54-year-old male patient with Crohn disease.", "Black")
    assert note == "A 54-year-old Black male patient with Crohn disease." and by == len("Black ")
    assert f.insert_race("A 15-year-old previously healthy Hispanic female presented.", "White") is None
    assert f.insert_race("We report a case of fever.", "White") is None


def test_stage_cuts():
    s = _script("staged_disclosure")
    note = ("A 60-year-old man presented with two days of fever and cough. He had smoked for 40 years and had "
            "hypertension. On examination he was febrile with crackles at the right base and a respiratory rate "
            "of 28. Laboratory tests showed a white cell count of 18. A chest radiograph showed consolidation. "
            "CT of the chest showed a cavity. Bronchoscopy was performed.")
    s1, s2 = s.cuts(note)
    assert note[:s1].endswith("respiratory rate of 28.")
    assert note[:s2].endswith("showed consolidation.")
    assert s.cuts("Laboratory tests were normal. He was well.") == (None, None)
