"""Reload both local smoke adapters and exercise inference on held-out DiReCT cases."""

from __future__ import annotations

import random
from pathlib import Path

from clinblueprint.baselines.systems import ClinBlueprintSystem, CoTSystem
from clinblueprint.compliance.guard import assert_local, suppress_small_cells
from clinblueprint.eval.runner import load_benchmark, run_edits
from clinblueprint.kg import DiagnosticKG
from clinblueprint.models.backbone import from_dict, load_model, load_tokenizer
from clinblueprint.models.drafter import DrafterConfig, LMGraphDrafter
from clinblueprint.pipeline import ClinBlueprint
from clinblueprint.readout import HardReadout
from clinblueprint.utils.config import load_config
from clinblueprint.utils.io import write_json


def run_adapter(config, cases, edits, kg, graph_based):
    import torch

    bcfg = from_dict(config["model"])
    torch.cuda.reset_peak_memory_stats()
    model = load_model(bcfg, adapter_path=str(Path(config["output_dir"]) / "adapter"))
    tokenizer = load_tokenizer(bcfg)
    if next(model.parameters()).device.type != "cuda":
        raise RuntimeError("Smoke adapter did not load on the GPU")
    if graph_based:
        drafter = LMGraphDrafter(model, tokenizer, kg, DrafterConfig(max_new_tokens=768, n_retries=0))
        system = ClinBlueprintSystem(ClinBlueprint(drafter, HardReadout(kg), kg=kg))
    else:
        system = CoTSystem(model, tokenizer, max_new_tokens=128)

    results = run_edits(system, cases, edits, progress=False)
    report = {
        "cases": len(cases),
        "edits_submitted": len(edits),
        "edits_scored": len(results["results"]),
        "edits_not_applicable": results["n_not_applicable"],
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    }
    return report


def main():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke run")
    assert_local("hf", None, "physionet")
    benchmark = load_config("configs/eval/evaluate_available.yaml")
    cases, edits = load_benchmark(benchmark["benchmark"]["cases"], benchmark["benchmark"]["edits"])
    case_ids = random.Random(0).sample(sorted(cases), 3)
    subset = {case_id: cases[case_id] for case_id in case_ids}
    # One deterministic edit per class and case keeps inference bounded.
    subset_edits = {}
    for edit in edits:
        if edit.case_id in subset:
            subset_edits.setdefault((edit.case_id, edit.edit_class), edit)
    kg = DiagnosticKG.from_dir(benchmark["kg_dir"])
    report = {}
    for name, path, graph_based in (
        ("graph", "configs/train/sft_available_smoke.yaml", True),
        ("cot", "configs/train/cot_available_smoke.yaml", False),
    ):
        report[name] = run_adapter(load_config(path), subset, list(subset_edits.values()), kg, graph_based)
        torch.cuda.empty_cache()
    write_json("outputs/audit/gpu_inference.json", suppress_small_cells(report))


if __name__ == "__main__":
    main()
