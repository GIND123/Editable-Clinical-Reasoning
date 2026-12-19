"""Stage 2: graph SFT (drafter + verbaliser), LoRA on a 4-8B backbone, one 48 GB GPU.

    clinblueprint train-sft --config configs/train/sft_qwen3_4b.yaml
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

from clinblueprint.data.records import CaseRecord
from clinblueprint.readout.hard import HardReadout
from clinblueprint.schema.graph import ReasoningGraph
from clinblueprint.training.examples import (drafter_example, link_example, pad_collate, tokenize_example,
                                             verbalizer_example, warmup_arguments)
from clinblueprint.utils.io import ensure_dir, read_jsonl, seed_everything, write_json


def load_graph_corpus(paths: List[str], exclude_folds=None, fold_map=None, limit=None, seed=0) -> List[tuple]:
    """Rows of processed jsonl: {"record": CaseRecord, "graph": ReasoningGraph, "quality": {...}}."""
    out = []
    for p in paths:
        for row in read_jsonl(p):
            rec = CaseRecord(**row["record"])
            if exclude_folds is not None and fold_map is not None and fold_map.get(rec.case_id) in exclude_folds:
                continue
            G = ReasoningGraph.from_dict(row["graph"])
            out.append((rec, G))
    if limit is not None:
        return random.Random(seed).sample(out, min(limit, len(out)))
    return out


def build_examples(corpus, kg, cfg: Dict[str, Any]) -> list:
    rng = random.Random(cfg.get("seed", 0))
    ro = HardReadout(kg)
    exs = []
    link_frac = float(cfg.get("link_fraction", 0.0) or 0.0)
    # a separate stream, so adding link examples leaves the drafter/verbaliser sample unchanged (F18 ablation)
    link_rng = random.Random(cfg.get("seed", 0) + 101)
    for rec, G in corpus:
        exs.append(drafter_example(rec, G, kg, rng, cfg.get("n_distractor_categories", 2)))
        if rng.random() < cfg.get("verbalizer_fraction", 0.5):
            exs.append(verbalizer_example(G, ro(G)))
        if link_frac > 0 and link_rng.random() < link_frac:
            ex = link_example(rec, G, link_rng, cfg.get("link_p_empty", 0.1), cfg.get("link_p_refute", 0.3),
                              cfg.get("link_p_focus", 0.0))
            if ex is not None:
                exs.append(ex)
    rng.shuffle(exs)
    return exs


def main(cfg: Dict[str, Any]) -> None:
    import torch
    from transformers import Trainer, TrainingArguments

    from clinblueprint.kg import DiagnosticKG
    from clinblueprint.models.backbone import LoraSpec, from_dict, load_model, load_tokenizer

    seed_everything(cfg.get("seed", 0))
    out_dir = ensure_dir(cfg["output_dir"])
    kg = DiagnosticKG.from_dir(cfg["kg_dir"]) if cfg.get("kg_dir") else None
    fold_map = None
    if cfg.get("fold_file"):
        fold_map = json.load(open(cfg["fold_file"]))
    excl = cfg.get("exclude_folds")
    corpus = load_graph_corpus(cfg["train_files"], excl, fold_map,
                               cfg.get("train_graph_limit"), cfg.get("seed", 0))
    data_report: Dict[str, Any] = {"n_loaded": len(corpus)}
    if cfg.get("licence_files"):
        # audit A5: article licences, not dataset cards, decide what may shape public weights
        corpus, data_report["dropped_licence"] = filter_by_article_licence(
            corpus, load_article_licences(cfg["licence_files"]), cfg.get("allowed_licenses") or ["cc by", "cc0"])
    if cfg.get("drop_answer_leaks", False):
        # clinical-alignment audit: inputs that state the working diagnosis teach diagnostic momentum
        from clinblueprint.eval.clinical_alignment import is_answer_leak
        from clinblueprint.schema.graph import split_dx_key

        before = len(corpus)
        corpus = [(r, G) for r, G in corpus if not (r.final_dx and is_answer_leak(split_dx_key(r.final_dx)[1], r.note))]
        data_report["dropped_answer_leaks"] = before - len(corpus)
    if cfg.get("leak_verdicts"):
        leaky = load_leak_verdicts(cfg["leak_verdicts"])
        before = len(corpus)
        corpus = [(r, G) for r, G in corpus if not leaky.get(r.case_id, False)]
        data_report["dropped_llm_judged_leaks"] = before - len(corpus)
    if cfg.get("mnm_exclusion_min_strength") is not None:
        # audit A4: a dangerous alternative is "excluded" only with decisive evidence (hindsight-bias control)
        from clinblueprint.checks.hard_checks import calibrate_mnm_exclusions
        from clinblueprint.schema.graph import MNMStatus

        thr = float(cfg["mnm_exclusion_min_strength"])
        n_ex = sum(m.status == MNMStatus.EXCLUDED for _, G in corpus for m in G.must_not_miss.values())
        n_open = sum(calibrate_mnm_exclusions(G, thr) for _, G in corpus)
        data_report["mnm_exclusions"] = {"min_strength": thr, "excluded_before": n_ex, "set_open": n_open}
    if cfg.get("release") == "public":
        from clinblueprint.compliance.guard import assert_public_release

        data_report["public_release"] = assert_public_release([r for r, _ in corpus], cfg.get("allowed_datasets"),
                                                              cfg.get("allowed_licenses"),
                                                              require_licence=cfg.get("require_article_licence", False))
        write_training_manifest(Path(out_dir) / "training_manifest.jsonl", [r for r, _ in corpus])
    eval_frac = float(cfg.get("train", {}).get("eval_fraction", 0.0) or 0.0)
    dev = []
    if eval_frac > 0:
        rng = random.Random(cfg.get("seed", 0) + 17)
        idx = list(range(len(corpus)))
        rng.shuffle(idx)
        n_dev = max(1, int(len(corpus) * eval_frac))
        dev_ids = set(idx[:n_dev])
        dev = [c for i, c in enumerate(corpus) if i in dev_ids]
        corpus = [c for i, c in enumerate(corpus) if i not in dev_ids]
    print(f"[sft] data: {data_report} -> train {len(corpus)}, dev {len(dev)}", flush=True)
    exs = build_examples(corpus, kg, cfg)
    links = [json.loads(e.completion)["links"] for e in exs if e.kind in ("link", "link_focus")]
    if links:
        data_report["link_examples"] = {"n": len(links), "empty": sum(not x for x in links),
                                        "with_refute": sum(any(l["relation"] == "refutes" for l in x) for x in links),
                                        "n_links": sum(len(x) for x in links),
                                        "focused": sum(e.kind == "link_focus" for e in exs)}

    bcfg = from_dict(cfg["model"])
    tok = load_tokenizer(bcfg)
    tok.padding_side = "right"
    toks = [t for t in (tokenize_example(tok, e, bcfg.max_length) for e in exs) if t is not None]
    data_report["dropped_over_length"] = len(exs) - len(toks)
    if not toks:
        raise ValueError("No training examples fit the configured token budget")
    n_tok = sum(len(x["input_ids"]) for x in toks)
    print(f"[sft] {len(corpus)} graphs -> {len(exs)} examples -> {len(toks)} tokenised ({n_tok / 1e6:.1f}M tokens)",
          flush=True)
    dev_toks = []
    if dev:
        dev_exs = build_examples(dev, kg, {**cfg, "seed": cfg.get("seed", 0) + 1})
        dev_toks = [x for x in (tokenize_example(tok, e, bcfg.max_length) for e in dev_exs) if x is not None]
    lora = LoraSpec(**cfg.get("lora", {}))
    model = load_model(bcfg, lora=lora, for_training=True)

    class _DS(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    t = cfg.get("train", {})
    eval_kw = {}
    if dev_toks:
        eval_kw = {"eval_strategy": "steps", "eval_steps": t.get("eval_steps", 200),
                   "per_device_eval_batch_size": t.get("batch_size", 1)}
    args = TrainingArguments(
        output_dir=str(out_dir), per_device_train_batch_size=t.get("batch_size", 1),
        gradient_accumulation_steps=t.get("grad_accum", 16), learning_rate=t.get("lr", 1e-4),
        num_train_epochs=t.get("epochs", 2), max_steps=t.get("max_steps", -1), **warmup_arguments(TrainingArguments, t.get("warmup_ratio", 0.03)),
        lr_scheduler_type=t.get("scheduler", "cosine"), logging_steps=t.get("logging_steps", 10),
        save_steps=t.get("save_steps", 500), save_total_limit=2, bf16=True,
        gradient_checkpointing=bcfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}, report_to=t.get("report_to", "none"),
        remove_unused_columns=False, seed=cfg.get("seed", 0), dataloader_num_workers=2,
        **_supported(TrainingArguments, {"group_by_length": t.get("group_by_length", False), **eval_kw}),
    )
    trainer = Trainer(model=model, args=args, train_dataset=_DS(toks), eval_dataset=_DS(dev_toks) if dev_toks else None,
                      data_collator=lambda b: pad_collate(b, tok.pad_token_id))
    trainer.train(resume_from_checkpoint=t.get("resume_from_checkpoint"))
    model.save_pretrained(str(Path(out_dir) / "adapter"))
    tok.save_pretrained(str(Path(out_dir) / "adapter"))
    write_json(Path(out_dir) / "dev_case_ids.json", [r.case_id for r, _ in dev])
    write_json(Path(out_dir) / "sft_summary.json", {
        "n_graphs": len(corpus), "n_dev_graphs": len(dev), "n_examples": len(toks), "n_tokens": n_tok,
        "data_report": data_report, "log_history": trainer.state.log_history, "cfg": cfg})


def write_training_manifest(path: Path, records: List[CaseRecord]) -> None:
    """Per-case provenance for attribution (CC BY) and audit: ids, licence, citation fields."""
    rows = []
    for r in records:
        m = r.meta or {}
        pmcid = _pmcid(r)
        rows.append({"case_id": r.case_id, "dataset": r.dataset, "pmcid": pmcid, "pmid": m.get("pmid"),
                     "doi": m.get("doi"), "license": m.get("license"), "license_url": m.get("license_url"),
                     "journal": m.get("journal"), "title": m.get("title"), "authors": m.get("author_string"),
                     "date": m.get("first_publication_date") or m.get("publication_date"),
                     "link": m.get("article_link") or (f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else None)})
    from clinblueprint.utils.io import write_jsonl

    write_jsonl(path, rows)


def _pmcid(rec: CaseRecord):
    v = (rec.meta or {}).get("pmcid")
    if not v:
        return None
    v = str(v).strip().upper()
    return v if v.startswith("PMC") else "PMC" + v


def load_article_licences(paths) -> Dict[str, Any]:
    """{PMCID: licence} from scripts/data/check_article_licences.py caches (None = not found)."""
    out: Dict[str, Any] = {}
    for p in paths:
        for row in read_jsonl(p):
            out[str(row["pmcid"]).upper()] = row.get("license")
    return out


def filter_by_article_licence(corpus, licences: Dict[str, Any], allowed) -> tuple:
    """Keep cases whose article licence is allow-listed; fill ``meta.license`` from the lookup for
    records that lack one (MedCaseReasoning) so the manifest and the release guard see it.
    Unknown licences are dropped (conservative). Returns (kept, {licence: n_dropped})."""
    ok = {x.lower() for x in allowed}
    kept, dropped = [], {}
    for rec, G in corpus:
        lic = (rec.meta or {}).get("license")
        if lic is None:
            lic = licences.get(_pmcid(rec) or "")
            if lic is not None:
                rec.meta["license"], rec.meta["license_source"] = lic, "article lookup (Europe PMC / NCBI OA)"
        if lic is None or str(lic).lower() not in ok:
            key = str(lic).lower() if lic else "unknown"
            dropped[key] = dropped.get(key, 0) + 1
            continue
        kept.append((rec, G))
    return kept, dropped


def load_leak_verdicts(paths) -> Dict[str, bool]:
    """{case_id: leaks} from LLM leak-judge caches (scripts/data/leak_judge_records.py, PMC-CR build)."""
    out: Dict[str, bool] = {}
    for p in paths:
        if Path(p).exists():
            for row in read_jsonl(p):
                out[row["case_id"]] = bool((row.get("verdict") or {}).get("leaks"))
    return out


def _supported(arguments_type, kw: Dict[str, Any]) -> Dict[str, Any]:
    """Drop TrainingArguments keywords this Transformers version does not define (v5 removed some)."""
    from dataclasses import fields

    names = {f.name for f in fields(arguments_type)}
    dropped = sorted(k for k in kw if k not in names)
    if dropped:
        print(f"[sft] TrainingArguments: ignoring unsupported {dropped}", flush=True)
    return {k: v for k, v in kw.items() if k in names}

