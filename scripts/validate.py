"""Annotation reliability, probe blind check, and blind validation of expressed place identity.

Subcommands:
    draw   write the 600-entry validation sample and the 200/200 identity sample for coders
    run    compute the validation tables from the coder files (default)

With ``validation.epi_sample: coder_file`` (the default for real data) the identity table uses
the entries already judged by the coders and groups them by the current annotation, so the
table can be recomputed after re-annotation without new coding. Tables whose inputs are absent
are skipped with a message.
"""

from __future__ import annotations

import logging
from pathlib import Path

from design_emotion.data.loaders import load_annotated
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.io import ensure_dir, read_csv, write_table
from design_emotion.validation.agreement import reliability_table
from design_emotion.validation.identity_check import identity_validation_table
from design_emotion.validation.probe_check import probe_check_table
from design_emotion.validation.sampling import epi_check_sample, stratified_sample

log = logging.getLogger("validate")


def _have(*paths: str) -> bool:
    missing = [p for p in paths if not Path(p).exists()]
    for p in missing:
        log.warning("skipped: %s not found", p)
    return not missing


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("step", nargs="?", choices=["draw", "run"], default="run")
    args = p.parse_args()
    cfg, out = setup(args)
    vcfg, paths, seed = cfg["validation"], cfg["paths"], int(cfg.get("seed", 0))
    annotated = load_annotated(cfg)
    mode = vcfg.get("epi_sample", "draw")
    if args.step == "draw":
        entries = read_csv(paths["entries"], dtype={"entry_id": str})
        sample = stratified_sample(entries, int(vcfg["n_sample"]), seed=seed)
        sample[["entry_id", "destination_id", "text"]].to_csv(ensure_dir(out / "validation") / "coding_sample.csv", index=False)
        epi_check_sample(annotated, int(vcfg["epi_per_group"]), seed=seed)[["entry_id"]].to_csv(paths["epi_check_sample"], index=False)
        log.info("wrote coding samples")
        return

    if _have(paths["coder_validation"]):
        rel = reliability_table(annotated, read_csv(paths["coder_validation"], dtype={"entry_id": str}))
        write_table(rel, out / "validation", "reliability")
        log.info("reliability on %d entries", rel.attrs["n"])

    if _have(paths["coder_epi"]):
        judgments = read_csv(paths["coder_epi"], dtype={"entry_id": str})
        if mode == "coder_file":
            epi_sample = annotated.loc[annotated["entry_id"].isin(judgments["entry_id"])]
            missing = set(judgments["entry_id"]) - set(epi_sample["entry_id"])
            if missing:
                raise ValueError(f"{len(missing)} judged entries are not in the annotated table")
        else:
            epi_sample = epi_check_sample(annotated, int(vcfg["epi_per_group"]), seed=seed)
            Path(paths["epi_check_sample"]).parent.mkdir(parents=True, exist_ok=True)
            epi_sample[["entry_id"]].to_csv(paths["epi_check_sample"], index=False)
        ident = identity_validation_table(epi_sample, judgments)
        write_table(ident, out / "validation", "identity_validation")
        log.info("identity validation on %d present and %d absent entries", int(ident.attrs["n_present"]), int(ident.attrs["n_absent"]))

    if _have(paths["image_scores"], paths["coder_probes"], paths["image_features"]):
        probe = probe_check_table(read_csv(paths["image_scores"]), read_csv(paths["coder_probes"]), read_csv(paths["image_features"]), int(vcfg["probe_top_k"]))
        write_table(probe, out / "validation", "probe_check")
    log.info("validation finished")


if __name__ == "__main__":
    main()
