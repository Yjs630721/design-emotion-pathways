"""Select destinations, screen raw posts, anonymize authors, and exclude photographs with faces."""

from __future__ import annotations

import logging
from pathlib import Path

from design_emotion.data.faces import detect_faces_opencv, usable_images
from design_emotion.data.loaders import load_destinations, load_raw_posts
from design_emotion.data.screening import build_entries, collection_record, screen_posts
from design_emotion.data.sites import select_destinations
from design_emotion.utils.cli import base_parser, setup
from design_emotion.utils.config import resolve_resource
from design_emotion.utils.io import ensure_dir, read_csv, write_json, write_table

log = logging.getLogger("screen_posts")


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--detect-faces", action="store_true", help="fill has_face with the OpenCV detector")
    args = p.parse_args()
    cfg, out = setup(args)
    paths = cfg["paths"]
    ensure_dir(Path(paths["entries"]).parent)

    sites = select_destinations(load_destinations(cfg), **cfg["sites"])
    sites.to_csv(paths["eligible_destinations"], index=False)
    eligible = sites.loc[sites["eligible"]]
    log.info("%d of %d destinations meet all four criteria", len(eligible), len(sites))

    rules = resolve_resource(cfg.get("screening"), "screening")
    retained, screen_log = screen_posts(load_raw_posts(cfg), eligible, rules)
    entries = build_entries(retained)
    entries.to_csv(paths["entries"], index=False)
    screen_log.to_csv(paths["screening_log"], index=False)

    manifest = read_csv(paths["image_manifest"], dtype={"post_id": str})
    if args.detect_faces:
        files = [Path(paths["images"]) / f for f in manifest["image_file"]]
        manifest["has_face"] = [int(x) for x in detect_faces_opencv(files)]
        manifest.to_csv(paths["image_manifest"], index=False)
    usable, n_faces = usable_images(manifest, entries)
    usable.to_csv(paths["images_usable"], index=False)

    record = collection_record(screen_log, entries, usable)
    write_table(record, out / "tables", "tableS8_collection_record", floatfmt=".0f")
    per_dest = entries.groupby("destination_id").size()
    summary = {
        "raw": len(screen_log),
        "removed": int(screen_log["removal_reason"].notna().sum()),
        "retained": len(entries),
        "with_photo": int(entries["has_photo"].sum()),
        "with_photo_share": float(entries["has_photo"].mean()),
        "usable_images": len(usable),
        "face_excluded": n_faces,
        "entries_per_destination": {"median": float(per_dest.median()), "min": int(per_dest.min()), "max": int(per_dest.max())},
        "destinations": int(entries["destination_id"].nunique()),
        "provincial_units": int(eligible["province"].nunique()),
        "max_per_unit": int(eligible.groupby("province").size().max()),
    }
    write_json(summary, out / "results" / "collection_summary.json")
    log.info("collection: %s", summary)


if __name__ == "__main__":
    main()
