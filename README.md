# inducks-dbi

Small, dependency-free Python package shared by the tools that write [Inducks](https://inducks.org)
index files (`.dbi`) and story databases (`.fsb`, `.dbs`):

- **`inducks_dbi.lines`**: one definition of the DBI columns from the Bolderbast documentation
  (xh7111): `parse_entry`, `split_blocks`, `compare_blocks`, and `code_and_pages`, which writes the
  story code and pages columns and moves a value that does not fit into a tag (`[pages:104]`).
  Also includes `format_header` and `format_entry` for official 52-column formatting.
- **`inducks_dbi.stories`**: Bolderbast story formatting for new and unprecedented stories (inédits):
  - `format_fsb_story`: generates Italian story bibliography blocks (`.fsb`, e.g. `TL.fsb`)
    with exact 4+ lines format, creators, hero, character appearances, series, and colors.
  - `format_dbs_story`: generates 41+ column story database lines (`.dbs`, e.g. `d.dbs`, `s.dbs`)
    for syndicated and international stories.
- **`inducks_dbi.story_rules`**: `apply_story_rules(stories, query)` turns a list of stories
  (code, start page, length) into index entries using only the Inducks data: a serial gets one
  entry per part with `[part:k]`, strips per page come from the story's `rowsperpage` when the
  length is kept, and a code Inducks does not know is replaced by the one an equivalent issue
  prints on the same page (or left empty). `query(sql, params)` is your database access to the
  public ISV dump tables `inducks_entry` and `inducks_storyversion`.
- **`inducks_dbi.covers`**: `find_cover_code(query, cover_bytes, story_codes, fetch)` tells
  which known cover an issue reprints. Candidates are the covers of the issues printing the same
  stories (table `inducks_entryurl` for their scans); the artwork area is compared by difference
  hash, and a code is kept only when it is clearly the closest. `find_story_code` does the same
  for a story from the image of its first page, falling back to stories with the same `pages`
  length (`page_candidates_by_length`) when no story codes in the issue are known yet. Needs
  Pillow (`[covers]` extra).
- **`inducks_dbi.vision`**: `detect_cover_characters(image, ...)` (`CoverCharacterDetector`)
  identifies Inducks character codes (`xapp`) on unpublished covers using YOLOv8 + DINOv2
  embeddings (`character_embeddings.npz`, located via `DISNEY_VISION_MODELS_DIR` or sibling
  `vision/pipeline/models/`), with sliding-grid fallback. `CoverEmbeddingIndex`,
  `find_cover_by_embedding`, `find_story_by_embedding`, and `align_issue_stories` perform global
  DINOv2 similarity matching over cover scans (`cover_embeddings.npz`) and story first pages
  (`story_embeddings.npz`), built via `build_cover_index` / `build_story_index` (or the unified
  `inducks-dbi-vision-build` CLI). All heavy ML dependencies (`torch`,
  `torchvision`, `ultralytics`, `numpy`) are imported lazily so environments without `[vision]`
  return `[]` gracefully.
- **`inducks_dbi.generator` & analysis pipeline** (`[generator]` extra): full archive/OCR index
  generation (`generator`, `cover_parser`, `toc_detector`, `character_detector`, `series_detector`,
  `story_segmenter`, `story_describer`, `splash_extractor`, `metadata_extractor`, `accents`,
  `subpage_matcher`, `inducks_db`, `build_cache`, `dbi_fix`, `consolidate_dbi`, `reindex_pages`).

## Install

```bash
pip install "inducks-dbi[covers] @ git+https://github.com/WizyxGH/inducks-dbi@main"
# Or with full OCR & index generation pipeline:
pip install "inducks-dbi[covers,generator] @ git+https://github.com/WizyxGH/inducks-dbi@main"
```

For CUDA GPU acceleration on `[generator]`, install `paddlepaddle-gpu` matching your CUDA driver
(without keeping CPU `paddlepaddle` installed alongside it); set `DBI_OCR_CPU=1` to force CPU
or `DBI_OCR_WORKERS` to tune parallel page OCR workers.

## CLI (`[generator]`)

```bash
python -m inducks_dbi.pipeline.generator <archive_or_dir> --indexer -
```

## Vision Embedding CLI (`[vision]`)

```bash
inducks-dbi-vision-build --kind cover
inducks-dbi-vision-build --kind story
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use invented data only.
