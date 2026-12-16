"""Re-exports public cover/character vision helpers for backward compatibility."""

from .vision import (  # noqa: F401
    ArtistStyleDetector,
    CoverCharacterDetector,
    CoverEmbeddingIndex,
    build_cover_index,
    detect_characters_from_archive_story,
    detect_cover_artist,
    detect_cover_characters,
    find_cover_by_embedding,
)
