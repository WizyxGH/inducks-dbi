"""Re-exports public cover/character vision helpers for backward compatibility."""

from .vision import (  # noqa: F401
    CoverCharacterDetector,
    CoverEmbeddingIndex,
    align_issue_stories,
    build_cover_index,
    build_story_index,
    detect_characters_from_archive_story,
    detect_cover_characters,
    find_cover_by_embedding,
    find_story_by_embedding,
)
