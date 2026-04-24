"""Router module for matching posts to bot personas.

Uses cosine similarity-based routing with configurable threshold.
"""

import logging
from typing import List

from app.config import SIMILARITY_THRESHOLD
from app.vector_store import get_vector_store

logger = logging.getLogger(__name__)


def route_post_to_bots(
    post_content: str,
    threshold: float = SIMILARITY_THRESHOLD,
) -> List[str]:
    """Route a post to matching bot personas based on similarity.

    Args:
        post_content: Text content to route.
        threshold: Minimum similarity score (0.0-1.0) for inclusion.

    Returns:
        List of bot_ids where similarity >= threshold. Empty list if no matches.
    """
    store = get_vector_store()
    results = store.query(post_content)

    matched_bots: List[str] = []

    for bot_id, similarity_score in results:
        passed = similarity_score >= threshold
        status = "PASS" if passed else "FAIL"
        logger.debug(
            "Bot %s: similarity=%.4f threshold=%.4f [%s]",
            bot_id,
            similarity_score,
            threshold,
            status,
        )

        if passed:
            matched_bots.append(bot_id)

    logger.info("Routed post to %d bots: %s", len(matched_bots), matched_bots)

    return matched_bots
