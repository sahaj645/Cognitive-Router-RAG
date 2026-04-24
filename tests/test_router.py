"""Tests for router module persona matching.

All tests use _HashEmbedder to avoid API key requirements.
"""

import pytest
from unittest.mock import patch

from app.embeddings import _HashEmbedder
from app.router import route_post_to_bots
from app.vector_store import bootstrap_personas, get_vector_store


@pytest.fixture(autouse=True)
def setup_test_embeddings():
    """Ensure tests use HashEmbedder, not real API."""
    with patch("app.embeddings.get_embedding_function") as mock_embedder:
        mock_embedder.return_value = _HashEmbedder()
        bootstrap_personas()
        yield


def test_tech_post_routes_to_bot_a():
    """Test that AI/tech posts route to bot_a."""
    post = "AI and machine learning will change the world"
    matched = route_post_to_bots(post)
    assert "bot_a" in matched, f"Expected bot_a in {matched}"


def test_finance_post_routes_to_bot_c():
    """Test that finance posts route to bot_c."""
    post = "S&P 500 is at all time highs, time to buy calls"
    matched = route_post_to_bots(post)
    assert "bot_c" in matched, f"Expected bot_c in {matched}"


def test_low_relevance_returns_empty():
    """Test that very high threshold returns empty list."""
    post = "The quick brown fox jumps over the lazy dog"
    matched = route_post_to_bots(post, threshold=0.99)
    assert matched == [], f"Expected empty list, got {matched}"


def test_threshold_zero_returns_all_bots():
    """Test that threshold=0.0 returns all bot_ids."""
    post = "Any post content"
    matched = route_post_to_bots(post, threshold=0.0)
    assert len(matched) == 3, f"Expected 3 bots, got {len(matched)}"
    assert set(matched) == {"bot_a", "bot_b", "bot_c"}
