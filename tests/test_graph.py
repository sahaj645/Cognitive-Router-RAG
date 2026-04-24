"""Tests for LangGraph content generation nodes and pipeline.

Uses mocking to avoid API calls.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from app.graph.graph_builder import build_content_graph, run_content_pipeline
from app.graph.nodes import decide_search_node, draft_post_node, web_search_node
from app.graph.state import ContentState


@pytest.fixture
def mock_llm():
    """Fixture providing mocked LLM."""
    with patch("app.graph.nodes.get_llm") as mock:
        yield mock


def test_decide_search_node_populates_topic_and_query(mock_llm):
    """Test that decide_search_node populates topic and search_query."""
    mock_response = MagicMock()
    mock_response.content = '{"topic": "AI advancement", "search_query": "gpt-5 release"}'
    mock_llm.return_value.invoke.return_value = mock_response

    state: ContentState = {"persona": "I love AI"}
    result = decide_search_node(state)

    assert result["topic"] == "AI advancement"
    assert result["search_query"] == "gpt-5 release"


def test_web_search_node_populates_results():
    """Test that web_search_node populates search_results."""
    state: ContentState = {"search_query": "bitcoin"}
    result = web_search_node(state)

    assert "search_results" in result
    assert len(result["search_results"]) > 0


def test_draft_post_node_returns_valid_json_structure(mock_llm):
    """Test that draft_post_node returns valid post_content."""
    mock_response = MagicMock()
    mock_response.content = '{"bot_id": "bot_a", "topic": "AI", "post_content": "AI will change everything!"}'
    mock_llm.return_value.invoke.return_value = mock_response

    state: ContentState = {
        "bot_id": "bot_a",
        "persona": "Optimistic tech person",
        "topic": "AI",
        "search_results": "OpenAI releases GPT-5",
        "retry_count": 0,
    }
    result = draft_post_node(state)

    assert result["post_content"] == "AI will change everything!"
    assert len(result["post_content"]) > 0


def test_draft_post_node_retries_on_invalid_json(mock_llm):
    """Test that draft_post_node retries when JSON parsing fails."""
    bad_response = MagicMock()
    bad_response.content = "This is not valid JSON"

    good_response = MagicMock()
    good_response.content = '{"bot_id": "bot_a", "topic": "AI", "post_content": "Success after retry!"}'

    mock_llm.return_value.invoke.side_effect = [bad_response, good_response]

    state: ContentState = {
        "bot_id": "bot_a",
        "persona": "Tech person",
        "topic": "AI",
        "search_results": "News",
        "retry_count": 0,
    }
    result = draft_post_node(state)

    assert result["retry_count"] == 1
    assert result["post_content"] == "Success after retry!"


def test_graph_compilation():
    """Test that the graph builds and compiles without errors."""
    graph = build_content_graph()
    assert graph is not None


def test_run_content_pipeline_returns_dict():
    """Test that run_content_pipeline returns expected dict structure."""
    with patch("app.graph.graph_builder.build_content_graph") as mock_build:
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "bot_id": "bot_a",
            "topic": "AI",
            "post_content": "AI is the future!",
        }
        mock_build.return_value = mock_graph

        result = run_content_pipeline("bot_a", "Optimistic person")

        assert result["bot_id"] == "bot_a"
        assert result["topic"] == "AI"
        assert result["post_content"] == "AI is the future!"
