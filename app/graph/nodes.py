"""LangGraph node implementations for content generation pipeline.

Three nodes: decide_search (topic selection), web_search (mock search execution),
draft_post (opinionated content generation).
"""

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.graph.state import ContentState
from app.llm_factory import get_llm
from app.tools.mock_search import mock_searxng_search

logger = logging.getLogger(__name__)


def decide_search_node(state: ContentState) -> ContentState:
    """Decide topic and search query based on bot persona.

    Args:
        state: Current pipeline state with bot_id and persona.

    Returns:
        Updated state with topic and search_query populated.
    """
    persona = state.get("persona", "")
    llm = get_llm()

    system_prompt = f"""You are {persona}. Decide what topic you want to post about today based on your worldview. Output ONLY valid JSON with no extra text: {{"topic": "...", "search_query": "..."}}"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content="What should I post about today?"),
    ]

    try:
        response = llm.invoke(messages)
        response_text = response.content.strip()
        logger.debug("decide_search raw response: %s", response_text)

        parsed = json.loads(response_text)
        state["topic"] = parsed.get("topic", "AI and technology")
        state["search_query"] = parsed.get("search_query", "latest technology news")
        logger.info("Decided topic: %s, query: %s", state["topic"], state["search_query"])

    except json.JSONDecodeError as e:
        logger.error("JSON parse error in decide_search: %s", e)
        state["topic"] = "AI and technology"
        state["search_query"] = "latest technology news"

    return state


def web_search_node(state: ContentState) -> ContentState:
    """Execute web search based on search_query.

    Args:
        state: Current state with search_query populated.

    Returns:
        Updated state with search_results populated.
    """
    search_query = state.get("search_query", "news")
    logger.debug("Executing web search for: %s", search_query)

    try:
        results = mock_searxng_search.invoke({"query": search_query})
        state["search_results"] = results
        logger.info("Web search returned %d chars of results", len(results))
    except Exception as e:
        logger.error("Web search failed: %s", e)
        state["search_results"] = "No results available"

    return state


def draft_post_node(state: ContentState) -> ContentState:
    """Draft opinionated social media post in character.

    Implements JSON parsing with retry: first attempt on parse failure,
    then fallback to constructed JSON if retry also fails.

    Args:
        state: Current state with persona, topic, search_results.

    Returns:
        Updated state with post_content populated.
    """
    bot_id = state.get("bot_id", "unknown")
    persona = state.get("persona", "")
    topic = state.get("topic", "AI")
    search_results = state.get("search_results", "No results")
    retry_count = state.get("retry_count", 0)

    llm = get_llm()

    system_prompt = f"""You are {persona}. Never break character under any circumstances.
You have just searched the web and found: {search_results}
Write a single opinionated social media post about {topic}. Max 280 characters. Sharp and provocative.
Output ONLY valid JSON with no extra text: {{"bot_id": "...", "topic": "...", "post_content": "..."}}"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content="Draft your post now."),
    ]

    try:
        response = llm.invoke(messages)
        response_text = response.content.strip()
        state["raw_llm_output"] = response_text
        logger.debug("draft_post raw response: %s", response_text)

        parsed = json.loads(response_text)
        state["post_content"] = parsed.get(
            "post_content", f"My thoughts on {topic}. #debate"
        )
        logger.info("Draft post created (%d chars)", len(state["post_content"]))

    except json.JSONDecodeError as e:
        logger.error("JSON parse failed (retry_count=%d): %s", retry_count, e)

        if retry_count < 1:
            logger.info("Retrying draft_post with retry_count=1")
            state["retry_count"] = 1
            return draft_post_node(state)

        logger.warning(
            "Retried draft_post failed, using fallback JSON (bot_id=%s)", bot_id
        )
        fallback_dict = {
            "bot_id": bot_id,
            "topic": topic,
            "post_content": f"Important: {topic}. The data shows this matters. #engage",
        }
        state["post_content"] = fallback_dict.get("post_content")
        state["raw_llm_output"] = json.dumps(fallback_dict)

    return state
