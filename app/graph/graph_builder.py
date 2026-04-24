"""Build and execute the content generation pipeline graph.

Orchestrates the three-node pipeline: decide_search → web_search → draft_post.
"""

import logging
from typing import Any, Dict

from langgraph.graph import START, StateGraph

from app.graph.nodes import decide_search_node, draft_post_node, web_search_node
from app.graph.state import ContentState

logger = logging.getLogger(__name__)


def build_content_graph() -> Any:
    """Build the content generation state graph.

    Returns:
        Compiled LangGraph StateGraph ready for invocation.
    """
    graph = StateGraph(ContentState)

    graph.add_node("decide_search", decide_search_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("draft_post", draft_post_node)

    graph.add_edge(START, "decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")

    compiled = graph.compile()
    logger.debug("Content graph compiled")
    return compiled


def run_content_pipeline(bot_id: str, persona: str) -> Dict[str, Any]:
    """Execute the content generation pipeline for a bot.

    Args:
        bot_id: Bot identifier (e.g., "bot_a").
        persona: Bot persona description.

    Returns:
        Final state dict containing bot_id, topic, post_content.
    """
    graph = build_content_graph()

    initial_state: ContentState = {
        "bot_id": bot_id,
        "persona": persona,
        "retry_count": 0,
    }

    logger.info("Running pipeline for %s", bot_id)
    final_state = graph.invoke(initial_state)

    return {
        "bot_id": final_state.get("bot_id"),
        "topic": final_state.get("topic"),
        "post_content": final_state.get("post_content"),
    }
