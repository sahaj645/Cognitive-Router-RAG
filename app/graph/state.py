"""State definition for content generation graph.

Defines the data structure passed between LangGraph nodes.
"""

from typing import Optional, TypedDict


class ContentState(TypedDict, total=False):
    """State dict for content generation pipeline.

    Fields propagate through graph nodes and accumulate as pipeline executes.
    """

    bot_id: str
    persona: str
    topic: str
    search_query: str
    search_results: str
    post_content: str
    raw_llm_output: Optional[str]
    retry_count: int
