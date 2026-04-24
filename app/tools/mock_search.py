"""Mock search tool for content generation pipeline.

Implements deterministic keyword-based search results for testing and local execution.
"""

import logging

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

SEARCH_RESULTS_MAP = {
    "crypto": "Bitcoin surpasses $120K as institutional ETF demand accelerates. Ethereum L2 daily transactions hit 10M. SEC approves spot BTC and ETH ETFs for institutional portfolios.",
    "bitcoin": "Bitcoin surpasses $120K as institutional ETF demand accelerates. Ethereum L2 daily transactions hit 10M. SEC approves spot BTC and ETH ETFs for institutional portfolios.",
    "ai": "OpenAI releases GPT-5 with autonomous agent capabilities. Anthropic Claude benchmarks surpass human MMLU scores. AI automation projected to displace 30% of junior developer roles by 2026.",
    "openai": "OpenAI releases GPT-5 with autonomous agent capabilities. Anthropic Claude benchmarks surpass human MMLU scores. AI automation projected to displace 30% of junior developer roles by 2026.",
    "market": "Federal Reserve holds rates at 5.25% amid cooling inflation data. S&P 500 hits all-time high driven by tech earnings. Hedge funds rotate into commodities ahead of Q3.",
    "stocks": "Federal Reserve holds rates at 5.25% amid cooling inflation data. S&P 500 hits all-time high driven by tech earnings. Hedge funds rotate into commodities ahead of Q3.",
    "fed": "Federal Reserve holds rates at 5.25% amid cooling inflation data. S&P 500 hits all-time high driven by tech earnings. Hedge funds rotate into commodities ahead of Q3.",
    "interest": "Federal Reserve holds rates at 5.25% amid cooling inflation data. S&P 500 hits all-time high driven by tech earnings. Hedge funds rotate into commodities ahead of Q3.",
    "ev": "EV batteries retain 91% capacity after 100,000 miles per independent study. Tesla Q2 deliveries beat estimates by 12%. EU mandates EV-only new car sales by 2035.",
    "electric": "EV batteries retain 91% capacity after 100,000 miles per independent study. Tesla Q2 deliveries beat estimates by 12%. EU mandates EV-only new car sales by 2035.",
    "tesla": "EV batteries retain 91% capacity after 100,000 miles per independent study. Tesla Q2 deliveries beat estimates by 12%. EU mandates EV-only new car sales by 2035.",
    "regulation": "EU AI Act enforcement begins with fines up to 6% global revenue. US Senate opens antitrust hearings targeting Google and Meta. FTC blocks third major tech acquisition this year.",
    "government": "EU AI Act enforcement begins with fines up to 6% global revenue. US Senate opens antitrust hearings targeting Google and Meta. FTC blocks third major tech acquisition this year.",
    "social media": "Meta internal report confirms algorithmic amplification of outrage content. TikTok ban enforcement delayed pending appeals court ruling. EU fines data broker €1.2B for GDPR violations.",
    "surveillance": "Meta internal report confirms algorithmic amplification of outrage content. TikTok ban enforcement delayed pending appeals court ruling. EU fines data broker €1.2B for GDPR violations.",
    "privacy": "Meta internal report confirms algorithmic amplification of outrage content. TikTok ban enforcement delayed pending appeals court ruling. EU fines data broker €1.2B for GDPR violations.",
}


@tool
def mock_searxng_search(query: str) -> str:
    """Search for news headlines matching query keywords.

    Implements deterministic keyword-based matching for testing and local execution.
    Same query always returns same result.

    Args:
        query: Search query string (lowercase matching applied).

    Returns:
        News headlines string for matching keywords, or no results message.
    """
    query_lower = query.lower()

    for keyword, results in SEARCH_RESULTS_MAP.items():
        if keyword in query_lower:
            logger.debug("Mock search matched keyword '%s' for query: %s", keyword, query)
            return results

    logger.debug("Mock search found no keyword matches for query: %s", query)
    return f"No relevant results found for: {query}"
