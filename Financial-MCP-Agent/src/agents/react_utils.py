"""Small helpers for bounded ReAct agent execution."""

from typing import Iterable, Sequence, Tuple

from langchain_core.tools import StructuredTool


def filter_tools_by_name(tools: Sequence[object], allowed_names: Iterable[str], logger, agent_label: str) -> Tuple[list, list]:
    """Return tools whose ``name`` is in ``allowed_names`` and log the final set."""
    allowed_set = set(allowed_names)
    selected_tools = [tool for tool in tools if getattr(tool, "name", None) in allowed_set]
    selected_names = [tool.name for tool in selected_tools]
    missing_names = sorted(allowed_set - set(selected_names))

    logger.info(f"{agent_label}: Filtered MCP tools: {selected_names}")
    if missing_names:
        logger.warning(f"{agent_label}: Expected MCP tools missing: {missing_names}")

    return selected_tools, selected_names


def build_react_system_prompt(agent_label: str, selected_tool_names: list, max_tool_calls: int) -> str:
    """Build a strict system prompt that prevents unbounded tool exploration."""
    return (
        f"You are {agent_label}. Use only these tools: {selected_tool_names}. "
        f"You may make at most {max_tool_calls} tool calls total. "
        "Call each tool at most once unless the first call failed because of a clear parameter error; "
        "in that case retry that tool at most one time. "
        "If data is unavailable, state that it is unavailable and finish the analysis from available data. "
        "Do not keep trying alternate tools or parameter combinations after the budget is exhausted. "
        "Always produce a final answer in Chinese."
    )


def force_crawl_news_top_k(crawl_news_tool: object, top_k: int = 5) -> StructuredTool:
    """Wrap the MCP crawl_news tool so the agent cannot request more than ``top_k`` items."""

    async def crawl_news(query: str) -> str:
        return await crawl_news_tool.ainvoke({"query": query, "top_k": top_k})

    return StructuredTool.from_function(
        coroutine=crawl_news,
        name="crawl_news",
        description=f"Fetch exactly {top_k} news items for the given query. Input: query.",
    )
