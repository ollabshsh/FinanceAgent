"""Serial data collection before analysis agents run."""

import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, Optional

from langchain_core.tools import StructuredTool

from src.tools.mcp_client import get_mcp_tools
from src.utils.execution_logger import get_execution_logger
from src.utils.logging_config import ERROR_ICON, SUCCESS_ICON, WAIT_ICON, setup_logger
from src.utils.state_definition import AgentState

logger = setup_logger(__name__)


BAOSTOCK_TOOL_NAMES = {
    "get_stock_basic_info",
    "get_historical_k_data",
    "get_dividend_data",
    "get_profit_data",
    "get_operation_data",
    "get_growth_data",
    "get_balance_data",
    "get_cash_flow_data",
    "get_dupont_data",
    "get_stock_industry",
}


def _is_success(content: Any) -> bool:
    text = str(content or "").strip()
    if not text:
        return False
    lowered = text.lower()
    failure_markers = [
        "error:",
        "baostock session unavailable",
        "could not connect",
        "用户未登录",
        "10001001",
        "invalid input parameter",
        "no data found",
    ]
    return not any(marker in lowered for marker in failure_markers)


async def _call_tool(tool: StructuredTool, args: Dict[str, Any]) -> Dict[str, Any]:
    start_time = time.time()
    try:
        content = await tool.ainvoke(args)
        success = _is_success(content)
        return {
            "success": success,
            "args": args,
            "content": str(content),
            "error": None if success else str(content)[:500],
            "elapsed_seconds": round(time.time() - start_time, 2),
        }
    except Exception as exc:
        return {
            "success": False,
            "args": args,
            "content": "",
            "error": str(exc),
            "elapsed_seconds": round(time.time() - start_time, 2),
        }


async def _collect_first_success(tools: Dict[str, StructuredTool], item_name: str, attempts: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    tool_name = item_name.split(":", 1)[0]
    tool = tools.get(tool_name)
    if not tool:
        return {"success": False, "content": "", "error": f"Tool not available: {tool_name}", "attempts": []}

    attempt_results = []
    for args in attempts:
        result = await _call_tool(tool, args)
        attempt_results.append(result)
        if result["success"]:
            result["attempts"] = attempt_results
            return result

    return {
        "success": False,
        "content": "",
        "error": attempt_results[-1]["error"] if attempt_results else "No attempts executed",
        "attempts": attempt_results,
    }


def _extract_recent_news_flag(news_text: str, current_date: str, max_age_days: int = 30) -> bool:
    if not news_text:
        return True

    current = datetime.strptime(current_date, "%Y-%m-%d")
    candidates = []
    for y, m, d in re.findall(r"(20\d{2})[-年/.](\d{1,2})[-月/.](\d{1,2})", news_text):
        try:
            candidates.append(datetime(int(y), int(m), int(d)))
        except ValueError:
            pass

    if not candidates:
        for y, m in re.findall(r"(20\d{2})[-年/.](\d{1,2})", news_text):
            try:
                candidates.append(datetime(int(y), int(m), 1))
            except ValueError:
                pass

    if not candidates:
        return True

    newest = max(candidates)
    return (current - newest).days > max_age_days


def _extract_latest_date(text: str) -> Optional[datetime]:
    candidates = []
    for y, m, d in re.findall(r"\b(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", text or ""):
        try:
            candidates.append(datetime(int(y), int(m), int(d)))
        except ValueError:
            pass
    return max(candidates) if candidates else None


def _is_stale_dated_data(text: str, current_date: str, max_age_days: int = 30) -> bool:
    latest_date = _extract_latest_date(text)
    if not latest_date:
        return True
    current = datetime.strptime(current_date, "%Y-%m-%d")
    return (current - latest_date).days > max_age_days


def _has_direct_valuation_metrics(collection: Dict[str, Dict[str, Any]]) -> bool:
    relevant_text = "\n".join(str(collection.get(name, {}).get("content", "")) for name in [
        "get_stock_basic_info",
        "get_historical_k_data",
        "get_profit_data",
        "get_stock_industry",
    ]).lower()
    valuation_patterns = [
        r"\bpettm\b",
        r"\bpbmrq\b",
        r"\bps(ttm)?\b",
        "市盈率",
        "市净率",
        "市销率",
        "总市值",
        "marketcap",
    ]
    return any(re.search(pattern, relevant_text) if pattern.startswith(r"\b") else pattern in relevant_text
               for pattern in valuation_patterns)


def _split_markdown_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _parse_markdown_table(text: str) -> list[Dict[str, str]]:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip().startswith("|")]
    rows = []
    for index in range(len(lines) - 2):
        header = _split_markdown_row(lines[index])
        separator = _split_markdown_row(lines[index + 1])
        if not header or not separator or not all(set(cell.replace(" ", "")) <= {"-", ":"} for cell in separator):
            continue
        for row_line in lines[index + 2:]:
            cells = _split_markdown_row(row_line)
            if len(cells) != len(header):
                break
            rows.append(dict(zip(header, cells)))
        if rows:
            return rows
    return rows


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    match = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", str(value))
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def _derive_valuation(collection: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    missing = []
    sources = {}

    kline_rows = _parse_markdown_table(collection.get("get_historical_k_data", {}).get("content", ""))
    valid_kline_rows = []
    for row in kline_rows:
        close = _to_float(row.get("close"))
        date_text = row.get("date")
        if close is None or not date_text:
            continue
        try:
            date_value = datetime.strptime(date_text, "%Y-%m-%d")
        except ValueError:
            continue
        valid_kline_rows.append((date_value, close, date_text))
    if valid_kline_rows:
        latest_kline_date, latest_close, latest_kline_label = max(valid_kline_rows, key=lambda item: item[0])
        sources["close"] = f"get_historical_k_data.close on {latest_kline_label}"
    else:
        latest_close = None
        latest_kline_label = None
        missing.append("latest close")

    profit_rows = _parse_markdown_table(collection.get("get_profit_data", {}).get("content", ""))
    profit_row = profit_rows[0] if profit_rows else {}
    eps_ttm = _to_float(profit_row.get("epsTTM"))
    total_share = _to_float(profit_row.get("totalShare"))
    if eps_ttm is None or eps_ttm <= 0:
        missing.append("epsTTM")
    else:
        sources["eps_ttm"] = "get_profit_data.epsTTM"
    if total_share is None or total_share <= 0:
        missing.append("totalShare")
    else:
        sources["total_share"] = "get_profit_data.totalShare"

    dividend_rows = _parse_markdown_table(collection.get("get_dividend_data", {}).get("content", ""))
    dividend_by_year: Dict[int, float] = {}
    for row in dividend_rows:
        date_text = row.get("dividPlanDate") or row.get("dividPayDate") or row.get("dividPlanAnnounceDate")
        cash = _to_float(row.get("dividCashPsBeforeTax"))
        if cash is None or not date_text:
            continue
        try:
            year = datetime.strptime(date_text, "%Y-%m-%d").year
        except ValueError:
            continue
        dividend_by_year[year] = dividend_by_year.get(year, 0.0) + cash
    if dividend_by_year:
        dividend_year = max(dividend_by_year)
        dividend_per_share = dividend_by_year[dividend_year]
        sources["dividend_per_share"] = f"get_dividend_data.dividCashPsBeforeTax summed for {dividend_year}"
    else:
        dividend_year = None
        dividend_per_share = None
        missing.append("dividend per share")

    market_cap = latest_close * total_share if latest_close is not None and total_share is not None else None
    pe_ttm = latest_close / eps_ttm if latest_close is not None and eps_ttm not in (None, 0) else None
    dividend_yield = (
        dividend_per_share / latest_close
        if latest_close is not None and latest_close > 0 and dividend_per_share is not None
        else None
    )

    unavailable = ["PB", "PS", "industry valuation average"]
    success = market_cap is not None and pe_ttm is not None
    if dividend_yield is None:
        unavailable.append("dividend yield")

    return {
        "success": success,
        "latest_close": latest_close,
        "latest_close_date": latest_kline_label,
        "total_share": total_share,
        "eps_ttm": eps_ttm,
        "market_cap": market_cap,
        "pe_ttm": pe_ttm,
        "dividend_year": dividend_year,
        "dividend_per_share": dividend_per_share,
        "dividend_yield": dividend_yield,
        "sources": sources,
        "missing_inputs": missing,
        "unavailable_metrics": unavailable,
        "notes": [
            "Market cap, PE TTM and dividend yield are derived from collected Baostock data.",
            "PB, PS and industry valuation average are not derived without reliable direct inputs.",
        ],
    }


async def data_collection_agent(state: AgentState) -> AgentState:
    logger.info(f"{WAIT_ICON} DataCollectionAgent: Starting serial data collection.")
    execution_logger = get_execution_logger()
    agent_name = "data_collection_agent"
    current_data = state.get("data", {})
    current_messages = state.get("messages", [])
    current_metadata = state.get("metadata", {})
    start_time = time.time()

    stock_code = current_data.get("stock_code", "Unknown")
    company_name = current_data.get("company_name", "Unknown")
    current_date = current_data.get("current_date", datetime.now().strftime("%Y-%m-%d"))

    execution_logger.log_agent_start(agent_name, {
        "stock_code": stock_code,
        "company_name": company_name,
        "current_date": current_date,
    })

    tools = await get_mcp_tools()
    tool_map = {tool.name: tool for tool in tools}
    collection: Dict[str, Dict[str, Any]] = {}

    end_date = current_date
    start_date = (datetime.strptime(current_date, "%Y-%m-%d") - timedelta(days=180)).strftime("%Y-%m-%d")
    year = int(current_date[:4])
    month = int(current_date[5:7])
    latest_quarter = max(1, (month - 1) // 3)
    quarter_attempts = [
        {"code": stock_code, "year": str(year), "quarter": latest_quarter},
        {"code": stock_code, "year": str(year - 1), "quarter": 4},
    ]

    fixed_calls = {
        "get_stock_basic_info": [{"code": stock_code}],
        "get_stock_industry": [{"code": stock_code}],
        "get_historical_k_data": [{
            "code": stock_code,
            "start_date": start_date,
            "end_date": end_date,
            "frequency": "d",
            "adjust_flag": "3",
            "fields": ["date", "code", "open", "high", "low", "close", "volume", "amount", "turn", "pctChg"],
        }],
        "get_dividend_data": [
            {"code": stock_code, "year": str(year - 1), "year_type": "report"},
            {"code": stock_code, "year": str(year - 2), "year_type": "report"},
        ],
        "get_profit_data": quarter_attempts,
        "get_operation_data": quarter_attempts,
        "get_growth_data": quarter_attempts,
        "get_balance_data": quarter_attempts,
        "get_cash_flow_data": quarter_attempts,
        "get_dupont_data": quarter_attempts,
    }

    for item_name, attempts in fixed_calls.items():
        logger.info(f"{WAIT_ICON} DataCollectionAgent: Collecting {item_name}.")
        collection[item_name] = await _collect_first_success(tool_map, item_name, attempts)

    news_query = f"{company_name} {stock_code} 最新 新闻"
    if "crawl_news" in tool_map:
        collection["crawl_news"] = await _call_tool(tool_map["crawl_news"], {"query": news_query, "top_k": 5})
    else:
        collection["crawl_news"] = {"success": False, "content": "", "error": "Tool not available: crawl_news"}

    baostock_items = {name: collection.get(name, {}) for name in BAOSTOCK_TOOL_NAMES}
    baostock_success_count = sum(1 for item in baostock_items.values() if item.get("success"))
    failed_items = [name for name, item in collection.items() if not item.get("success")]
    financial_success = any(collection.get(name, {}).get("success") for name in [
        "get_profit_data", "get_operation_data", "get_growth_data", "get_balance_data", "get_cash_flow_data", "get_dupont_data"
    ])
    kline_success = collection.get("get_historical_k_data", {}).get("success", False)
    stale_kline = (
        not kline_success
        or _is_stale_dated_data(collection.get("get_historical_k_data", {}).get("content", ""), current_date)
    )
    stale_news = _extract_recent_news_flag(collection.get("crawl_news", {}).get("content", ""), current_date)
    valuation_metrics_available = _has_direct_valuation_metrics(collection)
    derived_valuation = _derive_valuation(collection)
    derived_valuation_available = bool(derived_valuation.get("success"))

    blockers = []
    if baostock_success_count == 0:
        blockers.append("Baostock data collection failed completely.")
    if not financial_success:
        blockers.append("Core financial statement data is unavailable.")
    if not kline_success:
        blockers.append("Historical K-line data is unavailable.")
    elif stale_kline:
        latest_kline_date = _extract_latest_date(collection.get("get_historical_k_data", {}).get("content", ""))
        latest_label = latest_kline_date.strftime("%Y-%m-%d") if latest_kline_date else "unknown"
        blockers.append(f"Historical K-line data is stale; latest available date is {latest_label}.")
    if not valuation_metrics_available and not derived_valuation_available:
        blockers.append("Direct valuation metrics are unavailable and derived valuation could not be calculated.")
    if stale_news:
        blockers.append("News data is stale or has no verifiable recent date.")

    data_quality = {
        "success_count": sum(1 for item in collection.values() if item.get("success")),
        "baostock_success_count": baostock_success_count,
        "failed_items": failed_items,
        "stale_news": stale_news,
        "stale_kline": stale_kline,
        "baostock_available": baostock_success_count > 0,
        "financial_data_available": financial_success,
        "kline_data_available": kline_success,
        "valuation_metrics_available": valuation_metrics_available,
        "derived_valuation_available": derived_valuation_available,
    }
    analysis_blockers = {
        "block_investment_advice": bool(blockers),
        "reasons": blockers,
    }

    current_data["data_collection"] = collection
    current_data["derived_valuation"] = derived_valuation
    current_data["data_quality"] = data_quality
    current_data["analysis_blockers"] = analysis_blockers
    current_metadata["data_collection_agent_executed"] = True

    total_time = time.time() - start_time
    execution_logger.log_agent_complete(agent_name, {
        "data_quality": data_quality,
        "analysis_blockers": analysis_blockers,
        "derived_valuation": derived_valuation,
    }, total_time, True)
    logger.info(f"{SUCCESS_ICON} DataCollectionAgent: Completed serial data collection.")

    return {"data": current_data, "messages": current_messages, "metadata": current_metadata}
