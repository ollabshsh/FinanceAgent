"""Conservative renderers for pre-collected data."""

import re
from typing import Any, Dict, List


FORBIDDEN_REPORT_PATTERNS = [
    r"目标价",
    r"目标价格",
    r"年化",
    r"强烈推荐",
    r"买入评级",
    r"卖出评级",
    r"买入建议",
    r"卖出建议",
    r"仓位",
    r"\bMACD\b",
    r"\bRSI\b",
    r"\bKDJ\b",
    r"\bBOLL\b",
    r"国债收益率",
    r"沪深300股息率",
    r"历史PE分位",
    r"行业估值均值[^\n：:]*[0-9]",
]


def validate_report_content(report: str) -> Dict[str, Any]:
    """Return whether a final report contains unsupported investment claims."""
    violations: List[str] = []
    for pattern in FORBIDDEN_REPORT_PATTERNS:
        if re.search(pattern, report, flags=re.IGNORECASE):
            violations.append(pattern)
    return {
        "passed": not violations,
        "violations": violations,
    }


def _format_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "数据不可得"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "数据不可得"


def _format_percent(value: Any, digits: int = 2) -> str:
    if value is None:
        return "数据不可得"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "数据不可得"


def _render_derived_valuation(data: Dict[str, Any]) -> str:
    derived = data.get("derived_valuation", {})
    if not derived.get("success"):
        missing = ", ".join(derived.get("missing_inputs", [])) or "unknown"
        return f"""### 派生估值说明
状态：不可用
缺失输入：{missing}
PB、PS、行业估值均值：数据不可得"""

    market_cap_yuan = derived.get("market_cap")
    market_cap_billion = market_cap_yuan / 100000000 if market_cap_yuan is not None else None
    unavailable = "、".join(derived.get("unavailable_metrics", [])) or "无"
    return f"""### 派生估值说明
状态：可用
最新可用收盘价：{_format_number(derived.get("latest_close"))} 元（{derived.get("latest_close_date") or "日期不可得"}）
总股本：{_format_number(derived.get("total_share"), 0)} 股
TTM EPS：{_format_number(derived.get("eps_ttm"))} 元
派生总市值：{_format_number(market_cap_billion)} 亿元
派生 PE(TTM)：{_format_number(derived.get("pe_ttm"))} 倍
年度每股现金分红：{_format_number(derived.get("dividend_per_share"))} 元（{derived.get("dividend_year") or "年度不可得"}）
派生股息率：{_format_percent(derived.get("dividend_yield"))}
不可得字段：{unavailable}
说明：上述 PE、总市值、股息率由已采集数据确定性推导；PB、PS、行业估值均值没有可靠输入，不进行推导。"""


def _status_line(collection: Dict[str, Any], key: str) -> str:
    item = collection.get(key, {})
    if item.get("success"):
        content = str(item.get("content", "")).strip()
        preview = _preview_content(content)
        return f"### {key}\n状态：成功\n\n{preview}"
    return f"### {key}\n状态：失败\n错误：{item.get('error') or '数据不可得'}"


def _preview_content(content: str, max_lines: int = 14, max_chars: int = 1200) -> str:
    """Return a readable preview without cutting Markdown tables mid-row."""
    if not content:
        return ""
    lines = content.splitlines()
    selected_lines = lines[:max_lines]
    preview = "\n".join(selected_lines).strip()
    if len(preview) > max_chars:
        preview = preview[:max_chars].rsplit("\n", 1)[0].strip()
    if len(lines) > len(selected_lines) or len(content) > len(preview):
        preview += "\n\n..."
    return preview


def _split_markdown_row(line: str) -> List[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _parse_markdown_table(text: str) -> List[Dict[str, str]]:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip().startswith("|")]
    rows: List[Dict[str, str]] = []
    for index in range(len(lines) - 2):
        header = _split_markdown_row(lines[index])
        separator = _split_markdown_row(lines[index + 1])
        if not header or not separator:
            continue
        if not all(set(cell.replace(" ", "")) <= {"-", ":"} for cell in separator):
            continue
        for row_line in lines[index + 2:]:
            cells = _split_markdown_row(row_line)
            if len(cells) != len(header):
                break
            rows.append(dict(zip(header, cells)))
        if rows:
            return rows
    return rows


def _render_recent_kline_summary(content: str, rows_to_show: int = 8) -> str:
    rows = [row for row in _parse_markdown_table(content) if row.get("date")]
    rows.sort(key=lambda row: row.get("date", ""))
    if not rows:
        return _preview_content(content, max_lines=18, max_chars=1800)

    first_row = rows[0]
    latest_row = rows[-1]
    recent_rows = rows[-rows_to_show:]
    columns = ["date", "open", "high", "low", "close", "volume", "turn", "pctChg"]
    available_columns = [col for col in columns if col in latest_row]

    header = "| " + " | ".join(available_columns) + " |"
    separator = "| " + " | ".join("---" for _ in available_columns) + " |"
    body = "\n".join(
        "| " + " | ".join(row.get(col, "") for col in available_columns) + " |"
        for row in recent_rows
    )

    latest_close = latest_row.get("close") or "数据不可得"
    first_date = first_row.get("date") or "日期不可得"
    latest_date = latest_row.get("date") or "日期不可得"
    return "\n\n".join([
        f"K 线数据范围：{first_date} 至 {latest_date}，共 {len(rows)} 条记录。",
        f"最新可用交易日：{latest_date}，最新收盘价：{latest_close} 元。",
        f"以下为最近 {len(recent_rows)} 条 K 线记录，供判断近期走势使用：",
        "\n".join([header, separator, body]),
    ])


def render_fundamental_analysis(data: Dict[str, Any]) -> str:
    collection = data.get("data_collection", {})
    quality = data.get("data_quality", {})
    parts = [
        "## 基本面分析（基于串行数据采集）",
        "本节只使用数据采集节点已返回的数据，不再调用 Baostock 或其他工具。",
        _status_line(collection, "get_stock_basic_info"),
        _status_line(collection, "get_stock_industry"),
        _status_line(collection, "get_profit_data"),
        _status_line(collection, "get_growth_data"),
        _status_line(collection, "get_operation_data"),
        _status_line(collection, "get_balance_data"),
        _status_line(collection, "get_cash_flow_data"),
        _status_line(collection, "get_dupont_data"),
        _status_line(collection, "get_dividend_data"),
    ]
    if not quality.get("financial_data_available"):
        parts.append("结论：核心财务报表数据不可得，无法给出可靠基本面结论。")
    return "\n\n".join(parts)


def render_value_analysis(data: Dict[str, Any]) -> str:
    collection = data.get("data_collection", {})
    quality = data.get("data_quality", {})
    parts = [
        "## 估值分析（基于串行数据采集）",
        "本节只使用已采集数据。若 PE/PB/PS、市值、股息率或行业估值均值没有被明确返回，则标记为数据不可得。",
        _render_derived_valuation(data),
        _status_line(collection, "get_historical_k_data"),
        _status_line(collection, "get_dividend_data"),
        _status_line(collection, "get_profit_data"),
        _status_line(collection, "get_stock_industry"),
    ]
    if (not quality.get("kline_data_available")
            or quality.get("stale_kline")
            or not quality.get("financial_data_available")
            or not quality.get("derived_valuation_available")):
        parts.append("结论：关键估值输入不足，无法计算可靠估值、价格预测、股息率或安全边际。")
    return "\n\n".join(parts)


def render_technical_analysis(data: Dict[str, Any]) -> str:
    collection = data.get("data_collection", {})
    item = collection.get("get_historical_k_data", {})
    if not item.get("success"):
        return "## 技术分析\n历史 K 线数据不可得，技术分析不可用；未计算任何交易指标、支撑位或阻力位。"
    if data.get("data_quality", {}).get("stale_kline"):
        return "\n\n".join([
            "## 技术分析（K 线数据过期）",
            "已获取历史 K 线数据，但最新日期超过 30 天时效门槛，不能用于当前技术面判断或交易建议。",
            _render_recent_kline_summary(str(item.get("content", ""))),
        ])
    return "\n\n".join([
        "## 技术分析（基于串行采集的 K 线数据）",
        "已获取历史 K 线数据。以下摘要优先展示最新交易日和最近记录，未调用 ReAct 或额外工具：",
        _render_recent_kline_summary(str(item.get("content", ""))),
        "结论：可基于上述最近 K 线数据描述价格和成交变化；本轮不生成未经计算验证的交易建议。",
    ])


def render_news_analysis(data: Dict[str, Any]) -> str:
    collection = data.get("data_collection", {})
    quality = data.get("data_quality", {})
    item = collection.get("crawl_news", {})
    if not item.get("success"):
        return "## 新闻分析\n新闻数据不可得，无法进行新闻情绪或风险分析。"
    if data.get("analysis_blockers", {}).get("block_investment_advice"):
        return "\n".join([
            "## 新闻分析",
            "新闻数据已采集，但本次存在数据质量阻断条件。",
            "为避免把第三方评级、价格预测或页面摘要误用为系统投资结论，阻断模式下不展开原始新闻片段。",
            "新闻数据不得作为正向投资建议依据。",
        ])
    stale = quality.get("stale_news", False)
    prefix = "## 新闻分析\n"
    if stale:
        prefix += "新闻数据已过期或缺少可验证的近期日期，不得作为正向投资建议依据。\n\n"
    else:
        prefix += "新闻数据通过时效性检查。\n\n"
    return prefix + "\n".join([
        "新闻数据已采集，但本节不展开第三方页面中的评级或价格预测摘要。",
        "新闻内容可作为风险和事件线索，不作为系统投资结论的直接依据。",
    ])


def build_incomplete_report(data: Dict[str, Any]) -> str:
    company_name = data.get("company_name", "Unknown Company")
    stock_code = data.get("stock_code", "Unknown Stock")
    current_time_info = data.get("current_time_info", "未知时间")
    quality = data.get("data_quality", {})
    blockers = data.get("analysis_blockers", {})
    reasons = blockers.get("reasons", [])

    reason_lines = "\n".join(f"- {reason}" for reason in reasons) or "- 关键数据质量未通过。"
    failed_lines = "\n".join(f"- {item}" for item in quality.get("failed_items", [])) or "- 无"

    return f"""# {company_name}({stock_code}) 分析报告：数据不完整，无法给出投资建议

## 执行摘要
本次分析未通过数据质量检查，不能生成价格预测、收益预测、交易评级或明确推荐结论。

## 阻断原因
{reason_lines}

## 数据采集质量
- 总成功项：{quality.get('success_count', 0)}
- Baostock 成功项：{quality.get('baostock_success_count', 0)}
- Baostock 可用：{quality.get('baostock_available', False)}
- 财务数据可用：{quality.get('financial_data_available', False)}
- K 线数据可用：{quality.get('kline_data_available', False)}
- K 线数据过期：{quality.get('stale_kline', False)}
- 直接估值指标可用：{quality.get('valuation_metrics_available', False)}
- 派生估值可用：{quality.get('derived_valuation_available', False)}
- 新闻过期或不可验证：{quality.get('stale_news', False)}

## 失败的数据项
{failed_lines}

## 可用信息摘要
{render_fundamental_analysis(data)}

{render_technical_analysis(data)}

{render_value_analysis(data)}

{render_news_analysis(data)}

## 结论
由于核心数据缺失或新闻时效性不达标，本次只能输出故障说明和可用数据摘要。请在 Baostock 数据源稳定、新闻源返回近期数据后重新运行。

**分析基准时间：{current_time_info}**
"""


def build_complete_collected_report(data: Dict[str, Any]) -> str:
    """Build a deterministic final report from collected data only."""
    company_name = data.get("company_name", "Unknown Company")
    stock_code = data.get("stock_code", "Unknown Stock")
    current_time_info = data.get("current_time_info", "未知时间")
    quality = data.get("data_quality", {})
    derived = data.get("derived_valuation", {})
    collection = data.get("data_collection", {})

    if not derived.get("success"):
        return build_incomplete_report(data)

    market_cap_yuan = derived.get("market_cap")
    market_cap_billion = market_cap_yuan / 100000000 if market_cap_yuan is not None else None
    failed_lines = "\n".join(f"- {item}" for item in quality.get("failed_items", [])) or "- 无"

    basic_status = "成功" if collection.get("get_stock_basic_info", {}).get("success") else "不可用"
    industry_status = "成功" if collection.get("get_stock_industry", {}).get("success") else "不可用"
    financial_status = "可用" if quality.get("financial_data_available") else "不可用"
    kline_status = "可用" if quality.get("kline_data_available") and not quality.get("stale_kline") else "不可用或过期"
    news_status = "可用" if collection.get("crawl_news", {}).get("success") and not quality.get("stale_news") else "不可用或过期"

    return f"""# {company_name}({stock_code}) 综合分析报告

## 执行摘要
本报告基于 Baostock 串行采集与确定性派生估值生成，不调用 LLM 自由汇总，不构成证券买卖建议。

本次数据采集整体可用：Baostock 可用性为 {quality.get('baostock_available', False)}，财务数据为 {financial_status}，K 线数据为 {kline_status}，新闻数据为 {news_status}。估值部分使用已采集的收盘价、TTM EPS、总股本和分红数据做确定性推导；PB/PS 数据不可得，行业估值均值数据不可得。

审慎结论：当前可以形成有限分析和长期跟踪视角，但不输出交易评级、价格预测、收益预测或具体配置比例。是否投资需结合个人风险承受能力、投资期限和独立复核后的最新市场信息。

## 数据质量
- 总成功项：{quality.get('success_count', 0)}
- Baostock 成功项：{quality.get('baostock_success_count', 0)}
- Baostock 可用：{quality.get('baostock_available', False)}
- 财务数据可用：{quality.get('financial_data_available', False)}
- K 线数据可用：{quality.get('kline_data_available', False)}
- K 线数据过期：{quality.get('stale_kline', False)}
- 新闻过期或不可验证：{quality.get('stale_news', False)}
- 直接估值指标可用：{quality.get('valuation_metrics_available', False)}
- 派生估值可用：{quality.get('derived_valuation_available', False)}
- 失败数据项：
{failed_lines}

## 公司与数据概况
- 公司基础信息采集状态：{basic_status}
- 行业信息采集状态：{industry_status}
- 最新可用收盘价：{_format_number(derived.get('latest_close'))} 元（{derived.get('latest_close_date') or '日期不可得'}）
- TTM EPS：{_format_number(derived.get('eps_ttm'))} 元
- 总股本：{_format_number(derived.get('total_share'), 0)} 股

## 派生估值说明
- 派生总市值：{_format_number(market_cap_billion)} 亿元
- 派生 PE(TTM)：{_format_number(derived.get('pe_ttm'))} 倍
- 年度每股现金分红：{_format_number(derived.get('dividend_per_share'))} 元（{derived.get('dividend_year') or '年度不可得'}）
- 派生股息率：{_format_percent(derived.get('dividend_yield'))}
- PB/PS 数据不可得；行业估值均值数据不可得。

上述 PE、市值和股息率均来自确定性计算：收盘价来自 K 线数据，TTM EPS 和总股本来自利润数据，每股现金分红来自分红数据。未采集到可靠输入的指标不做推断。

{render_fundamental_analysis(data)}

{render_technical_analysis(data)}

{render_value_analysis(data)}

{render_news_analysis(data)}

## 综合判断
本次报告可以确认数据链路已完成串行采集，并能基于可用数据推导部分估值指标。由于 PB、PS、行业估值均值等输入不可得，报告不进行相对估值扩展，也不使用第三方新闻页面中的评级或价格预测作为系统结论。

可采用的审慎表述是：该股票可作为长期跟踪标的，后续需要结合更新后的财务披露、价格数据、新闻时效和个人风险承受能力再做独立判断。

## 风险提示
- 数据源风险：Baostock 或新闻源返回字段可能变化，需以日志中的采集状态为准。
- 指标缺失风险：PB、PS、行业估值均值不可得，无法完成完整横向估值比较。
- 市场风险：股票价格可能受市场流动性、公司经营、政策和投资者情绪影响。
- 本报告不构成证券买卖建议，不提供价格预测、收益预测、交易评级或配置比例。

**分析基准时间：{current_time_info}**
"""
