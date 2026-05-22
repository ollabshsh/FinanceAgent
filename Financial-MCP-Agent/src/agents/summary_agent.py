"""
Summary Agent: Consolidates analyses from other agents into a final report.
汇总 Agent：将其他 Agent的分析结果整合成最终报告
"""
import os
import time
from typing import Dict, Any
from langchain_openai import ChatOpenAI  # 恢复OpenAI导入
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import re

from src.utils.state_definition import AgentState
from src.agents.collected_analysis import (
    build_complete_collected_report,
    build_incomplete_report,
    validate_report_content,
)
from src.utils.logging_config import setup_logger, ERROR_ICON, SUCCESS_ICON, WAIT_ICON
from src.utils.execution_logger import get_execution_logger
from dotenv import load_dotenv

# 从.env文件加载环境变量
load_dotenv(override=True)

logger = setup_logger(__name__)


def truncate_report_at_baseline_time(report_content: str, current_time_info: str) -> str:
    """
    使用正则表达式截断报告，在"分析基准时间"那一行之后停止
    
    Args:
        report_content: 完整的报告内容
        current_time_info: 当前时间信息
    
    Returns:
        截断后的报告内容
    """
    # 构建多种可能的"分析基准时间"模式
    baseline_patterns = [
        rf'分析基准时间[：:]\s*{re.escape(current_time_info)}',
        rf'分析基准时间[：:]\s*{re.escape(current_time_info)}\s*$',
        rf'基准时间[：:]\s*{re.escape(current_time_info)}',
        rf'时间基准[：:]\s*{re.escape(current_time_info)}',
        rf'分析时间[：:]\s*{re.escape(current_time_info)}',
        rf'报告时间[：:]\s*{re.escape(current_time_info)}',
        rf'生成时间[：:]\s*{re.escape(current_time_info)}',
        rf'更新时间[：:]\s*{re.escape(current_time_info)}',
        rf'数据时间[：:]\s*{re.escape(current_time_info)}',
        rf'分析基准[：:]\s*{re.escape(current_time_info)}'
    ]
    
    # 尝试匹配各种模式
    for pattern in baseline_patterns:
        match = re.search(pattern, report_content, re.MULTILINE | re.IGNORECASE)
        if match:
            # 找到匹配位置，截断到该行的末尾
            end_pos = match.end()
            
            # 查找该行的结束位置（换行符）
            line_end = report_content.find('\n', end_pos)
            if line_end == -1:
                # 如果没有换行符，说明是最后一行，直接截断
                truncated_content = report_content[:end_pos].strip()
            else:
                # 截断到该行结束
                truncated_content = report_content[:line_end].strip()
            
            logger.info(f"截断报告在'分析基准时间'行之后，截断位置: {end_pos}")
            return truncated_content
    
    # 如果没有找到匹配的模式，尝试查找包含时间信息的行
    time_patterns = [
        rf'.*{re.escape(current_time_info)}.*',
        rf'.*{re.escape(current_time_info.split()[0])}.*',  # 只匹配日期部分
        rf'.*{re.escape(current_time_info.split()[1])}.*'   # 只匹配时间部分
    ]
    
    for pattern in time_patterns:
        match = re.search(pattern, report_content, re.MULTILINE | re.IGNORECASE)
        if match:
            end_pos = match.end()
            line_end = report_content.find('\n', end_pos)
            if line_end == -1:
                truncated_content = report_content[:end_pos].strip()
            else:
                truncated_content = report_content[:line_end].strip()
            
            logger.info(f"截断报告在时间信息行之后，截断位置: {end_pos}")
            return truncated_content
    
    # 如果都没有找到，返回原始内容
    logger.warning("未找到'分析基准时间'模式，返回原始报告内容")
    return report_content


def load_finr1_model(model_path="/root/code/Finance/FinR1"):
    """加载FinR1模型"""
    logger.info(f"{WAIT_ICON} Loading FinR1 model from {model_path}...")
    
    try:
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        model.eval()
        logger.info(f"{SUCCESS_ICON} FinR1 model loaded successfully")
        return model, tokenizer
    
    except Exception as e:
        logger.error(f"{ERROR_ICON} Failed to load FinR1 model: {e}")
        raise e


def generate_report_with_finr1(model, tokenizer, prompt, max_new_tokens=5000):
    """使用FinR1模型生成报告"""
    
    try:
        # 编码输入
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        # 生成预测
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.5,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取生成的报告部分（移除输入提示）
        # 方法1：尝试通过字符串匹配移除输入提示
        if prompt in generated_text:
            report = generated_text[len(prompt):].strip()
        else:
            # 方法2：如果字符串匹配失败，尝试通过token长度来提取
            input_length = len(tokenizer.encode(prompt, return_tensors="pt")[0])
            output_length = len(outputs[0])
            
            if output_length > input_length:
                # 只保留新生成的部分
                new_tokens = outputs[0][input_length:]
                report = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            else:
                # 如果无法确定，返回完整文本但尝试清理
                report = generated_text.strip()
        
        return report
    
    except Exception as e:
        logger.error(f"{ERROR_ICON} Error generating report with FinR1: {e}")
        raise e


def get_model_choice():
    """获取模型选择，默认选择API"""
    # 可以通过环境变量控制模型选择
    model_choice = os.getenv("USE_LOCAL_MODEL", "api").lower()
    return model_choice


def _sanitize_filename_part(value: str, fallback: str) -> str:
    safe_value = str(value or "").replace(" ", "_").replace("分析", "").strip()
    safe_value = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", safe_value)
    safe_value = safe_value.strip(" ._")
    return safe_value or fallback


def _build_report_path(company_name: str, stock_code: str, user_query: str, prefix: str = "report") -> str:
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    if stock_code == "Unknown Stock" or stock_code == "Extracted from analysis":
        query_based_name = _sanitize_filename_part(user_query, "financial_analysis")
        safe_file_prefix = f"{prefix}_{query_based_name}"
    else:
        safe_company_name = _sanitize_filename_part(company_name, "company")
        if safe_company_name in ("Unknown_Company", "Extracted_from_analysis"):
            safe_company_name = _sanitize_filename_part(user_query, "company")
        clean_stock_code = _sanitize_filename_part(stock_code.replace("sh.", "").replace("sz.", ""), "stock")
        safe_file_prefix = f"{prefix}_{safe_company_name}_{clean_stock_code}"

    report_filename = f"{safe_file_prefix}_{timestamp}.md"
    reports_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))), "reports")
    os.makedirs(reports_dir, exist_ok=True)
    return os.path.join(reports_dir, report_filename)


def _save_report(report: str, company_name: str, stock_code: str, user_query: str, prefix: str = "report") -> str:
    report_path = _build_report_path(company_name, stock_code, user_query, prefix)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    return report_path


def _remove_unsupported_lines(report: str) -> str:
    """Remove unsupported claims that the final validator rejects."""
    unsupported_line_patterns = [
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
    cleaned_lines = []
    for line in report.splitlines():
        if any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in unsupported_line_patterns):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _normalize_source_phrasing(report: str) -> str:
    replacements = {
        "未引入外部数据库、实时行情或模型推演": "未引入除本次 MCP/Baostock 采集结果之外的额外数据源或模型推演",
        "未引入外部数据库或实时行情": "未引入除本次 MCP/Baostock 采集结果之外的额外数据源或实时行情",
        "未引入外部数据库": "未引入除本次 MCP/Baostock 采集结果之外的额外数据源",
        "近一个月持续下行趋势": "最近 8 个交易日走弱",
        "近一个月持续下行": "最近 8 个交易日走弱",
        "短期支撑位承压迹象显现": "近期低点继续下移",
        "短期支撑位承压": "近期低点继续下移",
        "支撑位承压迹象显现": "近期低点继续下移",
        "支撑位承压": "近期低点继续下移",
        "无公开信息显示近期发生重大经营变动、监管处罚、管理层更迭、产能事故或消费政策突变等可能冲击估值逻辑的事件": "本次未基于新闻正文验证到重大经营变动、监管处罚、管理层更迭、产能事故或消费政策突变等事件线索",
        "无公开信息显示近期发生重大经营变动": "本次未基于新闻正文验证到重大经营变动线索",
    }
    normalized = report
    for old, new in replacements.items():
        normalized = normalized.replace(old, new)
    normalized = re.sub(
        r"无公开信息显示近期发生重大([^；。\n]*)",
        r"本次未基于新闻正文验证到重大\1线索",
        normalized,
    )
    return normalized


async def summary_agent(state: AgentState) -> Dict[str, Any]:
    """
    整合基本面、技术面和估值分析的结果
    使用LLM生成最终的综合性报告
    """
    logger.info(f"{WAIT_ICON} SummaryAgent: Starting to consolidate analyses.")

    # 获取执行日志记录器，用于记录 Agent的执行过程
    execution_logger = get_execution_logger()
    agent_name = "summary_agent"

    # 从状态中提取当前数据、消息和用户查询
    current_data = state.get("data", {})
    messages = state.get("messages", [])
    user_query = current_data.get("query", "")

    # 记录 Agent开始执行，包含可用的分析类型
    execution_logger.log_agent_start(agent_name, {
        "user_query": user_query,
        "available_analyses": {
            "fundamental": "fundamental_analysis" in current_data,
            "technical": "technical_analysis" in current_data,
            "value": "value_analysis" in current_data,
            "news": "news_analysis" in current_data
        },
        "input_data_keys": list(current_data.keys())
    })

    # 记录 Agent开始时间，用于计算执行时长
    agent_start_time = time.time()

    # 获取之前 Agent的分析结果
    fundamental_analysis = current_data.get(
        "fundamental_analysis", "Not available")
    technical_analysis = current_data.get(
        "technical_analysis", "Not available")
    value_analysis = current_data.get("value_analysis", "Not available")
    news_analysis = current_data.get("news_analysis", "Not available")

    # 处理各个分析的错误信息
    errors = []
    if "fundamental_analysis_error" in current_data:
        errors.append(
            f"Fundamental Analysis Error: {current_data['fundamental_analysis_error']}")
    if "technical_analysis_error" in current_data:
        errors.append(
            f"Technical Analysis Error: {current_data['technical_analysis_error']}")
    if "value_analysis_error" in current_data:
        errors.append(
            f"Value Analysis Error: {current_data['value_analysis_error']}")
    if "news_analysis_error" in current_data:
        errors.append(
            f"News Analysis Error: {current_data['news_analysis_error']}")

    # 基本股票标识信息
    stock_code = current_data.get("stock_code", "Unknown Stock")
    company_name = current_data.get("company_name", "Unknown Company")

    try:
        # 获取模型选择
        model_choice = get_model_choice()
        logger.info(f"{WAIT_ICON} SummaryAgent: Using model choice: {model_choice}")

        # 获取当前时间信息，用于报告中的时间标注
        current_time_info = current_data.get("current_time_info", "未知时间")
        current_date = current_data.get("current_date", "未知日期")

        analysis_blockers = current_data.get("analysis_blockers", {})
        if analysis_blockers.get("block_investment_advice"):
            final_report = build_incomplete_report(current_data)
            validation = validate_report_content(final_report)
            report_path = _save_report(final_report, company_name, stock_code, user_query)

            current_data["final_report"] = final_report
            current_data["report_path"] = report_path
            current_data["summary_report_validation"] = validation
            current_data["summary_report_mode"] = "deterministic_incomplete"

            total_execution_time = time.time() - agent_start_time
            execution_logger.log_agent_complete(agent_name, {
                "final_report_length": len(final_report),
                "report_path": report_path,
                "report_preview": final_report,
                "llm_execution_time": 0,
                "total_execution_time": total_execution_time,
                "analysis_blockers": analysis_blockers,
                "data_quality": current_data.get("data_quality", {}),
                "report_mode": "deterministic_incomplete",
                "validation": validation,
            }, total_execution_time, True)

            logger.info(
                f"{SUCCESS_ICON} SummaryAgent: Incomplete report saved to {report_path}")
            return {"data": current_data, "messages": messages}

        # 准备汇总的系统提示词
        system_prompt = f"""
        你是一个专业金融分析师，负责创建全面、深入的股票分析报告。
        
        **重要时间信息：当前实际时间是 {current_time_info}**
        **分析基准日期：{current_date}**
        
        这是真实的当前时间，不是你的训练数据截止时间。请在生成报告时：
        - 基于实际当前时间来判断数据的时效性
        - 正确标注"最新"、"近期"、"历史"等时间概念
        - 在报告中明确标注分析的时间基准点为：{current_date}
        - 所有时间相关的描述都要基于这个实际日期
        
        你的任务是综合四种不同的分析结果：
        1. 基本面分析 - 关注财务报表、商业模式和公司基本面
        2. 技术分析 - 关注价格趋势、交易量模式和技术指标
        3. 估值分析 - 关注估值指标和相对价值
        4. 新闻分析 - 关注市场情绪、重要事件和媒体报道对股价的影响

        请创建一份结构清晰、内容连贯的报告，整合所有四种分析的见解。
        即使某些分析数据不完整或缺失，也请基于可用信息提供最佳的综合分析。
        只能使用下方输入中明确提供的数据，不得补充外部宏观指标、行业均值、历史分位或未计算的技术指标。

        **严格遵循以下报告格式和结构：**
        
        # [公司名称]([股票代码]) 综合分析报告
        
        ## 执行摘要
        [提供简明扼要的总体分析、数据限制和风险提示，不输出收益预测]
        
        ## 公司概况
        [简要介绍公司的业务、行业地位、主要产品或服务]
        
        ## 基本面分析
        [详细分析公司财务状况、盈利能力、成长性、资产负债情况等]
        
        ## 技术分析
        [基于已提供的最新 K 线摘要和成交数据描述趋势；必须使用技术分析输入中标明的“最新可用交易日”和“最近 N 条 K 线记录”，不要写“近一个月”，不要把表格开头日期当成最新日期；不要编造未计算的技术指标、支撑位或阻力位]
        
        ## 估值分析
        [只分析已提供或已派生的估值指标；缺失的 PB、PS、行业估值均值和历史分位只能说明不可得]
        
        ## 新闻分析
        [只基于新闻可用性和风险线索做概括；如果新闻正文未提供，只能写“本次未基于新闻正文验证到重大事件线索”，不得断言“无公开信息显示”某类事件；不要展开第三方评级、目标价或价格预测]
        
        ## 综合评估
        [分析不同分析方法之间的一致点和分歧点，提供更全面的投资视角]
        
        ## 风险因素
        [详细分析潜在的风险因素，包括市场风险、行业风险、公司特定风险等]
        
        ## 投资建议
        [直接回应原始问题，说明是否值得纳入观察或审慎考虑；不输出价格预测、收益预测、交易评级或具体配置比例]
        
        ## 附录：数据来源与限制
        [明确说明数据来源是本次 MCP/Baostock 串行采集结果与确定性派生计算；不要写“未引入外部数据库”，应写“未引入除本次 MCP/Baostock 采集结果之外的额外数据源”]

        输出必须是有效的Markdown格式，使用适当的标题、项目符号和格式。
        不要包含任何代码块标记，如```markdown或```，直接输出纯Markdown内容。
        
        使用专业的金融语言，但保持可读性。报告应该全面且深入，包含足够的细节和数据支持，
        同时聚焦于最重要的见解，帮助投资者做出决策。
        
        **重要提醒：**
        - 请在报告末尾明确标注分析基准时间：{current_time_info}
        - 基于这个实际时间来判断所有数据的时效性
        - 避免使用模糊的时间概念，要基于实际当前时间进行判断
        - 严格按照上述格式和结构生成报告，确保每个章节都有实质性内容
        - 必须直接回答用户问题“是否值得投资”，但只能给出审慎的分析结论，不能给出目标价、收益预测、交易评级或具体配置比例
        - 禁止提及或使用：国债收益率、沪深300股息率、历史PE分位、行业估值均值数值、MACD、RSI、KDJ、BOLL
        - 技术分析必须以 TECHNICAL ANALYSIS 中的 K 线数据范围、最新可用交易日和最近 N 条记录为准，不得声称技术数据只到较早的截断行，不得把最近 8 个交易日表述成近一个月
        - 未计算支撑位或阻力位时，不得写支撑位、阻力位或承压；只能描述价格、低点、高点、成交量和换手率的事实变化
        - 新闻正文未提供时，不得断言没有公开事件；只能写本次未基于新闻正文验证到相关重大事件线索
        - 数据来源表述必须承认本次使用了 MCP/Baostock 采集结果，不得写“未引入外部数据库”
        
        如果某些分析数据不完整或有错误，请在报告中明确说明，并尽可能基于可用信息提供有价值的分析。
        """

        # 准备汇总提示词
        user_prompt = f"""
        Please create a comprehensive analysis report for {company_name} ({stock_code}) based on the following analyses.
        
        Original user query: {user_query}
        
        FUNDAMENTAL ANALYSIS:
        {fundamental_analysis}
        
        TECHNICAL ANALYSIS:
        {technical_analysis}
        
        VALUE ANALYSIS:
        {value_analysis}
        
        NEWS ANALYSIS:
        {news_analysis}
        
        {"ANALYSIS ISSUES:" if errors else ""}
        {". ".join(errors) if errors else ""}
        
        IMPORTANT: Your output MUST be in valid Markdown format with proper headings, bullet points, 
        and formatting. Do not include target prices, return forecasts, trading ratings, or position sizing.
        Do not mention government bond yield, CSI 300 dividend yield, historical PE percentile, numeric industry valuation averages, MACD, RSI, KDJ, or BOLL.
        Do not write support/resistance levels unless they are explicitly calculated in the input. Do not describe the latest 8 trading days as one month. If news article text is not provided, say only that this run did not verify major event clues from news text.
        In the appendix, say the report is based on this run's MCP/Baostock collection and derived calculations; do not say no external database was used.
        
        DO NOT include any code block markers like ```markdown or ``` in your output.
        Just write pure Markdown content directly.
        """

        # 根据模型选择决定使用哪种方式生成报告
        if model_choice == "local":
            # 使用本地FinR1模型
            logger.info(f"{WAIT_ICON} SummaryAgent: Using local FinR1 model...")
            
            # 记录模型配置信息
            model_config = {
                "model": "FinR1",
                "temperature": 0.5,
                "max_tokens": 5000,
                "model_path": "/root/code/Finance/FinR1"
            }

            # 加载FinR1模型
            model, tokenizer = load_finr1_model()

            # 组合完整的提示词
            full_prompt = f"{system_prompt}\n\n{user_prompt}"

            # 记录LLM交互开始时间
            llm_start_time = time.time()

            # 使用FinR1模型生成最终报告
            final_report = generate_report_with_finr1(model, tokenizer, full_prompt)

            # 记录LLM交互执行时间
            llm_execution_time = time.time() - llm_start_time

        else:
            # 默认使用API接口
            logger.info(f"{WAIT_ICON} SummaryAgent: Using OpenAI API...")
            
            # 创建OpenAI模型（使用直接API调用，而不是ReAct框架进行汇总）
            api_key = os.getenv("OPENAI_COMPATIBLE_API_KEY")
            base_url = os.getenv("OPENAI_COMPATIBLE_BASE_URL")
            model_name = os.getenv("OPENAI_COMPATIBLE_MODEL")

            # 验证必要的环境变量是否存在
            if not all([api_key, base_url, model_name]):
                logger.error(
                    f"{ERROR_ICON} SummaryAgent: Missing OpenAI environment variables.")
                current_data["summary_error"] = "Missing OpenAI environment variables."

                # 记录 Agent执行失败
                execution_logger.log_agent_complete(agent_name, current_data, time.time(
                ) - agent_start_time, False, "Missing OpenAI environment variables")

                return {"data": current_data, "messages": messages}

            # 记录模型配置信息
            model_config = {
                "model": model_name,
                "temperature": 0.5,
                "max_tokens": 5000,
                "api_base": base_url
            }

            # 准备汇总提示词消息列表
            summary_prompt_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            # 使用ChatOpenAI模型
            logger.info(f"{WAIT_ICON} SummaryAgent: Creating ChatOpenAI with model {model_name}")
            llm = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=0.5,  # 提高温度以增加创造性和更自然的表达
                max_tokens=5000   # 增大输出长度以生成更详细的综合报告
            )

            # 记录LLM交互开始时间
            llm_start_time = time.time()

            # 调用LLM生成最终报告
            llm_message = await llm.ainvoke(summary_prompt_messages)
            final_report = llm_message.content

            # 记录LLM交互执行时间
            llm_execution_time = time.time() - llm_start_time

        # 记录LLM交互详情，用于后续分析和优化
        execution_logger.log_llm_interaction(
            agent_name=agent_name,
            interaction_type="summary_generation",
            input_messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            output_content=final_report,
            model_config=model_config,
            execution_time=llm_execution_time
        )

        # 移除任何可能出现的markdown代码块标记
        final_report = final_report.replace(
            "```markdown", "").replace("```", "").strip()
        final_report = _normalize_source_phrasing(final_report)
        
        # 使用正则表达式截断"分析基准时间"那一行之后的内容
        final_report = truncate_report_at_baseline_time(final_report, current_time_info)

        validation = validate_report_content(final_report)
        if not validation["passed"]:
            logger.warning(
                "SummaryAgent: LLM report validation failed: %s",
                validation["violations"],
            )
            cleaned_report = _remove_unsupported_lines(final_report)
            cleaned_validation = validate_report_content(cleaned_report)
            if cleaned_validation["passed"]:
                final_report = cleaned_report
                validation = cleaned_validation
                current_data["summary_report_mode"] = "llm_summary_sanitized"
                logger.info("SummaryAgent: Removed unsupported LLM lines and kept sanitized report.")
            elif current_data.get("data_collection"):
                final_report = build_complete_collected_report(current_data)
                current_data["summary_report_mode"] = "deterministic_validation_fallback"
                validation = validate_report_content(final_report)
            current_data["summary_report_validation"] = validation

        logger.info(
            f"{SUCCESS_ICON} SummaryAgent: Final report generated for {company_name} ({stock_code}).")
        logger.debug(f"Final report preview: {final_report[:300]}...")

        report_path = _save_report(final_report, company_name, stock_code, user_query)

        logger.info(
            f"{SUCCESS_ICON} SummaryAgent: Report saved to {report_path}")

        # 返回更新后的状态，包含最终报告
        current_data["final_report"] = final_report
        current_data["report_path"] = report_path
        current_data["summary_report_mode"] = current_data.get("summary_report_mode", "llm_summary")
        current_data["summary_report_validation"] = validation

        # 记录 Agent执行成功
        total_execution_time = time.time() - agent_start_time
        execution_logger.log_agent_complete(agent_name, {
            "final_report_length": len(final_report),
            "report_path": report_path,
            "report_preview": final_report,
            "llm_execution_time": llm_execution_time,
            "total_execution_time": total_execution_time,
            "report_mode": current_data.get("summary_report_mode"),
            "validation": validation,
        }, total_execution_time, True)

        return {"data": current_data, "messages": messages}

    except Exception as e:
        logger.error(
            f"{ERROR_ICON} SummaryAgent: Error generating final report: {e}", exc_info=True)
        current_data["summary_error"] = f"Error generating final report: {e}"

        # 即使出现错误也创建最小化的报告
        error_report = f"""
        # Analysis Report for {company_name} ({stock_code})
        
        **Error encountered during report generation**: {e}
        
        ## Available Analysis Fragments:
        
        - Fundamental Analysis: {"Available" if fundamental_analysis != "Not available" else "Not available"}
        - Technical Analysis: {"Available" if technical_analysis != "Not available" else "Not available"}
        - Value Analysis: {"Available" if value_analysis != "Not available" else "Not available"}
        - News Analysis: {"Available" if news_analysis != "Not available" else "Not available"}
        
        Please review the individual analyses directly for more information.
        """
        current_data["final_report"] = error_report

        report_path = _save_report(error_report, company_name, stock_code, user_query, prefix="error_report")

        logger.info(
            f"{ERROR_ICON} SummaryAgent: Error report saved to {report_path}")
        current_data["report_path"] = report_path

        # 记录 Agent执行失败
        execution_logger.log_agent_complete(
            agent_name, current_data, time.time() - agent_start_time, False, str(e))

        return {"data": current_data, "messages": messages}


# 本地测试函数
async def test_summary_agent():
    """汇总 Agent的测试函数"""
    from src.utils.state_definition import AgentState

    # 用于测试的示例状态，包含模拟分析结果
    test_state = AgentState(
        messages=[],
        data={
            "query": "分析嘉友国际",
            "stock_code": "603871",
            "company_name": "嘉友国际",
            "fundamental_analysis": "嘉友国际基本面分析：公司主营业务为跨境物流、供应链贸易以及供应链增值服务。财务状况良好，负债率较低，现金流充裕。近年来业绩稳步增长，毛利率保持在行业较高水平。",
            "technical_analysis": "嘉友国际技术分析：短期内股价处于上升通道，突破了200日均线。成交量有所放大，但仍需更多数据确认。",
            "value_analysis": "嘉友国际估值分析：当前市盈率为15倍，低于行业平均水平。市净率为1.8倍，处于合理区间。与同行业公司相比，嘉友国际的估值较为合理，具有一定的投资价值。",
            "news_analysis": "嘉友国际新闻分析：近期公司发布了2023年业绩预告，预计净利润同比增长15-25%。同时，公司宣布与多家国际物流企业达成战略合作，市场反应积极。"
        },
        metadata={}
    )

    # 运行 Agent并输出结果
    result = await summary_agent(test_state)
    print("Summary Report:")
    print(result.get("data", {}).get("final_report", "No report generated"))
    print(
        f"Report saved to: {result.get('data', {}).get('report_path', 'Not saved')}")

    return result

if __name__ == "__main__":
    import asyncio
    asyncio.run(test_summary_agent())
