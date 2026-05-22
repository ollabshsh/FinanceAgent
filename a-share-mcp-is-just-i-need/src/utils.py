# 工具函数，包括Baostock登录上下文管理器和日志设置
import baostock as bs
import os
import sys
import logging
import pandas as pd
import io
import threading
from contextlib import contextmanager, redirect_stdout
from typing import List, Optional, Callable, Any
from .data_source_interface import LoginError, DataSourceError, NoDataFoundError

BAOSTOCK_NOT_LOGGED_IN_CODE = "10001001"

# --- 日志设置 ---
def setup_logging(level=logging.INFO):
    """配置应用程序的基本日志记录"""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    # 可选地静音依赖项的日志，如果它们太冗长的话
    # logging.getLogger("mcp").setLevel(logging.WARNING)

# 获取此模块的日志记录器实例（可选，但这是好习惯）
logger = logging.getLogger(__name__)

# --- Baostock 线程安全登录管理器 ---
class BaostockSessionManager:
    """
    线程安全的 Baostock 进程级会话管理器。

    Baostock 使用进程内全局登录态。MCP 场景中多个工具并发调用时，如果每次
    查询结束都 logout，其他正在执行的查询会看到 "10001001 用户未登录"。
    因此这里采用常驻登录：首次使用时登录，进程退出时统一登出。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._logged_in = False

    def _call_silently(self, func):
        f = io.StringIO()
        try:
            with redirect_stdout(f):
                return func()
        except (OSError, IOError) as e:
            logger.warning(f"Failed to redirect stdout, trying direct call: {e}")
            return func()

    def ensure_logged_in(self, force: bool = False):
        """确保 Baostock 已登录；force=True 时先登出再重登。"""
        with self._lock:
            if force and self._logged_in:
                logger.warning("Forcing Baostock relogin.")
                self._call_silently(bs.logout)
                self._logged_in = False

            if not force and self._logged_in:
                logger.debug("Baostock already logged in, reusing session.")
                return

            logger.debug("Attempting Baostock login...")
            lg = self._call_silently(bs.login)
            logger.debug(f"Login result: code={lg.error_code}, msg={lg.error_msg}")

            if lg.error_code != '0':
                logger.error(f"Baostock login failed: {lg.error_msg}")
                raise LoginError(f"Baostock login failed: {lg.error_msg}")

            self._logged_in = True
            logger.info("Baostock login successful.")

    def close(self):
        """进程退出时关闭 Baostock 会话。"""
        with self._lock:
            if self._logged_in:
                logger.debug("Attempting Baostock logout...")
                self._call_silently(bs.logout)
                self._logged_in = False
                logger.info("Baostock logout successful.")


_session_manager = BaostockSessionManager()
_baostock_query_lock = threading.RLock()


# --- Baostock上下文管理器 ---
@contextmanager
def baostock_login_context():
    """
    上下文管理器，确保 Baostock 登录态并串行化查询。

    不在工具调用结束时登出，避免并发 Agent/工具互相清掉全局登录态。
    """
    with _baostock_query_lock:
        _session_manager.ensure_logged_in()
        try:
            yield
        finally:
            # Baostock 登录态保留到 MCP 进程退出时统一清理。
            pass


def initialize_baostock_session():
    """在 MCP 服务启动时预热 Baostock 登录态。"""
    _session_manager.ensure_logged_in()


def close_baostock_session():
    """在 MCP 服务退出时关闭 Baostock 登录态。"""
    _session_manager.close()


def is_baostock_not_logged_in(rs: Any) -> bool:
    """判断 Baostock 返回对象是否表示登录态丢失。"""
    return getattr(rs, "error_code", None) == BAOSTOCK_NOT_LOGGED_IN_CODE


def _raise_baostock_error(rs: Any, data_type_name: str):
    """将 Baostock 非成功响应转换为稳定的业务异常。"""
    error_code = getattr(rs, "error_code", "")
    error_msg = getattr(rs, "error_msg", "")

    if is_baostock_not_logged_in(rs):
        raise LoginError("Baostock session unavailable after relogin")

    logger.error(
        f"Baostock API error ({data_type_name}): {error_msg} (code: {error_code})")

    if "no record found" in error_msg.lower() or error_code == '10002':
        raise NoDataFoundError(
            f"No {data_type_name} data found for the specified criteria. Baostock msg: {error_msg}")

    raise DataSourceError(
        f"Baostock API error fetching {data_type_name} data: {error_msg} (code: {error_code})")


def execute_baostock_query_to_df(
    bs_query_func: Callable,
    data_type_name: str,
    *args,
    **kwargs
) -> pd.DataFrame:
    """
    串行执行 Baostock 查询并在同一把锁内完整消费结果集。

    Baostock 的登录态和 ResultData 都依赖进程内全局状态，因此必须把
    login/query/retry/rs.next()/DataFrame 构造放在同一个临界区内。
    """
    with _baostock_query_lock:
        _session_manager.ensure_logged_in()
        rs = bs_query_func(*args, **kwargs)

        if is_baostock_not_logged_in(rs):
            logger.warning(
                "Baostock session expired during query; relogging and retrying once.")
            _session_manager.ensure_logged_in(force=True)
            rs = bs_query_func(*args, **kwargs)

            if is_baostock_not_logged_in(rs):
                logger.error("Baostock session unavailable after relogin.")
                raise LoginError("Baostock session unavailable after relogin")

        if rs.error_code != '0':
            _raise_baostock_error(rs, data_type_name)

        data_list = []
        while rs.next():
            data_list.append(rs.get_row_data())

        if not data_list:
            logger.warning(
                f"No {data_type_name} data found for the specified criteria (empty result set).")
            raise NoDataFoundError(
                f"No {data_type_name} data found for the specified criteria (empty result set).")

        result_df = pd.DataFrame(data_list, columns=rs.fields)
        logger.info(f"Retrieved {len(result_df)} {data_type_name} records.")
        return result_df

# --- 通用数据获取函数 ---

def fetch_financial_data(
    bs_query_func: Callable,
    data_type_name: str,
    code: str,
    year: str,
    quarter: int,
    **kwargs
) -> pd.DataFrame:
    """
    通用的财务数据获取函数
    
    参数:
        bs_query_func: Baostock的具体查询函数
        data_type_name: 数据类型名称，用于日志记录和错误信息
        code: 股票代码（如"sz.000001"）
        year: 年份（如"2023"）
        quarter: 季度（1-4）
        **kwargs: 额外参数
        
    返回:
        包含财务数据的pandas DataFrame
        
    异常:
        LoginError: 登录失败
        NoDataFoundError: 未找到数据
        DataSourceError: 数据源错误
    """
    logger.info(
        f"Fetching {data_type_name} data for {code}, year={year}, quarter={quarter}")
    
    try:
        result_df = execute_baostock_query_to_df(
            bs_query_func,
            data_type_name,
            code=code,
            year=year,
            quarter=quarter,
            **kwargs
        )
        logger.info(
            f"Retrieved {len(result_df)} {data_type_name} records for {code}, {year}Q{quarter}.")
        return result_df

    except (LoginError, NoDataFoundError, DataSourceError, ValueError) as e:
        # 已知异常直接重新抛出，不做额外处理
        logger.warning(
            f"Caught known error fetching {data_type_name} data for {code}: {type(e).__name__}")
        raise e
    except Exception as e:
        # 未预期的异常，记录详细信息并包装为DataSourceError
        logger.exception(
            f"Unexpected error fetching {data_type_name} data for {code}: {e}")
        raise DataSourceError(
            f"Unexpected error fetching {data_type_name} data: {e}")


def fetch_index_constituent_data(
    bs_query_func: Callable,
    index_name: str,
    date: Optional[str] = None,
    **kwargs
) -> pd.DataFrame:
    """
    通用的指数成分股数据获取函数
    
    参数:
        bs_query_func: Baostock的具体指数查询函数
        index_name: 指数名称，用于日志记录和错误信息
        date: 查询日期，可选参数，默认获取最新数据
        **kwargs: 额外参数
        
    返回:
        包含指数成分股信息的pandas DataFrame
        
    异常:
        LoginError: 登录失败
        NoDataFoundError: 未找到数据
        DataSourceError: 数据源错误
    """
    logger.info(
        f"Fetching {index_name} constituents for date={date or 'latest'}")
    
    try:
        result_df = execute_baostock_query_to_df(
            bs_query_func,
            f"{index_name} Constituents",
            date=date,
            **kwargs
        )
        logger.info(
            f"Retrieved {len(result_df)} {index_name} constituents for date {date or 'latest'}.")
        return result_df

    except (LoginError, NoDataFoundError, DataSourceError, ValueError) as e:
        # 已知异常直接重新抛出，不做额外处理
        logger.warning(
            f"Caught known error fetching {index_name} constituents for date {date}: {type(e).__name__}")
        raise e
    except Exception as e:
        # 未预期的异常，记录详细信息并包装为DataSourceError
        logger.exception(
            f"Unexpected error fetching {index_name} constituents for date {date}: {e}")
        raise DataSourceError(
            f"Unexpected error fetching {index_name} constituents for date {date}: {e}")


def fetch_macro_data(
    bs_query_func: Callable,
    data_type_name: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    **kwargs
) -> pd.DataFrame:
    """
    通用的宏观经济数据获取函数
    
    参数:
        bs_query_func: Baostock的具体宏观数据查询函数
        data_type_name: 数据类型名称，用于日志记录和错误信息
        start_date: 查询开始日期，可选参数，使用默认范围
        end_date: 查询结束日期，可选参数，使用默认范围
        **kwargs: 额外参数，如yearType等，支持不同API的特殊需求
        
    返回:
        包含宏观经济数据的pandas DataFrame
        
    异常:
        LoginError: 登录失败
        NoDataFoundError: 未找到数据
        DataSourceError: 数据源错误
    """
    # 构建日志消息，显示查询时间范围和额外参数
    date_range_log = f"from {start_date or 'default'} to {end_date or 'default'}"
    kwargs_log = f", extra_args={kwargs}" if kwargs else ""
    logger.info(f"Fetching {data_type_name} data {date_range_log}{kwargs_log}")
    
    try:
        result_df = execute_baostock_query_to_df(
            bs_query_func,
            data_type_name,
            start_date=start_date,
            end_date=end_date,
            **kwargs
        )
        logger.info(
            f"Retrieved {len(result_df)} {data_type_name} records.")
        return result_df

    except (LoginError, NoDataFoundError, DataSourceError, ValueError) as e:
        # 已知异常直接重新抛出，不做额外处理
        logger.warning(
            f"Caught known error fetching {data_type_name} data: {type(e).__name__}")
        raise e
    except Exception as e:
        # 未预期的异常，记录详细信息并包装为DataSourceError
        logger.exception(
            f"Unexpected error fetching {data_type_name} data: {e}")
        raise DataSourceError(
            f"Unexpected error fetching {data_type_name} data: {e}")


def fetch_generic_data(
    bs_query_func: Callable,
    data_type_name: str,
    **kwargs
) -> pd.DataFrame:
    """
    通用的数据获取函数，适用于各种Baostock API调用
    
    参数:
        bs_query_func: Baostock的具体查询函数
        data_type_name: 数据类型名称，用于日志记录和错误信息
        **kwargs: 传递给查询函数的参数
        
    返回:
        包含数据的pandas DataFrame
        
    异常:
        LoginError: 登录失败
        NoDataFoundError: 未找到数据
        DataSourceError: 数据源错误
    """
    # 构建日志消息
    kwargs_log = f" with args: {kwargs}" if kwargs else ""
    logger.info(f"Fetching {data_type_name} data{kwargs_log}")
    
    try:
        result_df = execute_baostock_query_to_df(
            bs_query_func,
            data_type_name,
            **kwargs
        )
        logger.info(
            f"Retrieved {len(result_df)} {data_type_name} records.")
        return result_df

    except (LoginError, NoDataFoundError, DataSourceError, ValueError) as e:
        # 已知异常直接重新抛出，不做额外处理
        logger.warning(
            f"Caught known error fetching {data_type_name} data: {type(e).__name__}")
        raise e
    except Exception as e:
        # 未预期的异常，记录详细信息并包装为DataSourceError
        logger.exception(
            f"Unexpected error fetching {data_type_name} data: {e}")
        raise DataSourceError(
            f"Unexpected error fetching {data_type_name} data: {e}")


def format_fields(fields: Optional[List[str]], default_fields: List[str]) -> str:
    """
    将字段列表格式化为Baostock API所需的逗号分隔字符串
    
    参数:
        fields: 用户请求的字段列表（可选）
        default_fields: 默认字段列表（当fields为空时使用）
        
    返回:
        逗号分隔的字段字符串
        
    异常:
        ValueError: 如果请求的字段包含非字符串类型
    """
    # 如果未指定字段或字段列表为空，则使用默认字段
    if fields is None or not fields:
        logger.debug(
            f"No specific fields requested, using defaults: {default_fields}")
        return ",".join(default_fields)
    
    # 基本验证：确保所有请求字段都是字符串类型
    if not all(isinstance(f, str) for f in fields):
        raise ValueError("All items in the fields list must be strings.")
    
    logger.debug(f"Using requested fields: {fields}")
    return ",".join(fields)
