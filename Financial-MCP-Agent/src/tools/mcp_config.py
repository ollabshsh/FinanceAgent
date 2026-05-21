"""
MCP服务器配置模块 - 包含连接A股MCP服务器的配置信息
"""

SERVER_CONFIGS = {
    "a_share_mcp_v2": {  
        "command": "uv", 
        "args": [
            "run",  
            "--directory",
            r"D:\居丽叶LLM\居丽叶简历项目3：股票投资顾问Agent\Finance\a-share-mcp-is-just-i-need",  # 修改为a-share-mcp-is-just-i-need服务器项目路径
            "python",  #
            "mcp_server.py"  # MCP服务器脚本
        ],
        "transport": "stdio",
    }
}