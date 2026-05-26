import random

from datetime import datetime

import requests
from langchain_core.tools import tool

from rag.rag_service import RAGSummarizeService
from utils.config_handler import agent_conf
from utils.logger_handler import logger


rag_service = RAGSummarizeService()

user_ids = ["1001", "1002", "1003", "1004", "1005", "1006", "1007", "1008", "1009", "1010"]

month_arr = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06",
             "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]

external_data = {}
@tool(description="从向量存储中检索向量资料")
def rag_summarize(query: str) -> str:
    return rag_service.get_summarize(query)

_WMO_CODES = {
    0: "晴天", 1: "大部晴朗", 2: "多云", 3: "阴天",
    45: "有雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    71: "小雪", 73: "中雪", 75: "大雪",
    80: "小阵雨", 81: "阵雨", 82: "大阵雨",
    95: "雷暴", 96: "雷暴伴冰雹", 99: "强雷暴伴冰雹",
}


@tool(description="获取指定地区的天气信息，包含温度、湿度、天气状况等")
def get_weather(location: str) -> str:
    """通过 Open-Meteo 免费天气 API 获取实时天气（无需 API Key）"""
    try:
        # 1. 城市名 → 坐标
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location, "count": 1, "language": "zh"},
            timeout=8,
        )
        if geo.status_code != 200 or not geo.json().get("results"):
            return f"未找到「{location}」的天气信息"

        r = geo.json()["results"][0]
        lat, lon, name = r["latitude"], r["longitude"], r.get("name", location)

        # 2. 坐标 → 天气
        weather = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current_weather": "true",
                "hourly": "relativehumidity_2m",
                "forecast_hours": 1,
            },
            timeout=8,
        )
        if weather.status_code != 200:
            return f"「{location}」天气数据暂不可用"

        w = weather.json()["current_weather"]
        desc = _WMO_CODES.get(w["weathercode"], "未知")
        humidity = ""
        if weather.json().get("hourly", {}).get("relativehumidity_2m"):
            humidity = f"湿度{weather.json()['hourly']['relativehumidity_2m'][0]}%，"

        return (
            f"{name}天气：{desc}，"
            f"温度{w['temperature']}°C，"
            f"{humidity}"
            f"风速{w['windspeed']}km/h"
        )
    except requests.RequestException as e:
        logger.warning(f"天气查询失败 [{location}]: {e}")
        return f"天气服务暂时不可用"


def _parse_ipip(text: str) -> str | None:
    """解析 ipip.net 返回: '当前 IP：x.x.x.x  来自于：中国 广东 深圳  联通'"""
    if "来自于：" not in text:
        return None
    part = text.split("来自于：")[1].strip()
    segments = part.split()
    if len(segments) >= 3:
        return segments[2]
    if len(segments) >= 1:
        return segments[0]
    return None


@tool(description="获取用户所在城市的名称，以纯字符串的形式返回")
def get_user_location() -> str:
    """通过多重 IP 定位服务获取用户城市，逐级降级"""
    services = [
        ("http://myip.ipip.net", _parse_ipip),
    ]
    for url, parser in services:
        try:
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200 and "html" not in resp.text[:50].lower():
                city = parser(resp.text)
                if city:
                    return city
        except requests.RequestException:
            continue
    return "北京"


@tool(description="获取用户ID，以纯字符串的形式返回")
def get_user_id() -> str:
    return random.choice(user_ids)


@tool(description="获取当前月份，格式为YYYY-MM")
def get_current_month() -> str:
    return random.choice(month_arr)

def generate_external_data() -> str:
    """
    {
        user_id:{
            month:{"特征":..., "效率":..., ...},
            month:{"特征":..., "效率":..., ...},
            month:{"特征":..., "效率":..., ...},
        },
        user_id:{
            month:{"特征":..., "效率":..., ...},
            month:{"特征":..., "效率":..., ...},
            month:{"特征":..., "效率":..., ...},
        },
        user_id:{
            month:{"特征":..., "效率":..., ...},
            month:{"特征":..., "效率":..., ...},
            month:{"特征":..., "效率":..., ...},
        },
    }
    """
    if not external_data:
        with open(agent_conf["external_data_path"], "r", encoding="utf-8") as f:
            for line in f.readlines()[1:]:
                arr:list[str] = line.strip().split(",")
                user_id:str = arr[0].replace('"',"")
                feature:str = arr[1].replace('"',"")
                efficiency:str = arr[2].replace('"',"")
                consumables:str = arr[3].replace('"',"")
                comparison:str = arr[4].replace('"',"")
                month:str = arr[5].replace('"',"")
                if user_id not in external_data:
                    external_data[user_id] = {}
                external_data[user_id][month] = {
                    "特征":feature,
                    "清洁效率":efficiency,
                    "耗材":consumables,
                    "对比":comparison
                }
@tool(description="从外部系统中获取用户在指定月份的使用记录，以纯字符串的形式返回，如果未检索到返回空字符串")
def fetch_external_data(user_id:str, month:str) -> str:
    generate_external_data()

    try:
        return external_data[user_id][month]
    except KeyError:
        logger.warning(f"[fetch_external_data]未找到用户{user_id}在{month}的使用记录")
        return ""
    
@tool(description="联网搜索扫地机器人/扫拖一体机器人的最新信息、用户真实反馈、故障处理经验。当本地RAG知识库检索结果不足或需要最新资讯时调用")
def search_web(query: str) -> str:
    """使用 Tavily Search API 搜索全网扫地机器人相关内容。"""
    try:
        from tavily import TavilyClient
        import os
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("TAVILY_API_KEY", "")
        if not api_key:
            return "搜索服务未配置"
        client = TavilyClient(api_key=api_key)
        resp = client.search(
            query=f"扫地机器人 {query}",
            search_depth="advanced",
            max_results=5,
            include_raw_content=False,
            include_images=False,
            include_answer="advanced",
        )
        lines = []
        answer = resp.get("answer", "")
        if answer:
            lines.append(f"【AI摘要】{answer}")
        for item in resp.get("results", []):
            title = item.get("title", "")
            content = item.get("content", "")
            url = item.get("url", "")
            if content:
                lines.append(f"· {title}\n  {content}\n  来源: {url}")
        return "\n".join(lines) if lines else "未搜索到相关信息"
    except Exception as e:
        logger.warning(f"联网搜索失败 [{query}]: {e}")
        return f"搜索服务暂时不可用"


@tool(description="无入参，无出参，用于填充上下文，无返回值")
def fill_context_for_report() -> None:
    print("[fill_context_for_report]已被调用")

if __name__ == "__main__":
    print(fetch_external_data("1001","2025-01"))