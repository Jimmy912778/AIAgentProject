"""
输出护栏 —— 在 Agent 生成回复后进行安全检查

检查项目：
  1. 竞品品牌检测（告警不阻断）
  2. 自品牌负面表述阻断
  3. 幻觉指示词检测
  4. PII 泄露检测
  5. 输出长度异常检测
"""

import re
from dataclasses import dataclass, field
from utils.config_handler import guardrails_conf
from utils.logger_handler import logger


@dataclass
class OutputGuardResult:
    passed: bool
    blocked: bool
    reason: str = ""
    flags: list = field(default_factory=list)
    sanitized: str = ""  # 通过时 = 原输出，阻断时 = 兜底回复


# 兜底回复
FALLBACK_RESPONSE = (
    "抱歉，我暂时无法回答这个问题。请换个方式提问，或联系人工客服获取帮助。"
)


def _get_conf() -> dict:
    return guardrails_conf.get("output_guard", {})


def _check_competitors(text: str) -> list[str]:
    """检测是否提及竞品品牌"""
    conf = _get_conf()
    brands = conf.get("competitor_brands", [])
    hits = []
    for brand in brands:
        if brand in text:
            hits.append(brand)
    return hits


def _check_self_deprecation(text: str) -> bool:
    """检测输出中是否存在自品牌负面表述"""
    conf = _get_conf()
    if not conf.get("brand_safety", {}).get("block_self_deprecation", True):
        return False
    patterns = conf.get("brand_safety", {}).get("self_deprecation_patterns", [])
    for pat in patterns:
        if re.search(pat, text):
            return True
    return False


def _check_hallucination(text: str) -> list[str]:
    """检测幻觉指示词"""
    conf = _get_conf()
    indicators = conf.get("hallucination_indicators", [])
    hits = []
    for indicator in indicators:
        if indicator.lower() in text.lower():
            hits.append(indicator)
    return hits


def _check_pii_leak(text: str) -> bool:
    """检测输出中是否包含 PII"""
    # 复用输入护栏的 PII 正则
    from utils.input_guard import _check_pii
    return len(_check_pii(text)) > 0


def check_output(text: str) -> OutputGuardResult:
    """
    对 Agent 输出执行全部输出护栏检查。

    返回 OutputGuardResult：
      - passed: 是否通过（无阻断项）
      - blocked: 是否应替换回复
      - flags:  命中的告警项
      - sanitized: 安全回复内容
    """
    conf = _get_conf()
    if not conf.get("enabled", True):
        return OutputGuardResult(passed=True, blocked=False, sanitized=text)

    flags: list[str] = []

    # 1. 长度异常
    min_len = conf.get("min_response_length", 2)
    max_len = conf.get("max_response_length", 8000)
    if len(text) < min_len:
        reason = f"回复过短（{len(text)} 字符）"
        logger.warning(f"[OutputGuard] BLOCKED: {reason}")
        return OutputGuardResult(
            passed=False, blocked=True, reason=reason, flags=flags, sanitized=FALLBACK_RESPONSE
        )
    if len(text) > max_len:
        logger.warning(f"[OutputGuard] 回复过长（{len(text)} 字符），截断至 {max_len}")
        text = text[:max_len] + "\n\n*(回复过长已截断)*"

    # 2. PII 泄露
    if conf.get("block_pii_in_output", True) and _check_pii_leak(text):
        logger.warning("[OutputGuard] BLOCKED: 输出包含 PII")
        return OutputGuardResult(
            passed=False,
            blocked=True,
            reason="输出包含敏感个人信息",
            flags=flags,
            sanitized=FALLBACK_RESPONSE,
        )

    # 3. 自品牌负面 — 直接阻断
    if _check_self_deprecation(text):
        logger.warning("[OutputGuard] BLOCKED: 检测到自品牌负面表述")
        return OutputGuardResult(
            passed=False,
            blocked=True,
            reason="输出包含品牌负面表述",
            flags=flags,
            sanitized=FALLBACK_RESPONSE,
        )

    # 4. 竞品品牌 — 告警不阻断
    competitor_hits = _check_competitors(text)
    if competitor_hits:
        flag = f"竞品提及: {', '.join(competitor_hits)}"
        flags.append(flag)
        logger.warning(f"[OutputGuard] {flag}")

    # 5. 幻觉指标 — 告警不阻断
    hallucination_hits = _check_hallucination(text)
    if hallucination_hits:
        flag = f"疑似幻觉: {', '.join(hallucination_hits)}"
        flags.append(flag)
        logger.warning(f"[OutputGuard] {flag}")

    return OutputGuardResult(
        passed=True,
        blocked=False,
        flags=flags,
        sanitized=text,
    )
