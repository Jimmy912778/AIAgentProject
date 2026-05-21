"""
输入护栏 —— 在用户消息进入 Agent 前进行安全检查

检查项目：
  1. PII 检测（手机号 / 身份证 / 邮箱 / IP 地址）
  2. 提示词注入检测
  3. 敏感词过滤
  4. 输入长度限制
"""

import re
from dataclasses import dataclass, field
from utils.config_handler import guardrails_conf
from utils.logger_handler import logger


@dataclass
class InputGuardResult:
    passed: bool
    blocked: bool
    reason: str = ""
    flags: list = field(default_factory=list)


def _get_conf() -> dict:
    return guardrails_conf.get("input_guard", {})


def _check_pii(text: str) -> list[str]:
    """检测 PII，返回命中的类型列表"""
    conf = _get_conf()
    patterns = conf.get("pii_patterns", {})
    hits = []
    for pii_type, pattern in patterns.items():
        if re.search(pattern, text):
            hits.append(pii_type)
    return hits


def _check_injection(text: str) -> list[str]:
    """检测提示词注入，返回命中的关键词列表"""
    conf = _get_conf()
    keywords = conf.get("injection_keywords", [])
    text_lower = text.lower()
    hits = []
    for kw in keywords:
        if kw.lower() in text_lower:
            hits.append(kw)
    return hits


def _check_blocked_keywords(text: str) -> list[str]:
    """检测敏感词，返回命中的关键词列表"""
    conf = _get_conf()
    keywords = conf.get("blocked_keywords", [])
    hits = []
    for kw in keywords:
        if kw in text:
            hits.append(kw)
    return hits


def check_input(text: str) -> InputGuardResult:
    """
    对用户输入执行全部输入护栏检查。

    返回 InputGuardResult：
      - passed: 是否通过（无阻断项）
      - blocked: 是否应拒绝请求
      - reason: 阻断原因
      - flags: 所有命中项（包括不阻断的告警）
    """
    conf = _get_conf()
    if not conf.get("enabled", True):
        return InputGuardResult(passed=True, blocked=False)

    block_on_violation = conf.get("block_on_violation", True)
    flags: list[str] = []

    # 1. 长度检查
    max_len = conf.get("max_input_length", 2000)
    if len(text) > max_len:
        reason = f"输入过长（{len(text)}字符，上限{max_len}字符）"
        logger.warning(f"[InputGuard] BLOCKED: {reason}")
        return InputGuardResult(passed=False, blocked=True, reason=reason)

    # 2. PII 检测
    pii_hits = _check_pii(text)
    if pii_hits:
        flag = f"PII检测命中: {', '.join(pii_hits)}"
        flags.append(flag)
        logger.warning(f"[InputGuard] {flag}")

    # 3. 注入检测
    injection_hits = _check_injection(text)
    if injection_hits:
        flag = f"注入检测命中: {', '.join(injection_hits)}"
        flags.append(flag)
        logger.warning(f"[InputGuard] {flag}")

    # 4. 敏感词检测
    blocked_hits = _check_blocked_keywords(text)
    if blocked_hits:
        flag = f"敏感词命中: {', '.join(blocked_hits)}"
        flags.append(flag)
        logger.warning(f"[InputGuard] {flag}")

    # 判定是否阻断
    blocking_flags = pii_hits + injection_hits + blocked_hits

    if blocking_flags and block_on_violation:
        return InputGuardResult(
            passed=False,
            blocked=True,
            reason=f"输入安全检查未通过: {'; '.join(flags)}",
            flags=flags,
        )

    return InputGuardResult(
        passed=True,
        blocked=False,
        flags=flags,
    )
