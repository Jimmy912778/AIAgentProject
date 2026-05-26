"""
评论采集 CLI 入口

用法:
  # 搜索引擎采集 FAQ（推荐）
  python -m collector search --faq --output data/faq_from_search.txt

  # 搜索引擎采集 + 保存原始 JSON
  python -m collector search --output data/search_results.json

  # 单类别采集
  python -m collector search --category 故障排查 --faq

  # 采集 + LLM 精炼 FAQ
  python -m collector search --faq --use-llm
"""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collector.faq_extractor import FAQExtractor, Review
from collector.search_collector import SEARCH_QUERIES, SearchCollector


# ============================================================================
# 工具函数
# ============================================================================

def save_reviews_json(reviews: list[dict], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reviews, f, ensure_ascii=False, indent=2)
    print(f"[保存] {len(reviews)} 条记录 → {path}")


def save_faq_text(faq_text: str, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# 扫地机器人 FAQ（提取自真实用户反馈）\n")
        f.write(f"# 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(faq_text)
    print(f"[保存] FAQ → {path}")


def _load_llm():
    """尝试加载大模型用于 FAQ 提炼。"""
    try:
        from langchain_community.chat_models.tongyi import ChatTongyi
        from utils.config_handler import rag_conf
        model_name = rag_conf.get("chat_model_name", "qwen3-max")
        print(f"[LLM] 已加载 {model_name}")
        return ChatTongyi(model=model_name)
    except Exception as e:
        print(f"[LLM] 加载失败 ({e})，将使用规则模式提取 FAQ")
        return None


# ============================================================================
# 子命令: search — Tavily 搜索引擎采集
# ============================================================================

def cmd_search(args):
    collector = SearchCollector(delay=args.delay)

    if args.category:
        categories = [args.category]
    else:
        categories = list(SEARCH_QUERIES.keys())

    collected = {}
    for cat in categories:
        collected[cat] = collector.collect_by_category(cat, max_per_query=args.max_per_query)

    all_raw = []
    for results in collected.values():
        all_raw.extend(results)
    total = len(all_raw)
    print(f"\n[总计] {total} 条搜索结果")

    if not all_raw:
        print("[警告] 未采集到任何结果，请检查 TAVILY_API_KEY 是否正确配置")
        return

    output_json = args.output or f"data/search_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

    if args.faq:
        print("\n[FAQ] 开始提取...")

        if args.use_llm:
            llm = _load_llm()
            extractor = FAQExtractor(llm=llm)
            review_dicts = collector.to_review_dicts(all_raw)
            review_objs = [Review(**d) for d in review_dicts]
            faq_entries = extractor.extract(review_objs)
            faq_text = extractor.to_text(faq_entries)
        else:
            faq_entries = collector.to_faq_entries(all_raw)
            lines = []
            for i, faq in enumerate(faq_entries, 1):
                lines.append(f"Q{i}: {faq['question']}")
                lines.append(f"A{i}: {faq['answer']}")
                lines.append(f"【分类】{faq['category']}")
                lines.append(f"【来源】{faq['source_title']}")
                lines.append("")
            faq_text = "\n".join(lines)

        faq_output = args.faq_output or output_json.replace(".json", "_faq.txt")
        save_faq_text(faq_text, faq_output)
        print(f"[FAQ] 提取到 {len(faq_entries)} 条问答对")
    else:
        kb_txt = collector.to_knowledge_base_text(collected)
        kb_path = output_json.replace(".json", "_kb.txt")
        with open(kb_path, "w", encoding="utf-8") as f:
            f.write(f"# 扫地机器人知识库（Tavily 采集，{datetime.now().strftime('%Y-%m-%d')}）\n")
            f.write(kb_txt)
        print(f"[保存] 知识库文本 → {kb_path}")

    collector.save_results(collected, output_json)
    all_deduped = collector.deduplicate(all_raw)
    all_filtered = collector.filter_relevant(all_deduped)
    print(f"[统计] {total} 条原始 → {len(all_deduped)} 条去重 → {len(all_filtered)} 条有效")


# ============================================================================
# 主入口
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="扫地机器人 FAQ 采集 + 提取",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m collector search                        # Tavily 全类别采集
  python -m collector search --category 故障排查      # 只采集故障类
  python -m collector search --faq                   # 采集 + 提取 FAQ
  python -m collector search --faq --use-llm         # 采集 + LLM 精炼 FAQ
        """,
    )
    sub = parser.add_subparsers(dest="command", help="数据源选择")

    # ---- search 子命令 ----
    p_search = sub.add_parser("search", help="Tavily 搜索引擎采集")
    p_search.add_argument("--category", choices=list(SEARCH_QUERIES.keys()),
                          help="限定采集类别（不指定则全类别）")
    p_search.add_argument("--max-per-query", type=int, default=10,
                          help="每个搜索词最多获取的结果数（默认10）")
    p_search.add_argument("--delay", type=float, default=1.0,
                          help="搜索间隔秒数（默认1.0）")
    p_search.add_argument("--output", type=str, default="",
                          help="输出 JSON 路径")
    p_search.add_argument("--faq", action="store_true", help="提取 FAQ")
    p_search.add_argument("--faq-output", type=str, default="", help="FAQ 输出路径")
    p_search.add_argument("--use-llm", action="store_true", help="使用 LLM 精炼 FAQ")

    args = parser.parse_args()

    if args.command == "search":
        cmd_search(args)
    else:
        parser.print_help()
        print("\n提示: 使用 'python -m collector search' 开始采集")


if __name__ == "__main__":
    main()
