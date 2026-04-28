"""
日志处理器模块
提供统一、可配置的日志记录功能
"""

import os
import sys
import logging
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from typing import Optional, Dict, Any
from .path_tool import get_project_root_path, get_file_path

class LoggerHandler:
    """日志处理器类"""
    
    def __init__(self, 
                 name: str = "AIAgentProject",
                 log_level: int = logging.INFO,
                 log_to_file: bool = True,
                 log_to_console: bool = True,
                 log_dir: Optional[str] = None,
                 max_file_size_mb: int = 10,
                 backup_count: int = 5,
                 enable_json_format: bool = False,
                 enable_timed_rotation: bool = False,
                 when: str = 'midnight',
                 interval: int = 1):
        """
        初始化日志处理器
        
        Args:
            name: 日志记录器名称
            log_level: 日志级别 (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL)
            log_to_file: 是否记录到文件
            log_to_console: 是否输出到控制台
            log_dir: 日志目录，如果为None则使用项目根目录下的logs文件夹
            max_file_size_mb: 单个日志文件最大大小（MB），仅当log_to_file=True且enable_timed_rotation=False时有效
            backup_count: 备份文件数量
            enable_json_format: 是否使用JSON格式记录日志
            enable_timed_rotation: 是否启用时间轮转
            when: 轮转时间单位 ('S', 'M', 'H', 'D', 'midnight', 'W0'-'W6')
            interval: 轮转间隔
        """
        self.name = name
        self.log_level = log_level
        self.log_to_file = log_to_file
        self.log_to_console = log_to_console
        self.enable_json_format = enable_json_format
        
        # 设置日志目录
        if log_dir is None:
            self.log_dir = get_file_path("logs")
        else:
            self.log_dir = log_dir
            
        # 确保日志目录存在
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 创建日志记录器
        self.logger = logging.getLogger(name)
        self.logger.setLevel(log_level)
        
        # 清除已有处理器，避免重复
        self.logger.handlers.clear()
        
        # 添加处理器
        self._add_handlers(max_file_size_mb, backup_count, enable_timed_rotation, when, interval)
        
        # 禁止传播到根记录器
        self.logger.propagate = False
    
    def _add_handlers(self, 
                     max_file_size_mb: int, 
                     backup_count: int,
                     enable_timed_rotation: bool,
                     when: str,
                     interval: int) -> None:
        """添加日志处理器"""
        
        # 创建格式化器
        if self.enable_json_format:
            formatter = self._create_json_formatter()
        else:
            formatter = self._create_standard_formatter()
        
        # 控制台处理器
        if self.log_to_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.log_level)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)
        
        # 文件处理器
        if self.log_to_file:
            log_file = os.path.join(self.log_dir, f"{self.name}.log")
            
            if enable_timed_rotation:
                # 时间轮转处理器
                file_handler = TimedRotatingFileHandler(
                    filename=log_file,
                    when=when,
                    interval=interval,
                    backupCount=backup_count,
                    encoding='utf-8'
                )
            else:
                # 文件大小轮转处理器
                file_handler = RotatingFileHandler(
                    filename=log_file,
                    maxBytes=max_file_size_mb * 1024 * 1024,  # 转换为字节
                    backupCount=backup_count,
                    encoding='utf-8'
                )
            
            file_handler.setLevel(self.log_level)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
    
    def _create_standard_formatter(self) -> logging.Formatter:
        """创建标准日志格式化器"""
        log_format = (
            "%(asctime)s - %(name)s - %(levelname)s - "
            "%(filename)s:%(lineno)d - %(funcName)s - %(message)s"
        )
        return logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")
    
    def _create_json_formatter(self) -> logging.Formatter:
        """创建JSON格式的日志格式化器"""
        try:
            import json
            from pythonjsonlogger import jsonlogger
            
            class JsonFormatter(jsonlogger.JsonFormatter):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                
                def add_fields(self, log_record, record, message_dict):
                    super().add_fields(log_record, record, message_dict)
                    log_record['timestamp'] = self.formatTime(record)
                    log_record['level'] = record.levelname
                    log_record['logger'] = record.name
                    log_record['module'] = record.module
                    log_record['function'] = record.funcName
                    log_record['line'] = record.lineno
            
            return JsonFormatter('%(timestamp)s %(level)s %(name)s %(module)s %(funcName)s %(lineno)d %(message)s')
        except ImportError:
            self.logger.warning("python-json-logger not installed, using standard formatter")
            return self._create_standard_formatter()
    
    def debug(self, message: str, extra: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """记录调试级别日志"""
        if extra:
            self.logger.debug(message, extra=extra, **kwargs)
        else:
            self.logger.debug(message, **kwargs)
    
    def info(self, message: str, extra: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """记录信息级别日志"""
        if extra:
            self.logger.info(message, extra=extra, **kwargs)
        else:
            self.logger.info(message, **kwargs)
    
    def warning(self, message: str, extra: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """记录警告级别日志"""
        if extra:
            self.logger.warning(message, extra=extra, **kwargs)
        else:
            self.logger.warning(message, **kwargs)
    
    def error(self, message: str, extra: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """记录错误级别日志"""
        if extra:
            self.logger.error(message, extra=extra, **kwargs)
        else:
            self.logger.error(message, **kwargs)
    
    def critical(self, message: str, extra: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """记录严重级别日志"""
        if extra:
            self.logger.critical(message, extra=extra, **kwargs)
        else:
            self.logger.critical(message, **kwargs)
    
    def exception(self, message: str, exc_info: bool = True, **kwargs) -> None:
        """记录异常信息"""
        self.logger.exception(message, exc_info=exc_info, **kwargs)
    
    def get_logger(self) -> logging.Logger:
        """获取原始的logging.Logger对象"""
        return self.logger
    
    def set_level(self, level: int) -> None:
        """动态设置日志级别"""
        self.logger.setLevel(level)
        for handler in self.logger.handlers:
            handler.setLevel(level)
    
    def get_log_file_path(self) -> str:
        """获取当前日志文件路径"""
        return os.path.join(self.log_dir, f"{self.name}.log")
    
    def get_all_log_files(self) -> list:
        """获取所有日志文件"""
        if not os.path.exists(self.log_dir):
            return []
        
        log_files = []
        for file in os.listdir(self.log_dir):
            if file.startswith(self.name) and file.endswith('.log'):
                log_files.append(os.path.join(self.log_dir, file))
        
        return sorted(log_files)


# 全局日志处理器实例
_default_logger = None

def get_logger(name: str = "AIAgentProject", 
               level: int = logging.INFO,
               **kwargs) -> LoggerHandler:
    """
    获取全局日志处理器（单例模式）
    
    Args:
        name: 日志记录器名称
        level: 日志级别
        **kwargs: 传递给LoggerHandler的其他参数
    
    Returns:
        LoggerHandler实例
    """
    global _default_logger
    
    if _default_logger is None or _default_logger.name != name:
        _default_logger = LoggerHandler(name=name, log_level=level, **kwargs)
    
    return _default_logger


def setup_logging(config: Dict[str, Any]) -> LoggerHandler:
    """
    通过配置字典设置日志
    
    Args:
        config: 日志配置字典
    
    Returns:
        配置好的LoggerHandler实例
    """
    return LoggerHandler(**config)


# 快捷函数
def debug(message: str, **kwargs) -> None:
    """调试级别快捷函数"""
    logger = get_logger()
    logger.debug(message, **kwargs)

def info(message: str, **kwargs) -> None:
    """信息级别快捷函数"""
    logger = get_logger()
    logger.info(message, **kwargs)

def warning(message: str, **kwargs) -> None:
    """警告级别快捷函数"""
    logger = get_logger()
    logger.warning(message, **kwargs)

def error(message: str, **kwargs) -> None:
    """错误级别快捷函数"""
    logger = get_logger()
    logger.error(message, **kwargs)

def critical(message: str, **kwargs) -> None:
    """严重级别快捷函数"""
    logger = get_logger()
    logger.critical(message, **kwargs)


# 全局logger实例，供其他模块导入使用
logger = get_logger()


if __name__ == "__main__":
    # 测试日志系统
    print("测试日志系统...")
    
    # 方式1：使用默认配置
    logger1 = get_logger()
    logger1.info("这是通过默认配置记录的info日志")
    logger1.debug("调试信息")
    logger1.warning("警告信息")
    logger1.error("错误信息")
    
    # 方式2：自定义配置
    logger_config = {
        "name": "TestLogger",
        "log_level": logging.DEBUG,
        "log_to_file": True,
        "log_to_console": True,
        "max_file_size_mb": 1,
        "backup_count": 3
    }
    
    logger2 = setup_logging(logger_config)
    logger2.debug("这是通过自定义配置记录的debug日志")
    
    # 方式3：使用快捷函数
    info("通过快捷函数记录的信息")
    warning("通过快捷函数记录的警告")
    
    # 记录异常
    try:
        result = 1 / 0
    except ZeroDivisionError as e:
        logger1.exception("发生除零错误")
    
    # 获取日志文件信息
    print(f"日志文件路径: {logger1.get_log_file_path()}")
    print(f"所有日志文件: {logger1.get_all_log_files()}")