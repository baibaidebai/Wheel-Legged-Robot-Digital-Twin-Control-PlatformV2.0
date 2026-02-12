"""
机器人控制器模块
包含控制器基类和各种示例控制器
"""

from .base_controller import BaseController, ControllerFactory, controller_factory

# 延迟导入示例控制器以避免循环导入
def _import_examples():
    try:
        from . import examples
        # 从示例中导入控制器类
        from .examples import BalanceController, WheelController
        return BalanceController, WheelController
    except ImportError as e:
        print(f"Warning: Could not import example controllers: {e}")
        return None, None

# 获取控制器类（按需导入）
BalanceController, WheelController = _import_examples()

__all__ = [
    'BaseController',
    'ControllerFactory',
    'controller_factory',
    'BalanceController',
    'WheelController'
]