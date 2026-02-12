"""
抽象仿真器基类
定义所有仿真器必须实现的标准接口
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np


class AbstractSimulator(ABC):
    """
    抽象仿真器基类
    所有具体的仿真器实现都必须继承此类并实现所有抽象方法
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化仿真器
        
        Args:
            config: 仿真器配置字典
        """
        self.config = config
        self.model_path = config.get('model_path', '')
        self.time_step = config.get('time_step', 0.002)
        self.gravity = config.get('gravity', [0, 0, -9.81])
        
        # 仿真状态
        self._time = 0.0
        self._is_initialized = False
        
    @abstractmethod
    def initialize(self) -> bool:
        """
        初始化仿真环境
        
        Returns:
            bool: 初始化是否成功
        """
        pass
    
    @abstractmethod
    def reset(self, initial_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        重置仿真环境到初始状态
        
        Args:
            initial_state: 可选的初始状态字典
            
        Returns:
            Dict[str, Any]: 重置后的状态信息
        """
        pass
    
    @abstractmethod
    def step(self, action: np.ndarray) -> Dict[str, Any]:
        """
        执行一个仿真步长
        
        Args:
            action: 控制动作数组
            
        Returns:
            Dict[str, Any]: 执行后的状态信息
        """
        pass
    
    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """
        获取当前仿真状态
        
        Returns:
            Dict[str, Any]: 包含qpos, qvel等状态信息的字典
        """
        pass
    
    @abstractmethod
    def set_state(self, state: Dict[str, Any]) -> bool:
        """
        设置仿真状态
        
        Args:
            state: 状态字典
            
        Returns:
            bool: 设置是否成功
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            Dict[str, Any]: 模型信息字典
        """
        pass
    
    def get_time(self) -> float:
        """
        获取当前仿真时间
        
        Returns:
            float: 当前仿真时间
        """
        return self._time
    
    def set_time(self, time: float):
        """
        设置仿真时间
        
        Args:
            time: 要设置的时间
        """
        self._time = time
    
    @abstractmethod
    def close(self):
        """
        清理仿真资源
        """
        pass
    
    def __enter__(self):
        """上下文管理器入口"""
        self.initialize()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()