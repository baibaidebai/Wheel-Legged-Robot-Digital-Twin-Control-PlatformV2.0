"""
控制器基类
定义所有控制器必须实现的标准接口
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np


class BaseController(ABC):
    """
    控制器基类
    所有具体控制器实现都必须继承此类
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化控制器
        
        Args:
            config: 控制器配置字典
        """
        self.config = config
        self.name = config.get('name', self.__class__.__name__)
        self.is_initialized = False
        self.is_running = False
        
        # 控制器状态
        self._current_observation = None
        self._previous_observation = None
        self._step_count = 0
        self._episode_count = 0
        
    @abstractmethod
    def initialize(self, observation_space: Dict[str, Any], 
                   action_space: Dict[str, Any]) -> bool:
        """
        初始化控制器
        
        Args:
            observation_space: 观测空间信息
            action_space: 动作空间信息
            
        Returns:
            bool: 初始化是否成功
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """
        重置控制器状态
        在每个回合开始时调用
        """
        pass
    
    @abstractmethod
    def step(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        执行控制步骤
        
        Args:
            observation: 当前观测
            
        Returns:
            np.ndarray: 控制动作
        """
        pass
    
    def get_info(self) -> Dict[str, Any]:
        """
        获取控制器信息
        
        Returns:
            Dict[str, Any]: 控制器信息
        """
        return {
            'name': self.name,
            'type': self.__class__.__name__,
            'is_initialized': self.is_initialized,
            'is_running': self.is_running,
            'step_count': self._step_count,
            'episode_count': self._episode_count,
            'config': self.config
        }
    
    def get_parameters(self) -> Dict[str, Any]:
        """
        获取控制器参数
        
        Returns:
            Dict[str, Any]: 控制器参数字典
        """
        # 默认返回配置中的参数
        return self.config.get('parameters', {})
    
    def set_parameters(self, parameters: Dict[str, Any]) -> bool:
        """
        设置控制器参数
        
        Args:
            parameters: 参数字典
            
        Returns:
            bool: 设置是否成功
        """
        try:
            if 'parameters' not in self.config:
                self.config['parameters'] = {}
            self.config['parameters'].update(parameters)
            return True
        except Exception as e:
            print(f"Failed to set parameters: {e}")
            return False
    
    def __call__(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        使控制器实例可调用
        
        Args:
            observation: 当前观测
            
        Returns:
            np.ndarray: 控制动作
        """
        return self.step(observation)
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.reset()


class ControllerFactory:
    """
    控制器工厂类
    用于动态加载和创建控制器实例
    """
    
    def __init__(self):
        """初始化控制器工厂"""
        self.registered_controllers = {}
    
    def register(self, name: str, controller_class: type):
        """
        注册控制器类
        
        Args:
            name: 控制器名称
            controller_class: 控制器类
        """
        if not issubclass(controller_class, BaseController):
            raise ValueError("Controller class must inherit from BaseController")
        
        self.registered_controllers[name] = controller_class
        print(f"Registered controller: {name}")
    
    def create(self, name: str, config: Dict[str, Any]) -> BaseController:
        """
        创建控制器实例
        
        Args:
            name: 控制器名称
            config: 控制器配置
            
        Returns:
            BaseController: 控制器实例
            
        Raises:
            ValueError: 不支持的控制器类型
        """
        if name not in self.registered_controllers:
            available = list(self.registered_controllers.keys())
            raise ValueError(f"Controller '{name}' not found. Available: {available}")
        
        controller_class = self.registered_controllers[name]
        return controller_class(config)
    
    def get_available_controllers(self) -> list:
        """
        获取所有可用的控制器
        
        Returns:
            list: 可用控制器名称列表
        """
        return list(self.registered_controllers.keys())


# 全局控制器工厂实例
controller_factory = ControllerFactory()