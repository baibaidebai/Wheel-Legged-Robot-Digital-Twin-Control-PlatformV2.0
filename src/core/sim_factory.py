"""
仿真器工厂类
用于创建不同类型的仿真器实例
"""
from typing import Dict, Any, Type
from .abstract_simulator import AbstractSimulator
from .mujoco_simulator import MujocoSimulator

# 注册可用的仿真器类型
SIMULATOR_REGISTRY = {
    'mujoco': MujocoSimulator,
    # 未来可以添加更多仿真器类型
    # 'bullet': BulletSimulator,
    # 'dart': DartSimulator,
}


class SimulatorFactory:
    """
    仿真器工厂类
    提供统一的仿真器创建接口
    """
    
    @staticmethod
    def create_simulator(sim_type: str, config: Dict[str, Any]) -> AbstractSimulator:
        """
        创建仿真器实例
        
        Args:
            sim_type: 仿真器类型 ('mujoco', 'bullet', 等)
            config: 仿真器配置字典
            
        Returns:
            AbstractSimulator: 仿真器实例
            
        Raises:
            ValueError: 不支持的仿真器类型
            Exception: 仿真器创建失败
        """
        if sim_type not in SIMULATOR_REGISTRY:
            available_types = list(SIMULATOR_REGISTRY.keys())
            raise ValueError(f"Unsupported simulator type: {sim_type}. "
                           f"Available types: {available_types}")
        
        try:
            simulator_class = SIMULATOR_REGISTRY[sim_type]
            simulator = simulator_class(config)
            return simulator
            
        except Exception as e:
            raise Exception(f"Failed to create {sim_type} simulator: {e}")
    
    @staticmethod
    def get_available_types() -> list:
        """
        获取所有可用的仿真器类型
        
        Returns:
            list: 可用仿真器类型列表
        """
        return list(SIMULATOR_REGISTRY.keys())
    
    @staticmethod
    def register_simulator(name: str, simulator_class: Type[AbstractSimulator]):
        """
        注册新的仿真器类型
        
        Args:
            name: 仿真器名称
            simulator_class: 仿真器类
        """
        if not issubclass(simulator_class, AbstractSimulator):
            raise ValueError("simulator_class must inherit from AbstractSimulator")
        
        SIMULATOR_REGISTRY[name] = simulator_class
        print(f"Registered simulator: {name}")