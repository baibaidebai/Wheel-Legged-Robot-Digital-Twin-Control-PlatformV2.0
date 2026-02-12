"""
噪声模型
提供各种噪声注入功能，用于模拟传感器噪声和系统不确定性
"""
import numpy as np
from typing import Dict, Any, Union, List
from abc import ABC, abstractmethod


class NoiseModel(ABC):
    """噪声模型基类"""
    
    @abstractmethod
    def add_noise(self, data: np.ndarray) -> np.ndarray:
        """向数据添加噪声"""
        pass
    
    @abstractmethod
    def get_noise_parameters(self) -> Dict[str, Any]:
        """获取噪声参数"""
        pass


class GaussianNoise(NoiseModel):
    """高斯噪声模型"""
    
    def __init__(self, mean: float = 0.0, std: float = 0.01):
        """
        初始化高斯噪声
        
        Args:
            mean: 噪声均值
            std: 噪声标准差
        """
        self.mean = mean
        self.std = std
    
    def add_noise(self, data: np.ndarray) -> np.ndarray:
        """添加高斯噪声"""
        noise = np.random.normal(self.mean, self.std, data.shape)
        return data + noise
    
    def get_noise_parameters(self) -> Dict[str, Any]:
        return {
            'type': 'gaussian',
            'mean': self.mean,
            'std': self.std
        }


class UniformNoise(NoiseModel):
    """均匀噪声模型"""
    
    def __init__(self, low: float = -0.01, high: float = 0.01):
        """
        初始化均匀噪声
        
        Args:
            low: 噪声下界
            high: 噪声上界
        """
        self.low = low
        self.high = high
    
    def add_noise(self, data: np.ndarray) -> np.ndarray:
        """添加均匀噪声"""
        noise = np.random.uniform(self.low, self.high, data.shape)
        return data + noise
    
    def get_noise_parameters(self) -> Dict[str, Any]:
        return {
            'type': 'uniform',
            'low': self.low,
            'high': self.high
        }


class SensorNoiseModel:
    """
    传感器噪声模型
    为不同类型的传感器数据添加特定噪声
    """
    
    def __init__(self):
        """初始化传感器噪声模型"""
        self.noise_models = {}
        self.enabled_sensors = set()
    
    def add_sensor_noise(self, sensor_type: str, noise_model: NoiseModel, enabled: bool = True):
        """
        为特定传感器类型添加噪声模型
        
        Args:
            sensor_type: 传感器类型 ('qpos', 'qvel', 'imu', 'force', 等)
            noise_model: 噪声模型实例
            enabled: 是否启用
        """
        self.noise_models[sensor_type] = noise_model
        if enabled:
            self.enabled_sensors.add(sensor_type)
    
    def enable_sensor(self, sensor_type: str):
        """启用指定传感器的噪声"""
        self.enabled_sensors.add(sensor_type)
    
    def disable_sensor(self, sensor_type: str):
        """禁用指定传感器的噪声"""
        self.enabled_sensors.discard(sensor_type)
    
    def apply_noise(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        对观测数据应用噪声
        
        Args:
            observation: 原始观测数据
            
        Returns:
            Dict[str, Any]: 添加噪声后的观测数据
        """
        noisy_obs = observation.copy()
        
        # 为关节位置添加噪声
        if 'qpos' in noisy_obs and 'qpos' in self.enabled_sensors:
            noisy_obs['qpos'] = self.noise_models['qpos'].add_noise(noisy_obs['qpos'])
        
        # 为关节速度添加噪声
        if 'qvel' in noisy_obs and 'qvel' in self.enabled_sensors:
            noisy_obs['qvel'] = self.noise_models['qvel'].add_noise(noisy_obs['qvel'])
        
        # 为基座位置添加噪声
        if 'base_pose' in noisy_obs and 'base_pose' in self.enabled_sensors:
            base_pose = noisy_obs['base_pose']
            base_pose['position'] = self.noise_models['base_pose'].add_noise(base_pose['position'])
            noisy_obs['base_pose'] = base_pose
        
        # 为执行器力添加噪声
        if 'actuator_force' in noisy_obs and 'force' in self.enabled_sensors:
            noisy_obs['actuator_force'] = self.noise_models['force'].add_noise(noisy_obs['actuator_force'])
        
        return noisy_obs
    
    def get_noise_config(self) -> Dict[str, Any]:
        """获取噪声配置信息"""
        config = {}
        for sensor_type in self.enabled_sensors:
            if sensor_type in self.noise_models:
                config[sensor_type] = self.noise_models[sensor_type].get_noise_parameters()
        return config


class DomainRandomizer:
    """
    域随机化器
    用于在仿真中引入参数不确定性
    """
    
    def __init__(self):
        """初始化域随机化器"""
        self.randomization_params = {}
        self.enabled_randomizations = set()
    
    def add_parameter_randomization(self, param_name: str, 
                                  distribution: str,
                                  params: Dict[str, Any],
                                  enabled: bool = True):
        """
        添加参数随机化
        
        Args:
            param_name: 参数名称
            distribution: 分布类型 ('uniform', 'normal', 'lognormal')
            params: 分布参数
            enabled: 是否启用
        """
        self.randomization_params[param_name] = {
            'distribution': distribution,
            'params': params,
            'enabled': enabled
        }
        if enabled:
            self.enabled_randomizations.add(param_name)
    
    def randomize_parameters(self) -> Dict[str, float]:
        """
        生成随机化参数
        
        Returns:
            Dict[str, float]: 随机化后的参数值
        """
        randomized_params = {}
        
        for param_name in self.enabled_randomizations:
            if param_name in self.randomization_params:
                config = self.randomization_params[param_name]
                value = self._sample_from_distribution(
                    config['distribution'], 
                    config['params']
                )
                randomized_params[param_name] = value
        
        return randomized_params
    
    def _sample_from_distribution(self, distribution: str, params: Dict[str, Any]) -> float:
        """
        从指定分布中采样
        
        Args:
            distribution: 分布类型
            params: 分布参数
            
        Returns:
            float: 采样值
        """
        if distribution == 'uniform':
            return np.random.uniform(params['low'], params['high'])
        elif distribution == 'normal':
            return np.random.normal(params['mean'], params['std'])
        elif distribution == 'lognormal':
            return np.random.lognormal(params['mean'], params['sigma'])
        else:
            raise ValueError(f"Unsupported distribution: {distribution}")
    
    def get_randomization_config(self) -> Dict[str, Any]:
        """获取随机化配置"""
        config = {}
        for param_name in self.enabled_randomizations:
            if param_name in self.randomization_params:
                config[param_name] = self.randomization_params[param_name]
        return config


def create_default_noise_models() -> SensorNoiseModel:
    """
    创建默认的噪声模型配置
    
    Returns:
        SensorNoiseModel: 配置好的噪声模型
    """
    noise_model = SensorNoiseModel()
    
    # 关节位置噪声 (1mm 标准差)
    noise_model.add_sensor_noise('qpos', GaussianNoise(std=0.001))
    
    # 关节速度噪声 (0.01 rad/s 标准差)
    noise_model.add_sensor_noise('qvel', GaussianNoise(std=0.01))
    
    # 基座位置噪声 (5mm 标准差)
    noise_model.add_sensor_noise('base_pose', GaussianNoise(std=0.005))
    
    # 力传感器噪声 (0.1N 标准差)
    noise_model.add_sensor_noise('force', GaussianNoise(std=0.1))
    
    return noise_model


def create_default_domain_randomization() -> DomainRandomizer:
    """
    创建默认的域随机化配置
    
    Returns:
        DomainRandomizer: 配置好的域随机化器
    """
    randomizer = DomainRandomizer()
    
    # 质量随机化 (±10%)
    randomizer.add_parameter_randomization(
        'mass', 'uniform', 
        {'low': 0.9, 'high': 1.1}
    )
    
    # 摩擦系数随机化 (±20%)
    randomizer.add_parameter_randomization(
        'friction', 'uniform',
        {'low': 0.8, 'high': 1.2}
    )
    
    # 执行器效率随机化 (±5%)
    randomizer.add_parameter_randomization(
        'actuator_efficiency', 'normal',
        {'mean': 1.0, 'std': 0.05}
    )
    
    return randomizer