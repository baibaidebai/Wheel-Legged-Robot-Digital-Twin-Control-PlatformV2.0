"""
观测包装器
提供标准化的观测数据处理和增强功能
"""
import numpy as np
from typing import Dict, Any, List, Optional, Callable
from .robot_state import RobotStateInterface


class ObservationWrapper:
    """
    观测包装器类
    处理和增强机器人观测数据
    """
    
    def __init__(self, state_interface: RobotStateInterface):
        """
        初始化观测包装器
        
        Args:
            state_interface: 机器人状态接口实例
        """
        self.state_interface = state_interface
        self.observation_processors = []
        self.enabled_processors = set()
        
    def add_processor(self, name: str, processor: Callable, enabled: bool = True):
        """
        添加观测处理器
        
        Args:
            name: 处理器名称
            processor: 处理函数
            enabled: 是否启用
        """
        self.observation_processors.append({
            'name': name,
            'processor': processor,
            'enabled': enabled
        })
        if enabled:
            self.enabled_processors.add(name)
    
    def enable_processor(self, name: str):
        """启用指定的处理器"""
        self.enabled_processors.add(name)
    
    def disable_processor(self, name: str):
        """禁用指定的处理器"""
        self.enabled_processors.discard(name)
    
    def get_observation(self, include_processors: bool = True) -> Dict[str, Any]:
        """
        获取处理后的观测数据
        
        Args:
            include_processors: 是否应用处理器
            
        Returns:
            Dict[str, Any]: 观测数据字典
        """
        # 获取基础观测
        base_obs = self.state_interface.get_state_dict()
        
        if not include_processors:
            return base_obs
        
        # 应用启用的处理器
        processed_obs = base_obs.copy()
        for processor_info in self.observation_processors:
            if processor_info['name'] in self.enabled_processors:
                try:
                    processed_obs = processor_info['processor'](processed_obs)
                except Exception as e:
                    print(f"Warning: Processor '{processor_info['name']}' failed: {e}")
        
        return processed_obs
    
    def get_observation_vector(self) -> np.ndarray:
        """
        获取向量化观测（用于机器学习）
        
        Returns:
            np.ndarray: 向量化的观测数据
        """
        obs = self.get_observation()
        
        # 提取关键观测并拼接成向量
        obs_vector = []
        
        # 基础状态
        obs_vector.append(obs['qpos'])
        obs_vector.append(obs['qvel'])
        
        # 基座信息
        obs_vector.append(obs['base_pose']['position'])
        obs_vector.append(obs['base_pose']['orientation'])
        obs_vector.append(obs['base_velocity']['linear'])
        obs_vector.append(obs['base_velocity']['angular'])
        
        # 执行器力
        obs_vector.append(obs['actuator_force'])
        
        return np.concatenate(obs_vector)
    
    def get_observation_dimensions(self) -> Dict[str, int]:
        """
        获取各观测组件的维度
        
        Returns:
            Dict[str, int]: 各组件维度信息
        """
        state_dict = self.state_interface.get_state_dict()
        
        dimensions = {
            'qpos': len(state_dict['qpos']),
            'qvel': len(state_dict['qvel']),
            'base_position': len(state_dict['base_pose']['position']),
            'base_orientation': len(state_dict['base_pose']['orientation']),
            'base_linear_velocity': len(state_dict['base_velocity']['linear']),
            'base_angular_velocity': len(state_dict['base_velocity']['angular']),
            'actuator_force': len(state_dict['actuator_force']),
        }
        
        # 计算总维度
        dimensions['total'] = sum(dimensions.values())
        
        return dimensions


def normalize_observation(observation: Dict[str, Any], 
                         normalization_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    归一化观测数据
    
    Args:
        observation: 原始观测数据
        normalization_config: 归一化配置
        
    Returns:
        Dict[str, Any]: 归一化后的观测数据
    """
    normalized_obs = observation.copy()
    
    # 归一化关节位置
    if 'qpos_normalization' in normalization_config:
        config = normalization_config['qpos_normalization']
        qpos = normalized_obs['qpos']
        normalized_obs['qpos'] = 2 * (qpos - config['min']) / (config['max'] - config['min']) - 1
    
    # 归一化关节速度
    if 'qvel_normalization' in normalization_config:
        config = normalization_config['qvel_normalization']
        qvel = normalized_obs['qvel']
        normalized_obs['qvel'] = np.clip(qvel / config['max'], -1, 1)
    
    # 归一化基座位置
    if 'base_pos_normalization' in normalization_config:
        config = normalization_config['base_pos_normalization']
        pos = normalized_obs['base_pose']['position']
        normalized_obs['base_pose']['position'] = np.clip(pos / config['max'], -1, 1)
    
    return normalized_obs


def add_observation_noise(observation: Dict[str, Any], 
                         noise_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    向观测数据添加噪声
    
    Args:
        observation: 原始观测数据
        noise_config: 噪声配置
        
    Returns:
        Dict[str, Any]: 添加噪声后的观测数据
    """
    noisy_obs = observation.copy()
    
    # 为关节位置添加噪声
    if 'qpos_noise' in noise_config:
        noise_std = noise_config['qpos_noise']
        noise = np.random.normal(0, noise_std, len(noisy_obs['qpos']))
        noisy_obs['qpos'] = noisy_obs['qpos'] + noise
    
    # 为关节速度添加噪声
    if 'qvel_noise' in noise_config:
        noise_std = noise_config['qvel_noise']
        noise = np.random.normal(0, noise_std, len(noisy_obs['qvel']))
        noisy_obs['qvel'] = noisy_obs['qvel'] + noise
    
    # 为基座信息添加噪声
    if 'base_pose_noise' in noise_config:
        noise_std = noise_config['base_pose_noise']
        pos_noise = np.random.normal(0, noise_std, 3)
        noisy_obs['base_pose']['position'] = noisy_obs['base_pose']['position'] + pos_noise
    
    return noisy_obs


def compute_observation_statistics(observations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    计算观测数据的统计信息
    
    Args:
        observations: 观测数据列表
        
    Returns:
        Dict[str, Any]: 统计信息
    """
    if not observations:
        return {}
    
    # 提取所有qpos数据
    qpos_data = np.array([obs['qpos'] for obs in observations])
    qvel_data = np.array([obs['qvel'] for obs in observations])
    
    stats = {
        'qpos': {
            'mean': np.mean(qpos_data, axis=0),
            'std': np.std(qpos_data, axis=0),
            'min': np.min(qpos_data, axis=0),
            'max': np.max(qpos_data, axis=0)
        },
        'qvel': {
            'mean': np.mean(qvel_data, axis=0),
            'std': np.std(qvel_data, axis=0),
            'min': np.min(qvel_data, axis=0),
            'max': np.max(qvel_data, axis=0)
        }
    }
    
    return stats