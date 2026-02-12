"""
配置加载器
处理各种配置文件的加载和验证
"""
import os
import json
import yaml
from typing import Dict, Any, Optional


class ConfigLoader:
    """
    配置加载器类
    支持JSON和YAML格式的配置文件
    """
    
    @staticmethod
    def load_config(filepath: str) -> Dict[str, Any]:
        """
        加载配置文件
        
        Args:
            filepath: 配置文件路径
            
        Returns:
            Dict[str, Any]: 配置字典
            
        Raises:
            FileNotFoundError: 文件不存在
            ValueError: 不支持的文件格式
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Config file not found: {filepath}")
        
        _, ext = os.path.splitext(filepath)
        ext = ext.lower()
        
        try:
            with open(filepath, 'r') as f:
                if ext in ['.yaml', '.yml']:
                    return yaml.safe_load(f)
                elif ext == '.json':
                    return json.load(f)
                else:
                    raise ValueError(f"Unsupported config format: {ext}")
        except Exception as e:
            raise Exception(f"Failed to load config from {filepath}: {e}")
    
    @staticmethod
    def save_config(config: Dict[str, Any], filepath: str):
        """
        保存配置到文件
        
        Args:
            config: 配置字典
            filepath: 保存路径
        """
        _, ext = os.path.splitext(filepath)
        ext = ext.lower()
        
        # 创建目录
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            if ext in ['.yaml', '.yml']:
                yaml.dump(config, f, default_flow_style=False, indent=2)
            elif ext == '.json':
                json.dump(config, f, indent=2)
            else:
                raise ValueError(f"Unsupported config format: {ext}")
    
    @staticmethod
    def validate_config(config: Dict[str, Any], required_keys: list) -> bool:
        """
        验证配置是否包含必需的键
        
        Args:
            config: 配置字典
            required_keys: 必需的键列表
            
        Returns:
            bool: 验证是否通过
        """
        missing_keys = [key for key in required_keys if key not in config]
        if missing_keys:
            print(f"Missing required config keys: {missing_keys}")
            return False
        return True
    
    @staticmethod
    def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        合并配置，override_config优先级更高
        
        Args:
            base_config: 基础配置
            override_config: 覆盖配置
            
        Returns:
            Dict[str, Any]: 合并后的配置
        """
        merged = base_config.copy()
        
        for key, value in override_config.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                # 递归合并嵌套字典
                merged[key] = ConfigLoader.merge_configs(merged[key], value)
            else:
                merged[key] = value
        
        return merged


def create_default_config() -> Dict[str, Any]:
    """
    创建默认配置
    
    Returns:
        Dict[str, Any]: 默认配置字典
    """
    return {
        'simulation': {
            'simulator_type': 'mujoco',
            'model_path': 'robot/model/RM_Serial_Wheeled-leg_Robot/mjcf/RM_Serial_Wheeled-leg_Robot_wiki.xml',
            'time_step': 0.002,
            'gravity': [0, 0, -9.81],
            'control_mode': 'torque',
            'enable_viewer': False
        },
        'controller': {
            'type': 'balance',
            'parameters': {
                'kp': 100.0,
                'kd': 10.0,
                'ki': 0.0,
                'max_torque': 30.0,
                'target_height': 0.8
            }
        },
        'experiment': {
            'max_steps': 5000,
            'log_data': True,
            'save_metrics': True,
            'render': False
        },
        'logging': {
            'log_dir': 'logs',
            'log_level': 'INFO',
            'save_state_history': True,
            'save_action_history': True
        }
    }