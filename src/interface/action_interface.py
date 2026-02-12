"""
动作接口
提供标准化的控制命令生成和处理功能
"""
import numpy as np
from typing import Dict, Any, List, Union
from enum import Enum


class ControlMode(Enum):
    """控制模式枚举"""
    TORQUE = "torque"
    POSITION = "position"
    VELOCITY = "velocity"
    MIXED = "mixed"


class ActionInterface:
    """
    动作接口类
    统一处理发送到不同仿真器的控制命令
    """
    
    def __init__(self, model_info: Dict[str, Any], control_mode: ControlMode = ControlMode.TORQUE):
        """
        初始化动作接口
        
        Args:
            model_info: 模型信息字典
            control_mode: 控制模式
        """
        self.model_info = model_info
        self.control_mode = control_mode
        self.nu = model_info['nu']
        self.actuator_names = model_info['actuator_names']
        
        # 控制限制
        self.torque_limits = np.ones(self.nu) * 30.0  # 默认力矩限制
        self.position_limits = None  # 位置限制从模型获取
        self.velocity_limits = np.ones(self.nu) * 100.0  # 默认速度限制
        
        # 控制命令缓存
        self._last_command = np.zeros(self.nu)
        self._command_history = []
        
    def set_control_mode(self, mode: ControlMode):
        """
        设置控制模式
        
        Args:
            mode: 控制模式
        """
        self.control_mode = mode
    
    def set_torque_limits(self, limits: Union[float, List[float], np.ndarray]):
        """
        设置力矩限制
        
        Args:
            limits: 力矩限制值，可以是标量或数组
        """
        if np.isscalar(limits):
            self.torque_limits = np.ones(self.nu) * limits
        else:
            limits = np.array(limits)
            if len(limits) == self.nu:
                self.torque_limits = limits
            else:
                raise ValueError(f"Torque limits dimension mismatch. Expected {self.nu}, got {len(limits)}")
    
    def set_velocity_limits(self, limits: Union[float, List[float], np.ndarray]):
        """
        设置速度限制
        
        Args:
            limits: 速度限制值
        """
        if np.isscalar(limits):
            self.velocity_limits = np.ones(self.nu) * limits
        else:
            limits = np.array(limits)
            if len(limits) == self.nu:
                self.velocity_limits = limits
            else:
                raise ValueError(f"Velocity limits dimension mismatch. Expected {self.nu}, got {len(limits)}")
    
    def create_torque_command(self, torques: Union[List[float], np.ndarray]) -> np.ndarray:
        """
        创建力矩控制命令
        
        Args:
            torques: 力矩值数组
            
        Returns:
            np.ndarray: 限制后的力矩命令
        """
        torques = np.array(torques)
        if len(torques) != self.nu:
            raise ValueError(f"Torque dimension mismatch. Expected {self.nu}, got {len(torques)}")
        
        # 应用力矩限制
        limited_torques = np.clip(torques, -self.torque_limits, self.torque_limits)
        
        self._last_command = limited_torques.copy()
        self._command_history.append(limited_torques.copy())
        
        return limited_torques
    
    def create_position_command(self, positions: Union[List[float], np.ndarray], 
                              kp: Union[float, List[float]] = 100.0,
                              kd: Union[float, List[float]] = 10.0) -> np.ndarray:
        """
        创建位置控制命令（PD控制）
        
        Args:
            positions: 目标位置
            kp: 比例增益
            kd: 微分增益
            
        Returns:
            np.ndarray: 计算得到的力矩命令
        """
        positions = np.array(positions)
        if len(positions) != self.nu:
            raise ValueError(f"Position dimension mismatch. Expected {self.nu}, got {len(positions)}")
        
        # 这里需要获取当前状态来计算PD控制
        # 简化实现，实际应用中需要传入状态信息
        current_positions = np.zeros(self.nu)  # 假设当前位置为0
        current_velocities = np.zeros(self.nu)  # 假设当前速度为0
        
        # PD控制计算
        if np.isscalar(kp):
            kp = np.ones(self.nu) * kp
        if np.isscalar(kd):
            kd = np.ones(self.nu) * kd
            
        position_error = positions - current_positions
        velocity_error = -current_velocities  # 目标速度为0
        
        torques = kp * position_error + kd * velocity_error
        
        # 应用力矩限制
        limited_torques = np.clip(torques, -self.torque_limits, self.torque_limits)
        
        self._last_command = limited_torques.copy()
        self._command_history.append(limited_torques.copy())
        
        return limited_torques
    
    def create_velocity_command(self, velocities: Union[List[float], np.ndarray],
                              kv: Union[float, List[float]] = 1.0) -> np.ndarray:
        """
        创建速度控制命令
        
        Args:
            velocities: 目标速度
            kv: 速度增益
            
        Returns:
            np.ndarray: 计算得到的力矩命令
        """
        velocities = np.array(velocities)
        if len(velocities) != self.nu:
            raise ValueError(f"Velocity dimension mismatch. Expected {self.nu}, got {len(velocities)}")
        
        # 简化实现，假设当前速度为0
        current_velocities = np.zeros(self.nu)
        velocity_error = velocities - current_velocities
        
        if np.isscalar(kv):
            kv = np.ones(self.nu) * kv
            
        torques = kv * velocity_error
        
        # 应用力矩限制
        limited_torques = np.clip(torques, -self.torque_limits, self.torque_limits)
        
        self._last_command = limited_torques.copy()
        self._command_history.append(limited_torques.copy())
        
        return limited_torques
    
    def create_mixed_command(self, commands: Dict[str, Any]) -> np.ndarray:
        """
        创建混合控制命令
        
        Args:
            commands: 混合命令字典，可包含 'torque', 'position', 'velocity' 键
            
        Returns:
            np.ndarray: 合成的控制命令
        """
        total_torque = np.zeros(self.nu)
        
        if 'torque' in commands:
            torques = np.array(commands['torque'])
            if len(torques) == self.nu:
                total_torque += torques
        
        if 'position' in commands:
            # 需要状态信息进行PD计算，这里简化处理
            positions = np.array(commands['position'])
            if len(positions) == self.nu:
                # 简单的比例控制
                kp = commands.get('kp', 100.0)
                if np.isscalar(kp):
                    kp = np.ones(self.nu) * kp
                total_torque += kp * positions
        
        if 'velocity' in commands:
            velocities = np.array(commands['velocity'])
            if len(velocities) == self.nu:
                kv = commands.get('kv', 1.0)
                if np.isscalar(kv):
                    kv = np.ones(self.nu) * kv
                total_torque += kv * velocities
        
        # 应用力矩限制
        limited_torques = np.clip(total_torque, -self.torque_limits, self.torque_limits)
        
        self._last_command = limited_torques.copy()
        self._command_history.append(limited_torques.copy())
        
        return limited_torques
    
    def get_last_command(self) -> np.ndarray:
        """
        获取最后发送的控制命令
        
        Returns:
            np.ndarray: 最后的控制命令
        """
        return self._last_command.copy()
    
    def get_command_history(self, max_length: int = 100) -> List[np.ndarray]:
        """
        获取命令历史
        
        Args:
            max_length: 最大历史长度
            
        Returns:
            List[np.ndarray]: 命令历史列表
        """
        return self._command_history[-max_length:]
    
    def clear_command_history(self):
        """清空命令历史"""
        self._command_history.clear()
    
    def validate_command(self, command: np.ndarray) -> bool:
        """
        验证控制命令的有效性
        
        Args:
            command: 控制命令
            
        Returns:
            bool: 命令是否有效
        """
        if len(command) != self.nu:
            return False
        
        if self.control_mode == ControlMode.TORQUE:
            # 检查力矩限制
            return np.all(np.abs(command) <= self.torque_limits)
        elif self.control_mode == ControlMode.POSITION:
            # 位置控制通常不限制输出范围
            return True
        elif self.control_mode == ControlMode.VELOCITY:
            # 检查速度限制
            return np.all(np.abs(command) <= self.velocity_limits)
        else:
            return True
    
    def get_action_space_info(self) -> Dict[str, Any]:
        """
        获取动作空间信息
        
        Returns:
            Dict[str, Any]: 动作空间描述
        """
        return {
            'control_mode': self.control_mode.value,
            'dimension': self.nu,
            'actuator_names': self.actuator_names,
            'torque_limits': self.torque_limits.tolist(),
            'velocity_limits': self.velocity_limits.tolist()
        }