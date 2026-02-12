"""
平衡控制器示例
实现简单的PID平衡控制
"""
import numpy as np
from typing import Dict, Any
from ..base_controller import BaseController


class BalanceController(BaseController):
    """
    平衡控制器
    使用PID控制维持机器人平衡
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化平衡控制器
        
        Args:
            config: 控制器配置
        """
        super().__init__(config)
        
        # PID参数
        self.kp = config.get('kp', 100.0)  # 比例增益
        self.kd = config.get('kd', 10.0)   # 微分增益
        self.ki = config.get('ki', 0.0)    # 积分增益
        
        # 目标状态
        self.target_height = config.get('target_height', 0.8)
        self.target_orientation = config.get('target_orientation', 0.0)
        
        # 积分项
        self.integral_error = 0.0
        self.previous_error = 0.0
        
        # 控制限制
        self.max_torque = config.get('max_torque', 30.0)
        self.max_integral = config.get('max_integral', 10.0)
        
        print(f"BalanceController initialized with kp={self.kp}, kd={self.kd}, ki={self.ki}")
    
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
        try:
            self.action_dim = action_space['dimension']
            self.is_initialized = True
            print(f"BalanceController initialized. Action dimension: {self.action_dim}")
            return True
        except Exception as e:
            print(f"Failed to initialize BalanceController: {e}")
            return False
    
    def reset(self) -> None:
        """重置控制器状态"""
        self.integral_error = 0.0
        self.previous_error = 0.0
        self._step_count = 0
        self._episode_count += 1
        self.is_running = False
        print("BalanceController reset")
    
    def step(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        执行控制步骤
        
        Args:
            observation: 当前观测
            
        Returns:
            np.ndarray: 控制动作
        """
        if not self.is_initialized:
            raise RuntimeError("Controller not initialized. Call initialize() first.")
        
        # 获取当前状态
        base_pose = observation['base_pose']
        base_velocity = observation['base_velocity']
        qpos = observation['qpos']
        qvel = observation['qvel']
        
        # 提取高度和姿态信息
        current_height = base_pose['position'][2]  # z坐标
        current_orientation = self._get_orientation_angle(base_pose['orientation'])
        
        # 计算误差
        height_error = self.target_height - current_height
        orientation_error = self.target_orientation - current_orientation
        
        # 计算误差导数
        dt = 0.002  # 假设时间步长
        height_error_dot = (height_error - self.previous_error) / dt if self._step_count > 0 else 0.0
        self.previous_error = height_error
        
        # 更新积分项
        self.integral_error += height_error * dt
        self.integral_error = np.clip(self.integral_error, -self.max_integral, self.max_integral)
        
        # PID控制计算
        height_control = (self.kp * height_error + 
                         self.kd * height_error_dot + 
                         self.ki * self.integral_error)
        
        # 姿态控制（简化）
        orientation_control = 50.0 * orientation_error  # 简单的比例控制
        
        # 生成控制命令
        # 假设前4个执行器控制腿部，后2个控制轮子
        action = np.zeros(self.action_dim)
        
        if self.action_dim >= 6:
            # 腿部关节控制
            action[0] = height_control + orientation_control  # lf0
            action[1] = height_control - orientation_control  # lf1
            action[2] = 0.0  # l_wheel
            action[3] = height_control - orientation_control  # rf0
            action[4] = height_control + orientation_control  # rf1
            action[5] = 0.0  # r_wheel
            
            # 应用力矩限制
            action = np.clip(action, -self.max_torque, self.max_torque)
        
        self._step_count += 1
        self.is_running = True
        
        return action


# 注册控制器到工厂
from ..base_controller import controller_factory

# 延迟注册，避免循环导入
def register_controllers():
    controller_factory.register('balance', BalanceController)
    controller_factory.register('balance_energy', EnergyShapingController)

# 在模块导入时注册
register_controllers()


# 注册控制器到工厂
from ..base_controller import controller_factory

# 延迟注册，避免循环导入
def register_controllers():
    controller_factory.register('balance', BalanceController)
    controller_factory.register('balance_energy', EnergyShapingController)

# 在模块导入时注册
register_controllers()


def _get_orientation_angle(self, quaternion: np.ndarray) -> float:
        """
        从四元数提取姿态角（简化实现）
        
        Args:
            quaternion: 四元数 [w, x, y, z]
            
        Returns:
            float: 姿态角（弧度）
        """
        # 简化：假设主要绕y轴旋转
        w, x, y, z = quaternion
        # 计算绕y轴的旋转角
        angle = 2 * np.arctan2(x * z + w * y, w * w - x * x - y * y + z * z)
        return angle
    
def set_pid_parameters(self, kp: float = None, kd: float = None, ki: float = None):
        """
        设置PID参数
        
        Args:
            kp: 比例增益
            kd: 微分增益
            ki: 积分增益
        """
        if kp is not None:
            self.kp = kp
        if kd is not None:
            self.kd = kd
        if ki is not None:
            self.ki = ki
        
        print(f"PID parameters updated: kp={self.kp}, kd={self.kd}, ki={self.ki}")


class EnergyShapingController(BalanceController):
    """
    能量塑造平衡控制器
    使用能量方法实现更稳定的平衡控制
    """
    
    def __init__(self, config: Dict[str, Any]):
        """初始化能量塑造控制器"""
        super().__init__(config)
        
        # 能量控制参数
        self.energy_kp = config.get('energy_kp', 50.0)
        self.damping_kd = config.get('damping_kd', 5.0)
        
        print(f"EnergyShapingController initialized with energy_kp={self.energy_kp}")
    
    def step(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        能量塑造控制
        
        Args:
            observation: 当前观测
            
        Returns:
            np.ndarray: 控制动作
        """
        if not self.is_initialized:
            raise RuntimeError("Controller not initialized. Call initialize() first.")
        
        # 获取状态
        qpos = observation['qpos']
        qvel = observation['qvel']
        base_height = observation['base_pose']['position'][2]
        
        # 计算总机械能（势能 + 动能）
        potential_energy = 9.81 * base_height  # 简化质量为1
        kinetic_energy = 0.5 * np.sum(qvel**2)
        total_energy = potential_energy + kinetic_energy
        
        # 目标能量
        target_energy = 9.81 * self.target_height
        
        # 能量误差
        energy_error = target_energy - total_energy
        
        # 能量控制律
        energy_control = self.energy_kp * energy_error
        
        # 添加阻尼项
        damping_control = -self.damping_kd * np.sum(np.abs(qvel))
        
        # 生成控制命令
        action = np.zeros(self.action_dim)
        if self.action_dim >= 6:
            control_signal = energy_control + damping_control
            action[:4] = control_signal  # 腿部关节
            action[4:6] = 0.0  # 轮子关节
            
            # 应用限制
            action = np.clip(action, -self.max_torque, self.max_torque)
        
        self._step_count += 1
        self.is_running = True
        
        return action