"""
轮式控制器示例
实现轮式运动控制
"""
import numpy as np
from typing import Dict, Any
from ..base_controller import BaseController


class WheelController(BaseController):
    """
    轮式控制器
    控制机器人进行轮式运动
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化轮式控制器
        
        Args:
            config: 控制器配置
        """
        super().__init__(config)
        
        # 运动控制参数
        self.linear_velocity = config.get('linear_velocity', 0.5)  # 线速度 m/s
        self.angular_velocity = config.get('angular_velocity', 0.0)  # 角速度 rad/s
        
        # PID参数
        self.wheel_kp = config.get('wheel_kp', 20.0)
        self.wheel_kd = config.get('wheel_kd', 2.0)
        
        # 轮子相关参数
        self.wheel_radius = config.get('wheel_radius', 0.0675)
        self.wheel_base = config.get('wheel_base', 0.341)  # 轮距
        
        # 目标位置
        self.target_x = config.get('target_x', 2.0)
        self.target_y = config.get('target_y', 0.0)
        
        print(f"WheelController initialized with linear_velocity={self.linear_velocity}")
    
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
            print(f"WheelController initialized. Action dimension: {self.action_dim}")
            return True
        except Exception as e:
            print(f"Failed to initialize WheelController: {e}")
            return False
    
    def reset(self) -> None:
        """重置控制器状态"""
        self._step_count = 0
        self._episode_count += 1
        self.is_running = False
        print("WheelController reset")
    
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
        current_pos = base_pose['position'][:2]  # x, y坐标
        current_vel = base_velocity['linear'][:2]
        
        # 计算到目标点的距离和角度
        target_pos = np.array([self.target_x, self.target_y])
        pos_error = target_pos - current_pos
        distance_to_target = np.linalg.norm(pos_error)
        
        # 计算期望的线速度和角速度
        if distance_to_target > 0.1:  # 距离阈值
            desired_linear_vel = self.linear_velocity
            desired_heading = np.arctan2(pos_error[1], pos_error[0])
            
            # 简化的姿态控制（假设知道当前朝向）
            current_heading = 0.0  # 简化处理
            heading_error = desired_heading - current_heading
            heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))  # 归一化到[-π,π]
            
            desired_angular_vel = 2.0 * heading_error  # 简单的比例控制
        else:
            # 到达目标，停止运动
            desired_linear_vel = 0.0
            desired_angular_vel = 0.0
        
        # 轮式运动学逆解
        left_wheel_vel = (desired_linear_vel - desired_angular_vel * self.wheel_base / 2) / self.wheel_radius
        right_wheel_vel = (desired_linear_vel + desired_angular_vel * self.wheel_base / 2) / self.wheel_radius
        
        # 获取当前轮子速度
        current_qvel = observation['qvel']
        # 假设最后两个执行器是轮子
        current_left_wheel_vel = current_qvel[-2] if len(current_qvel) >= 2 else 0.0
        current_right_wheel_vel = current_qvel[-1] if len(current_qvel) >= 2 else 0.0
        
        # PID控制轮子速度
        left_wheel_error = left_wheel_vel - current_left_wheel_vel
        right_wheel_error = right_wheel_vel - current_right_wheel_vel
        
        left_torque = self.wheel_kp * left_wheel_error - self.wheel_kd * current_left_wheel_vel
        right_torque = self.wheel_kp * right_wheel_error - self.wheel_kd * current_right_wheel_vel
        
        # 生成控制命令
        action = np.zeros(self.action_dim)
        if self.action_dim >= 6:
            # 前4个执行器控制腿部（保持平衡）
            action[0] = 10.0  # lf0
            action[1] = 10.0  # lf1
            action[2] = left_torque   # l_wheel
            action[3] = 10.0  # rf0
            action[4] = 10.0  # rf1
            action[5] = right_torque  # r_wheel
            
            # 应用力矩限制
            max_wheel_torque = 5.0  # 轮子力矩限制
            action[2] = np.clip(action[2], -max_wheel_torque, max_wheel_torque)
            action[5] = np.clip(action[5], -max_wheel_torque, max_wheel_torque)
            action[[0,1,3,4]] = np.clip(action[[0,1,3,4]], -30.0, 30.0)
        
        self._step_count += 1
        self.is_running = True
        
        return action
    
    def set_target_position(self, x: float, y: float):
        """
        设置目标位置
        
        Args:
            x: 目标x坐标
            y: 目标y坐标
        """
        self.target_x = x
        self.target_y = y
        print(f"Target position set to: ({x}, {y})")


class TrajectoryFollower(WheelController):
    """
    轨迹跟踪控制器
    跟踪预定义的轨迹
    """
    
    def __init__(self, config: Dict[str, Any]):
        """初始化轨迹跟踪控制器"""
        super().__init__(config)
        
        # 轨迹参数
        self.trajectory_type = config.get('trajectory_type', 'circle')
        self.trajectory_radius = config.get('trajectory_radius', 1.0)
        self.trajectory_frequency = config.get('trajectory_frequency', 0.5)
        
        # 轨迹跟踪参数
        self.lookahead_distance = config.get('lookahead_distance', 0.5)
        self.tracking_kp = config.get('tracking_kp', 10.0)
        
        self.trajectory_time = 0.0
        
        print(f"TrajectoryFollower initialized for {self.trajectory_type} trajectory")
    
    def step(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        轨迹跟踪控制
        
        Args:
            observation: 当前观测
            
        Returns:
            np.ndarray: 控制动作
        """
        if not self.is_initialized:
            raise RuntimeError("Controller not initialized. Call initialize() first.")
        
        # 更新轨迹时间
        dt = 0.002  # 时间步长
        self.trajectory_time += dt
        
        # 计算当前轨迹点
        if self.trajectory_type == 'circle':
            target_x = self.trajectory_radius * np.cos(2 * np.pi * self.trajectory_frequency * self.trajectory_time)
            target_y = self.trajectory_radius * np.sin(2 * np.pi * self.trajectory_frequency * self.trajectory_time)
        elif self.trajectory_type == 'line':
            target_x = self.trajectory_frequency * self.trajectory_time
            target_y = 0.0
        else:
            target_x, target_y = 0.0, 0.0
        
        # 获取当前状态
        current_pos = observation['base_pose']['position'][:2]
        current_vel = observation['base_velocity']['linear'][:2]
        
        # 计算跟踪误差
        pos_error = np.array([target_x, target_y]) - current_pos
        distance_error = np.linalg.norm(pos_error)
        
        # 简单的轨迹跟踪控制
        if distance_error > 0.01:
            desired_heading = np.arctan2(pos_error[1], pos_error[0])
            current_heading = 0.0  # 简化处理
            heading_error = desired_heading - current_heading
            
            desired_linear_vel = self.tracking_kp * distance_error
            desired_angular_vel = 3.0 * heading_error
        else:
            desired_linear_vel = 0.0
            desired_angular_vel = 0.0
        
        # 轮式运动学逆解
        left_wheel_vel = (desired_linear_vel - desired_angular_vel * self.wheel_base / 2) / self.wheel_radius
        right_wheel_vel = (desired_linear_vel + desired_angular_vel * self.wheel_base / 2) / self.wheel_radius
        
        # 获取当前轮子速度
        current_qvel = observation['qvel']
        current_left_wheel_vel = current_qvel[-2] if len(current_qvel) >= 2 else 0.0
        current_right_wheel_vel = current_qvel[-1] if len(current_qvel) >= 2 else 0.0
        
        # PID控制
        left_torque = self.wheel_kp * (left_wheel_vel - current_left_wheel_vel)
        right_torque = self.wheel_kp * (right_wheel_vel - current_right_wheel_vel)
        
        # 生成控制命令
        action = np.zeros(self.action_dim)
        if self.action_dim >= 6:
            # 腿部保持平衡
            action[0] = 15.0  # lf0
            action[1] = 15.0  # lf1
            action[2] = left_torque   # l_wheel
            action[3] = 15.0  # rf0
            action[4] = 15.0  # rf1
            action[5] = right_torque  # r_wheel
            
            # 应用限制
            action = np.clip(action, -30.0, 30.0)
        
        self._step_count += 1
        self.is_running = True
        
        return action


# 注册控制器到工厂
from ..base_controller import controller_factory

# 延迟注册，避免循环导入
def register_controllers():
    # 只注册当前文件中定义的控制器
    controller_factory.register('wheel', WheelController)
    controller_factory.register('trajectory', TrajectoryFollower)

# 在模块导入时注册
register_controllers()