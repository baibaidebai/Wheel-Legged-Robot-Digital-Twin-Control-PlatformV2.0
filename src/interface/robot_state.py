"""
机器人状态接口
提供标准化的状态获取和处理功能
"""
import numpy as np
from typing import Dict, Any, List, Optional


class RobotStateInterface:
    """
    机器人状态接口类
    统一处理来自不同仿真器的状态数据
    """
    
    def __init__(self, model_info: Dict[str, Any]):
        """
        初始化状态接口
        
        Args:
            model_info: 模型信息字典，来自仿真器的 get_model_info()
        """
        self.model_info = model_info
        self.nq = model_info['nq']
        self.nv = model_info['nv']
        self.nu = model_info['nu']
        
        # 关节信息
        self.joint_names = model_info['joint_names']
        self.actuator_names = model_info['actuator_names']
        
        # 状态缓存
        self._current_state = None
        self._previous_state = None
        
    def update_state(self, raw_state: Dict[str, Any]):
        """
        更新当前状态
        
        Args:
            raw_state: 来自仿真器的原始状态数据
        """
        self._previous_state = self._current_state
        self._current_state = raw_state.copy()
    
    def get_qpos(self) -> np.ndarray:
        """
        获取关节位置向量
        
        Returns:
            np.ndarray: 关节位置数组
        """
        if self._current_state is None:
            raise RuntimeError("State not initialized. Call update_state() first.")
        return self._current_state['qpos']
    
    def get_qvel(self) -> np.ndarray:
        """
        获取关节速度向量
        
        Returns:
            np.ndarray: 关节速度数组
        """
        if self._current_state is None:
            raise RuntimeError("State not initialized. Call update_state() first.")
        return self._current_state['qvel']
    
    def get_joint_position(self, joint_name: str) -> float:
        """
        获取指定关节的位置
        
        Args:
            joint_name: 关节名称
            
        Returns:
            float: 关节位置值
        """
        if joint_name not in self.joint_names:
            raise ValueError(f"Joint '{joint_name}' not found. Available joints: {self.joint_names}")
        
        joint_idx = self.joint_names.index(joint_name)
        return float(self.get_qpos()[joint_idx])
    
    def get_joint_velocity(self, joint_name: str) -> float:
        """
        获取指定关节的速度
        
        Args:
            joint_name: 关节名称
            
        Returns:
            float: 关节速度值
        """
        # 注意：MuJoCo中qvel的索引可能与qpos不同
        # 这里简化处理，实际应用中需要更精确的映射
        if joint_name not in self.joint_names:
            raise ValueError(f"Joint '{joint_name}' not found. Available joints: {self.joint_names}")
        
        joint_idx = self.joint_names.index(joint_name)
        return float(self.get_qvel()[joint_idx])
    
    def get_base_pose(self) -> Dict[str, np.ndarray]:
        """
        获取基座姿态信息
        
        Returns:
            Dict[str, np.ndarray]: 包含位置和姿态的字典
        """
        if self._current_state is None:
            raise RuntimeError("State not initialized. Call update_state() first.")
        
        qpos = self.get_qpos()
        # 假设前3个是基座位置，接下来4个是基座四元数
        # 实际映射需要根据具体模型定义
        position = qpos[:3]
        orientation = qpos[3:7] if len(qpos) >= 7 else np.array([1, 0, 0, 0])
        
        return {
            'position': position,
            'orientation': orientation
        }
    
    def get_base_velocity(self) -> Dict[str, np.ndarray]:
        """
        获取基座速度信息
        
        Returns:
            Dict[str, np.ndarray]: 包含线速度和角速度的字典
        """
        if self._current_state is None:
            raise RuntimeError("State not initialized. Call update_state() first.")
        
        qvel = self.get_qvel()
        # 假设前3个是基座线速度，接下来3个是基座角速度
        linear_velocity = qvel[:3]
        angular_velocity = qvel[3:6] if len(qvel) >= 6 else np.zeros(3)
        
        return {
            'linear': linear_velocity,
            'angular': angular_velocity
        }
    
    def get_actuator_force(self) -> np.ndarray:
        """
        获取执行器力
        
        Returns:
            np.ndarray: 执行器力数组
        """
        if self._current_state is None:
            raise RuntimeError("State not initialized. Call update_state() first.")
        return self._current_state.get('actuator_force', np.zeros(self.nu))
    
    def get_contact_info(self) -> Dict[str, Any]:
        """
        获取接触信息
        
        Returns:
            Dict[str, Any]: 接触信息字典
        """
        if self._current_state is None:
            raise RuntimeError("State not initialized. Call update_state() first.")
        return self._current_state.get('contact', {})
    
    def get_state_dict(self) -> Dict[str, Any]:
        """
        获取完整的状态字典
        
        Returns:
            Dict[str, Any]: 包含所有状态信息的字典
        """
        if self._current_state is None:
            raise RuntimeError("State not initialized. Call update_state() first.")
        
        return {
            'time': self._current_state['time'],
            'qpos': self.get_qpos(),
            'qvel': self.get_qvel(),
            'base_pose': self.get_base_pose(),
            'base_velocity': self.get_base_velocity(),
            'actuator_force': self.get_actuator_force(),
            'contact': self.get_contact_info()
        }
    
    def get_state_derivative(self) -> Dict[str, np.ndarray]:
        """
        计算状态导数（如果前一状态可用）
        
        Returns:
            Dict[str, np.ndarray]: 状态变化率
        """
        if self._previous_state is None or self._current_state is None:
            return {
                'qpos_dot': np.zeros(self.nq),
                'qvel_dot': np.zeros(self.nv)
            }
        
        dt = self._current_state['time'] - self._previous_state['time']
        if dt <= 0:
            return {
                'qpos_dot': np.zeros(self.nq),
                'qvel_dot': np.zeros(self.nv)
            }
        
        qpos_dot = (self._current_state['qpos'] - self._previous_state['qpos']) / dt
        qvel_dot = (self._current_state['qvel'] - self._previous_state['qvel']) / dt
        
        return {
            'qpos_dot': qpos_dot,
            'qvel_dot': qvel_dot
        }
    
    def get_joint_limits(self, joint_name: str) -> Optional[List[float]]:
        """
        获取关节限制范围
        
        Args:
            joint_name: 关节名称
            
        Returns:
            Optional[List[float]]: [min, max] 范围，如果无限制则返回None
        """
        # 这需要从模型信息中获取，简化实现
        # 实际应用中应该从joint_info中获取
        return None