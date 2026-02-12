"""
MuJoCo 仿真器实现
基于 MuJoCo 官方 Python API 的具体仿真器实现
"""
import os
import numpy as np
from typing import Dict, Any, Optional

try:
    import mujoco
    from mujoco import viewer
except ImportError:
    raise ImportError("MuJoCo not found. Please install mujoco: pip install mujoco")

from .abstract_simulator import AbstractSimulator


class MujocoSimulator(AbstractSimulator):
    """
    MuJoCo 仿真器实现
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化 MuJoCo 仿真器
        
        Args:
            config: 配置字典，必须包含 'model_path' 键
        """
        super().__init__(config)
        
        # MuJoCo 相关属性
        self.model = None
        self.data = None
        self.viewer = None
        
        # 验证模型路径
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # 控制参数
        self.control_mode = config.get('control_mode', 'torque')  # 'torque' or 'position'
        self.enable_viewer = config.get('enable_viewer', False)
        
    def initialize(self) -> bool:
        """
        初始化 MuJoCo 仿真环境
        
        Returns:
            bool: 初始化是否成功
        """
        try:
            # 加载模型
            self.model = mujoco.MjModel.from_xml_path(self.model_path)
            
            # 创建数据
            self.data = mujoco.MjData(self.model)
            
            # 设置时间步长
            self.model.opt.timestep = self.time_step
            
            # 设置重力
            if len(self.gravity) == 3:
                self.model.opt.gravity[:] = self.gravity
            
            # 初始化完成
            self._is_initialized = True
            self._time = 0.0
            
            print(f"MuJoCo simulator initialized successfully")
            print(f"Model: {self.model_path}")
            print(f"DOF: {self.model.nq}")
            print(f"Actuators: {self.model.nu}")
            
            return True
            
        except Exception as e:
            print(f"Failed to initialize MuJoCo simulator: {e}")
            return False
    
    def reset(self, initial_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        重置仿真环境
        
        Args:
            initial_state: 可选的初始状态字典，可包含:
                - qpos: 关节位置
                - qvel: 关节速度
                - time: 仿真时间
                
        Returns:
            Dict[str, Any]: 重置后的状态信息
        """
        if not self._is_initialized:
            raise RuntimeError("Simulator not initialized. Call initialize() first.")
        
        # 重置数据
        mujoco.mj_resetData(self.model, self.data)
        
        # 设置初始状态（如果提供）
        if initial_state is not None:
            if 'qpos' in initial_state and initial_state['qpos'] is not None:
                qpos = np.array(initial_state['qpos'])
                if len(qpos) == self.model.nq:
                    self.data.qpos[:] = qpos
            
            if 'qvel' in initial_state and initial_state['qvel'] is not None:
                qvel = np.array(initial_state['qvel'])
                if len(qvel) == self.model.nv:
                    self.data.qvel[:] = qvel
            
            if 'time' in initial_state:
                self._time = float(initial_state['time'])
                self.data.time = self._time
        
        # 前向动力学计算
        mujoco.mj_forward(self.model, self.data)
        
        # 启动可视化器（如果需要）
        if self.enable_viewer and self.viewer is None:
            self.viewer = viewer.launch_passive(self.model, self.data)
        
        return self.get_state()
    
    def step(self, action: np.ndarray) -> Dict[str, Any]:
        """
        执行一个仿真步长
        
        Args:
            action: 控制动作数组，维度必须与执行器数量匹配
            
        Returns:
            Dict[str, Any]: 执行后的状态信息
        """
        if not self._is_initialized:
            raise RuntimeError("Simulator not initialized. Call initialize() first.")
        
        if len(action) != self.model.nu:
            raise ValueError(f"Action dimension mismatch. Expected {self.model.nu}, got {len(action)}")
        
        # 应用控制输入
        if self.control_mode == 'torque':
            self.data.ctrl[:] = action
        elif self.control_mode == 'position':
            # 位置控制需要PD控制器
            # 这里简化处理，实际应用中需要更复杂的控制逻辑
            self.data.ctrl[:] = action
        else:
            raise ValueError(f"Unsupported control mode: {self.control_mode}")
        
        # 执行仿真步长
        mujoco.mj_step(self.model, self.data)
        
        # 更新时间
        self._time = self.data.time
        
        # 更新可视化器
        if self.viewer is not None:
            self.viewer.sync()
        
        return self.get_state()
    
    def get_state(self) -> Dict[str, Any]:
        """
        获取当前仿真状态
        
        Returns:
            Dict[str, Any]: 状态字典，包含:
                - qpos: 关节位置
                - qvel: 关节速度
                - time: 当前时间
                - actuator_force: 执行器力
                - contact: 接触信息
        """
        if not self._is_initialized:
            raise RuntimeError("Simulator not initialized. Call initialize() first.")
        
        state = {
            'qpos': np.copy(self.data.qpos),
            'qvel': np.copy(self.data.qvel),
            'time': self._time,
            'actuator_force': np.copy(self.data.actuator_force),
            'contact': {
                'ncon': self.data.ncon,  # 接触点数量
                'geom1': [self.model.geom_id2name(self.data.contact[i].geom1) 
                         for i in range(min(self.data.ncon, 10))],  # 前10个接触几何体
                'geom2': [self.model.geom_id2name(self.data.contact[i].geom2) 
                         for i in range(min(self.data.ncon, 10))]
            }
        }
        
        return state
    
    def set_state(self, state: Dict[str, Any]) -> bool:
        """
        设置仿真状态
        
        Args:
            state: 状态字典，必须包含 qpos 和 qvel
            
        Returns:
            bool: 设置是否成功
        """
        if not self._is_initialized:
            raise RuntimeError("Simulator not initialized. Call initialize() first.")
        
        try:
            if 'qpos' in state:
                self.data.qpos[:] = np.array(state['qpos'])
            
            if 'qvel' in state:
                self.data.qvel[:] = np.array(state['qvel'])
            
            if 'time' in state:
                self._time = float(state['time'])
                self.data.time = self._time
            
            # 前向动力学计算
            mujoco.mj_forward(self.model, self.data)
            
            return True
            
        except Exception as e:
            print(f"Failed to set state: {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            Dict[str, Any]: 模型信息字典
        """
        if not self._is_initialized:
            raise RuntimeError("Simulator not initialized. Call initialize() first.")
        
        info = {
            'nq': self.model.nq,           # 位置变量数量
            'nv': self.model.nv,           # 速度变量数量
            'nu': self.model.nu,           # 执行器数量
            'body_names': [self.model.body(i).name for i in range(self.model.nbody)],
            'joint_names': [self.model.joint(i).name for i in range(self.model.njnt)],
            'actuator_names': [self.model.actuator(i).name for i in range(self.model.nu)],
            'geom_names': [self.model.geom(i).name for i in range(self.model.ngeom)],
            'timestep': self.model.opt.timestep,
            'gravity': self.model.opt.gravity.tolist()
        }
        
        return info
    
    def get_joint_info(self) -> Dict[str, Any]:
        """
        获取关节详细信息
        
        Returns:
            Dict[str, Any]: 关节信息字典
        """
        if not self._is_initialized:
            raise RuntimeError("Simulator not initialized. Call initialize() first.")
        
        joint_info = {}
        for i in range(self.model.njnt):
            joint = self.model.jnt(i)
            joint_name = self.model.joint(i).name
            joint_info[joint_name] = {
                'type': joint.type,
                'range': [joint.range[0], joint.range[1]] if joint.range[1] > joint.range[0] else None,
                'damping': joint.damping,
                'armature': joint.armature,
                'friction_loss': joint.frictionloss
            }
        
        return joint_info
    
    def close(self):
        """
        清理仿真资源
        """
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        
        self.model = None
        self.data = None
        self._is_initialized = False
        print("MuJoCo simulator closed")