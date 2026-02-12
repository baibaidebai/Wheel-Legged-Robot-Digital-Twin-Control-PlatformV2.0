"""
实验运行器
管理仿真实验的执行流程和配置
"""
import time
import json
from typing import Dict, Any, Callable, Optional, List
from datetime import datetime
import numpy as np

from ..core.abstract_simulator import AbstractSimulator
from ..interface.robot_state import RobotStateInterface
from ..interface.action_interface import ActionInterface


class ExperimentRunner:
    """
    实验运行器类
    管理完整的仿真实验流程
    """
    
    def __init__(self, simulator: AbstractSimulator, 
                 controller: Callable,
                 config: Dict[str, Any]):
        """
        初始化实验运行器
        
        Args:
            simulator: 仿真器实例
            controller: 控制器函数
            config: 实验配置
        """
        self.simulator = simulator
        self.controller = controller
        self.config = config
        
        # 初始化接口
        model_info = simulator.get_model_info()
        self.state_interface = RobotStateInterface(model_info)
        self.action_interface = ActionInterface(model_info)
        
        # 实验状态
        self.is_running = False
        self.current_step = 0
        self.start_time = None
        self.experiment_id = self._generate_experiment_id()
        
        # 数据记录
        self.state_history = []
        self.action_history = []
        self.reward_history = []
        
        # 回调函数
        self.step_callbacks = []
        self.episode_callbacks = []
        
    def _generate_experiment_id(self) -> str:
        """生成实验ID"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"exp_{timestamp}"
    
    def add_step_callback(self, callback: Callable):
        """
        添加步回调函数
        
        Args:
            callback: 回调函数，接收 (step, state, action, reward) 参数
        """
        self.step_callbacks.append(callback)
    
    def add_episode_callback(self, callback: Callable):
        """
        添加回合回调函数
        
        Args:
            callback: 回调函数，接收 (episode_info) 参数
        """
        self.episode_callbacks.append(callback)
    
    def run_episode(self, max_steps: int = 1000, 
                   initial_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        运行单个回合
        
        Args:
            max_steps: 最大步数
            initial_state: 初始状态
            
        Returns:
            Dict[str, Any]: 回合统计信息
        """
        if not self.simulator._is_initialized:
            self.simulator.initialize()
        
        # 重置环境
        state = self.simulator.reset(initial_state)
        self.state_interface.update_state(state)
        
        # 清空历史记录
        self.state_history = []
        self.action_history = []
        self.reward_history = []
        
        # 初始化实验
        self.current_step = 0
        self.start_time = time.time()
        self.is_running = True
        
        episode_reward = 0.0
        
        try:
            for step in range(max_steps):
                if not self.is_running:
                    break
                
                # 获取当前观测
                observation = self.state_interface.get_state_dict()
                
                # 调用控制器
                action = self.controller(observation)
                
                # 应用控制命令
                control_command = self.action_interface.create_torque_command(action)
                next_state = self.simulator.step(control_command)
                
                # 更新状态接口
                self.state_interface.update_state(next_state)
                
                # 计算奖励（简单示例）
                reward = self._compute_reward(observation, next_state)
                episode_reward += reward
                
                # 记录数据
                self.state_history.append(observation)
                self.action_history.append(control_command)
                self.reward_history.append(reward)
                
                # 调用步回调
                for callback in self.step_callbacks:
                    try:
                        callback(step, observation, control_command, reward)
                    except Exception as e:
                        print(f"Warning: Step callback failed: {e}")
                
                self.current_step = step + 1
                
                # 检查终止条件
                if self._check_termination(observation, next_state):
                    break
            
        except Exception as e:
            print(f"Error during episode execution: {e}")
            raise
        finally:
            self.is_running = False
        
        # 计算回合统计
        episode_info = {
            'experiment_id': self.experiment_id,
            'episode_duration': time.time() - self.start_time,
            'steps': self.current_step,
            'total_reward': episode_reward,
            'final_state': self.state_interface.get_state_dict(),
            'config': self.config
        }
        
        # 调用回合回调
        for callback in self.episode_callbacks:
            try:
                callback(episode_info)
            except Exception as e:
                print(f"Warning: Episode callback failed: {e}")
        
        return episode_info
    
    def _compute_reward(self, state: Dict[str, Any], next_state: Dict[str, Any]) -> float:
        """
        计算奖励函数（需要根据具体任务定制）
        
        Args:
            state: 当前状态
            next_state: 下一状态
            
        Returns:
            float: 奖励值
        """
        # 简单的奖励函数示例：惩罚偏离平衡点
        qpos = next_state['qpos']
        # 假设平衡点为qpos=0，越接近0奖励越高
        balance_reward = -np.sum(qpos**2)
        
        # 惩罚过大速度
        qvel = next_state['qvel']
        velocity_penalty = -0.01 * np.sum(qvel**2)
        
        # 鼓励保持站立
        height = next_state['qpos'][2] if len(qpos) > 2 else 0
        standing_reward = 10.0 if height > 0.5 else -10.0
        
        return balance_reward + velocity_penalty + standing_reward
    
    def _check_termination(self, state: Dict[str, Any], next_state: Dict[str, Any]) -> bool:
        """
        检查终止条件
        
        Args:
            state: 当前状态
            next_state: 下一状态
            
        Returns:
            bool: 是否应该终止
        """
        # 高度过低则终止
        height = next_state['qpos'][2] if len(next_state['qpos']) > 2 else 0
        if height < 0.3:
            return True
        
        # 倾斜角度过大则终止
        if len(next_state['qpos']) > 3:
            angle = next_state['qpos'][3]  # 假设第4个是倾角
            if abs(angle) > 0.5:  # 30度
                return True
        
        return False
    
    def get_state_history(self) -> List[Dict[str, Any]]:
        """获取状态历史"""
        return self.state_history
    
    def get_action_history(self) -> List[np.ndarray]:
        """获取动作历史"""
        return self.action_history
    
    def get_reward_history(self) -> List[float]:
        """获取奖励历史"""
        return self.reward_history
    
    def save_data(self, filepath: str):
        """
        保存实验数据
        
        Args:
            filepath: 保存路径
        """
        experiment_data = {
            'experiment_id': self.experiment_id,
            'config': self.config,
            'state_history': [self._numpy_to_list(s) for s in self.state_history],
            'action_history': [self._numpy_to_list(a) for a in self.action_history],
            'reward_history': self.reward_history,
            'meta_info': {
                'start_time': self.start_time,
                'steps': len(self.state_history)
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(experiment_data, f, indent=2)
        
        print(f"Experiment data saved to {filepath}")
    
    def _numpy_to_list(self, data):
        """将numpy数组转换为列表以便JSON序列化"""
        if isinstance(data, np.ndarray):
            return data.tolist()
        elif isinstance(data, dict):
            return {k: self._numpy_to_list(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._numpy_to_list(item) for item in data]
        else:
            return data
    
    def stop(self):
        """停止当前实验"""
        self.is_running = False