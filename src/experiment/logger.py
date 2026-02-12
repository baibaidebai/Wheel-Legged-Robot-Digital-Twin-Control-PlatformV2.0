"""
实验日志系统
记录实验过程中的各种信息和数据
"""
import os
import json
import csv
from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np


class ExperimentLogger:
    """
    实验日志记录器
    负责记录实验配置、过程数据和结果
    """
    
    def __init__(self, log_dir: str = "logs", experiment_name: str = None):
        """
        初始化日志记录器
        
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = os.path.join(log_dir, self.experiment_name)
        
        # 创建日志目录
        os.makedirs(self.experiment_dir, exist_ok=True)
        
        # 日志文件路径
        self.config_file = os.path.join(self.experiment_dir, "config.json")
        self.metrics_file = os.path.join(self.experiment_dir, "metrics.json")
        self.state_log_file = os.path.join(self.experiment_dir, "state_log.csv")
        self.action_log_file = os.path.join(self.experiment_dir, "action_log.csv")
        self.event_log_file = os.path.join(self.experiment_dir, "event_log.txt")
        
        # CSV写入器
        self.state_writer = None
        self.action_writer = None
        self.state_file_handle = None
        self.action_file_handle = None
        
        # 缓存数据
        self.metrics = {}
        self.events = []
        
        print(f"Logger initialized. Log directory: {self.experiment_dir}")
    
    def log_config(self, config: Dict[str, Any]):
        """
        记录实验配置
        
        Args:
            config: 配置字典
        """
        # 添加时间戳和实验信息
        log_config = {
            'experiment_name': self.experiment_name,
            'timestamp': datetime.now().isoformat(),
            'config': config
        }
        
        with open(self.config_file, 'w') as f:
            json.dump(log_config, f, indent=2, default=self._json_serializer)
        
        print(f"Configuration logged to {self.config_file}")
    
    def log_metrics(self, metrics: Dict[str, Any]):
        """
        记录性能指标
        
        Args:
            metrics: 指标字典
        """
        self.metrics.update(metrics)
        
        # 添加时间戳
        metrics_with_time = {
            'timestamp': datetime.now().isoformat(),
            **metrics
        }
        
        with open(self.metrics_file, 'w') as f:
            json.dump(metrics_with_time, f, indent=2, default=self._json_serializer)
    
    def initialize_state_logging(self, state_keys: List[str]):
        """
        初始化状态日志记录
        
        Args:
            state_keys: 要记录的状态键名列表
        """
        self.state_file_handle = open(self.state_log_file, 'w', newline='')
        self.state_writer = csv.writer(self.state_file_handle)
        
        # 写入表头
        header = ['step', 'time'] + state_keys
        self.state_writer.writerow(header)
    
    def log_state(self, step: int, time: float, state: Dict[str, Any]):
        """
        记录状态数据
        
        Args:
            step: 当前步数
            time: 当前时间
            state: 状态字典
        """
        if self.state_writer is None:
            raise RuntimeError("State logging not initialized. Call initialize_state_logging() first.")
        
        # 提取要记录的状态值
        row = [step, time]
        for key in self.state_writer.fieldnames[2:]:  # 跳过step和time
            if key in state:
                value = state[key]
                if isinstance(value, np.ndarray):
                    # 对于数组，记录其范数
                    row.append(float(np.linalg.norm(value)))
                else:
                    row.append(float(value))
            else:
                row.append(0.0)
        
        self.state_writer.writerow(row)
    
    def initialize_action_logging(self, action_dim: int):
        """
        初始化动作日志记录
        
        Args:
            action_dim: 动作维度
        """
        self.action_file_handle = open(self.action_log_file, 'w', newline='')
        self.action_writer = csv.writer(self.action_file_handle)
        
        # 写入表头
        header = ['step', 'time'] + [f'action_{i}' for i in range(action_dim)]
        self.action_writer.writerow(header)
    
    def log_action(self, step: int, time: float, action: np.ndarray):
        """
        记录动作数据
        
        Args:
            step: 当前步数
            time: 当前时间
            action: 动作数组
        """
        if self.action_writer is None:
            raise RuntimeError("Action logging not initialized. Call initialize_action_logging() first.")
        
        row = [step, time] + action.tolist()
        self.action_writer.writerow(row)
    
    def log_event(self, event_type: str, message: str, data: Optional[Dict[str, Any]] = None):
        """
        记录事件
        
        Args:
            event_type: 事件类型
            message: 事件消息
            data: 附加数据
        """
        event = {
            'timestamp': datetime.now().isoformat(),
            'type': event_type,
            'message': message,
            'data': data
        }
        
        self.events.append(event)
        
        # 写入事件日志文件
        with open(self.event_log_file, 'a') as f:
            f.write(f"[{event['timestamp']}] {event_type}: {message}\n")
            if data:
                f.write(f"  Data: {json.dumps(data, default=self._json_serializer)}\n")
    
    def log_step(self, step: int, time: float, state: Dict[str, Any], action: np.ndarray):
        """
        记录完整步信息
        
        Args:
            step: 步数
            time: 时间
            state: 状态
            action: 动作
        """
        if self.state_writer is not None:
            # 记录状态（简化版本，只记录关键指标）
            simplified_state = {
                'base_height': state.get('base_pose', {}).get('position', [0, 0, 0])[2],
                'base_roll': state.get('base_pose', {}).get('orientation', [0, 0, 0, 1])[0],
                'base_pitch': state.get('base_pose', {}).get('orientation', [0, 0, 0, 1])[1],
                'energy': np.sum(np.abs(action * state.get('qvel', np.zeros_like(action))))
            }
            self.log_state(step, time, simplified_state)
        
        if self.action_writer is not None:
            self.log_action(step, time, action)
    
    def get_summary(self) -> Dict[str, Any]:
        """
        获取实验摘要
        
        Returns:
            Dict[str, Any]: 实验摘要信息
        """
        return {
            'experiment_name': self.experiment_name,
            'log_directory': self.experiment_dir,
            'metrics': self.metrics,
            'event_count': len(self.events),
            'files': {
                'config': self.config_file,
                'metrics': self.metrics_file,
                'state_log': self.state_log_file,
                'action_log': self.action_log_file,
                'event_log': self.event_log_file
            }
        }
    
    def close(self):
        """关闭日志文件"""
        if self.state_file_handle:
            self.state_file_handle.close()
            self.state_file_handle = None
            self.state_writer = None
        
        if self.action_file_handle:
            self.action_file_handle.close()
            self.action_file_handle = None
            self.action_writer = None
        
        print(f"Logger closed. Data saved to {self.experiment_dir}")
    
    def _json_serializer(self, obj):
        """JSON序列化辅助函数"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return str(obj)
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.close()


class DataAnalyzer:
    """
    数据分析器
    提供实验数据分析功能
    """
    
    @staticmethod
    def compute_performance_metrics(state_history: List[Dict[str, Any]], 
                                  action_history: List[np.ndarray]) -> Dict[str, float]:
        """
        计算性能指标
        
        Args:
            state_history: 状态历史
            action_history: 动作历史
            
        Returns:
            Dict[str, float]: 性能指标
        """
        if not state_history or not action_history:
            return {}
        
        metrics = {}
        
        # 计算稳定性指标
        base_heights = [s.get('base_pose', {}).get('position', [0, 0, 0])[2] 
                       for s in state_history]
        metrics['mean_height'] = float(np.mean(base_heights))
        metrics['height_variance'] = float(np.var(base_heights))
        metrics['min_height'] = float(np.min(base_heights))
        
        # 计算能耗
        energies = []
        for i, (state, action) in enumerate(zip(state_history, action_history)):
            if i > 0:
                qvel = state.get('qvel', np.zeros_like(action))
                energy = np.sum(np.abs(action * qvel))
                energies.append(energy)
        
        if energies:
            metrics['total_energy'] = float(np.sum(energies))
            metrics['mean_energy_per_step'] = float(np.mean(energies))
            metrics['max_energy_per_step'] = float(np.max(energies))
        
        # 计算控制努力
        control_efforts = [np.linalg.norm(action) for action in action_history]
        metrics['mean_control_effort'] = float(np.mean(control_efforts))
        metrics['max_control_effort'] = float(np.max(control_efforts))
        
        return metrics
    
    @staticmethod
    def analyze_state_trajectory(state_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        分析状态轨迹
        
        Args:
            state_history: 状态历史
            
        Returns:
            Dict[str, Any]: 轨迹分析结果
        """
        if not state_history:
            return {}
        
        analysis = {}
        
        # 关节位置分析
        qpos_trajectories = np.array([s['qpos'] for s in state_history])
        analysis['joint_position'] = {
            'mean': np.mean(qpos_trajectories, axis=0).tolist(),
            'std': np.std(qpos_trajectories, axis=0).tolist(),
            'range': (np.min(qpos_trajectories, axis=0).tolist(),
                     np.max(qpos_trajectories, axis=0).tolist())
        }
        
        # 关节速度分析
        qvel_trajectories = np.array([s['qvel'] for s in state_history])
        analysis['joint_velocity'] = {
            'mean': np.mean(qvel_trajectories, axis=0).tolist(),
            'std': np.std(qvel_trajectories, axis=0).tolist(),
            'max': np.max(np.abs(qvel_trajectories), axis=0).tolist()
        }
        
        return analysis