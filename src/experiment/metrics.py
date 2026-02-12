"""
性能指标计算模块
提供各种机器人控制性能评估指标
"""
import numpy as np
from typing import Dict, Any, List, Tuple
from scipy import signal


class PerformanceMetrics:
    """
    性能指标计算类
    计算各种控制性能指标
    """
    
    def __init__(self):
        """初始化性能指标计算器"""
        self.metrics_history = []
    
    def compute_tracking_performance(self, 
                                   reference_trajectory: np.ndarray,
                                   actual_trajectory: np.ndarray) -> Dict[str, float]:
        """
        计算轨迹跟踪性能指标
        
        Args:
            reference_trajectory: 参考轨迹 [N x dim]
            actual_trajectory: 实际轨迹 [N x dim]
            
        Returns:
            Dict[str, float]: 跟踪性能指标
        """
        if len(reference_trajectory) != len(actual_trajectory):
            raise ValueError("Trajectory lengths must match")
        
        error = reference_trajectory - actual_trajectory
        error_norm = np.linalg.norm(error, axis=1)
        
        metrics = {
            'rmse': float(np.sqrt(np.mean(error_norm**2))),  # 均方根误差
            'max_error': float(np.max(error_norm)),          # 最大误差
            'mean_error': float(np.mean(error_norm)),        # 平均误差
            'std_error': float(np.std(error_norm)),          # 误差标准差
            'tracking_accuracy': float(1.0 - np.mean(error_norm))  # 跟踪精度
        }
        
        return metrics
    
    def compute_stability_metrics(self, 
                                state_history: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        计算稳定性指标
        
        Args:
            state_history: 状态历史列表
            
        Returns:
            Dict[str, float]: 稳定性指标
        """
        if not state_history:
            return {}
        
        # 提取基座高度
        base_heights = np.array([
            state.get('base_pose', {}).get('position', [0, 0, 0])[2]
            for state in state_history
        ])
        
        # 提取基座姿态角
        base_orientations = np.array([
            state.get('base_pose', {}).get('orientation', [1, 0, 0, 0])
            for state in state_history
        ])
        
        # 计算欧拉角（简化）
        roll_angles = np.array([2 * np.arctan2(ori[1], ori[0]) for ori in base_orientations])
        pitch_angles = np.array([2 * np.arctan2(ori[2], ori[0]) for ori in base_orientations])
        
        metrics = {
            # 高度稳定性
            'height_mean': float(np.mean(base_heights)),
            'height_std': float(np.std(base_heights)),
            'height_min': float(np.min(base_heights)),
            'height_max': float(np.max(base_heights)),
            'height_stability': float(1.0 / (1.0 + np.std(base_heights))),
            
            # 姿态稳定性
            'roll_mean': float(np.mean(np.abs(roll_angles))),
            'roll_std': float(np.std(roll_angles)),
            'pitch_mean': float(np.mean(np.abs(pitch_angles))),
            'pitch_std': float(np.std(pitch_angles)),
            
            # 综合稳定性指标
            'overall_stability': float(
                (1.0 / (1.0 + np.std(base_heights))) * 
                (1.0 / (1.0 + np.std(roll_angles))) * 
                (1.0 / (1.0 + np.std(pitch_angles)))
            )
        }
        
        return metrics
    
    def compute_energy_efficiency(self, 
                                state_history: List[Dict[str, Any]],
                                action_history: List[np.ndarray]) -> Dict[str, float]:
        """
        计算能耗效率指标
        
        Args:
            state_history: 状态历史
            action_history: 动作历史
            
        Returns:
            Dict[str, float]: 能耗效率指标
        """
        if len(state_history) != len(action_history) or len(state_history) < 2:
            return {}
        
        energies = []
        powers = []
        
        for i in range(1, len(state_history)):
            state = state_history[i]
            action = action_history[i]
            prev_state = state_history[i-1]
            
            # 计算瞬时功率
            qvel = state.get('qvel', np.zeros_like(action))
            power = np.sum(np.abs(action * qvel))
            powers.append(power)
            
            # 计算时间间隔
            dt = state.get('time', i) - prev_state.get('time', i-1)
            if dt > 0:
                energy = power * dt
                energies.append(energy)
        
        if not energies:
            return {}
        
        metrics = {
            'total_energy': float(np.sum(energies)),
            'mean_power': float(np.mean(powers)),
            'max_power': float(np.max(powers)),
            'energy_per_step': float(np.mean(energies)),
            'energy_efficiency': float(1.0 / (1.0 + np.mean(powers)))  # 功率越小效率越高
        }
        
        return metrics
    
    def compute_control_performance(self, 
                                  action_history: List[np.ndarray],
                                  state_history: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        计算控制性能指标
        
        Args:
            action_history: 动作历史
            state_history: 状态历史
            
        Returns:
            Dict[str, float]: 控制性能指标
        """
        if not action_history:
            return {}
        
        # 控制努力指标
        control_efforts = [np.linalg.norm(action) for action in action_history]
        
        # 平滑性指标（基于动作变化率）
        if len(action_history) > 1:
            action_changes = [
                np.linalg.norm(action_history[i+1] - action_history[i])
                for i in range(len(action_history)-1)
            ]
            smoothness = 1.0 / (1.0 + np.mean(action_changes))
        else:
            smoothness = 1.0
        
        metrics = {
            'mean_control_effort': float(np.mean(control_efforts)),
            'max_control_effort': float(np.max(control_efforts)),
            'control_effort_std': float(np.std(control_efforts)),
            'control_smoothness': float(smoothness),
            'control_activity': float(np.mean(control_efforts))  # 控制活跃度
        }
        
        # 如果有状态历史，计算控制响应
        if state_history and len(state_history) == len(action_history):
            # 计算状态变化率
            state_changes = []
            for i in range(1, len(state_history)):
                qpos1 = state_history[i]['qpos']
                qpos2 = state_history[i-1]['qpos']
                change = np.linalg.norm(qpos1 - qpos2)
                state_changes.append(change)
            
            if state_changes:
                metrics['mean_state_change'] = float(np.mean(state_changes))
                metrics['state_response_sensitivity'] = float(
                    np.mean(state_changes) / (np.mean(control_efforts) + 1e-8)
                )
        
        return metrics
    
    def compute_frequency_domain_metrics(self,
                                       signal_data: np.ndarray,
                                       sampling_rate: float) -> Dict[str, float]:
        """
        计算频域指标
        
        Args:
            signal_data: 信号数据
            sampling_rate: 采样率
            
        Returns:
            Dict[str, float]: 频域指标
        """
        if len(signal_data) < 2:
            return {}
        
        # 计算功率谱密度
        frequencies, psd = signal.welch(signal_data, sampling_rate)
        
        # 找到主频
        main_freq_idx = np.argmax(psd)
        main_frequency = float(frequencies[main_freq_idx])
        main_power = float(psd[main_freq_idx])
        
        # 计算频谱熵
        psd_normalized = psd / np.sum(psd)
        psd_normalized = psd_normalized[psd_normalized > 0]  # 避免log(0)
        spectral_entropy = -np.sum(psd_normalized * np.log2(psd_normalized))
        
        # 计算带宽
        total_power = np.sum(psd)
        cumulative_power = np.cumsum(psd) / total_power
        bandwidth_90 = float(frequencies[np.argmax(cumulative_power >= 0.9)])
        
        metrics = {
            'main_frequency': main_frequency,
            'main_power': main_power,
            'spectral_entropy': float(spectral_entropy),
            'bandwidth_90_percent': bandwidth_90,
            'frequency_center': float(np.sum(frequencies * psd) / np.sum(psd))
        }
        
        return metrics
    
    def compute_comprehensive_score(self, metrics_dict: Dict[str, float]) -> float:
        """
        计算综合性能评分
        
        Args:
            metrics_dict: 所有性能指标
            
        Returns:
            float: 综合评分 (0-1)
        """
        score_components = []
        
        # 稳定性贡献 (权重: 0.3)
        if 'overall_stability' in metrics_dict:
            score_components.append(0.3 * metrics_dict['overall_stability'])
        elif 'height_stability' in metrics_dict:
            score_components.append(0.3 * metrics_dict['height_stability'])
        
        # 能效贡献 (权重: 0.25)
        if 'energy_efficiency' in metrics_dict:
            score_components.append(0.25 * metrics_dict['energy_efficiency'])
        
        # 控制性能贡献 (权重: 0.25)
        if 'control_smoothness' in metrics_dict:
            score_components.append(0.25 * metrics_dict['control_smoothness'])
        elif 'mean_control_effort' in metrics_dict:
            # 控制努力越小越好
            effort_score = 1.0 / (1.0 + metrics_dict['mean_control_effort'] / 10.0)
            score_components.append(0.25 * effort_score)
        
        # 跟踪性能贡献 (权重: 0.2)
        if 'tracking_accuracy' in metrics_dict:
            score_components.append(0.2 * metrics_dict['tracking_accuracy'])
        
        return float(np.sum(score_components)) if score_components else 0.0
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """
        获取指标历史摘要
        
        Returns:
            Dict[str, Any]: 指标摘要
        """
        if not self.metrics_history:
            return {}
        
        summary = {}
        metric_keys = self.metrics_history[0].keys()
        
        for key in metric_keys:
            values = [metrics[key] for metrics in self.metrics_history if key in metrics]
            if values:
                summary[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'latest': values[-1]
                }
        
        return summary


def create_standard_metrics_suite() -> List[str]:
    """
    创建标准指标套件
    
    Returns:
        List[str]: 标准指标名称列表
    """
    return [
        'tracking_performance',
        'stability_metrics', 
        'energy_efficiency',
        'control_performance'
    ]