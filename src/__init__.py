"""
Sim2Sim 主模块
包含完整的仿真到仿真验证平台
"""

from .core import AbstractSimulator, MujocoSimulator, SimulatorFactory
from .interface import (
    RobotStateInterface, ActionInterface, ControlMode,
    ObservationWrapper, SensorNoiseModel, DomainRandomizer
)
from .experiment import ExperimentRunner, ExperimentLogger, PerformanceMetrics
from .config_loader import ConfigLoader

__all__ = [
    'AbstractSimulator',
    'MujocoSimulator', 
    'SimulatorFactory',
    'RobotStateInterface',
    'ActionInterface',
    'ControlMode',
    'ObservationWrapper',
    'SensorNoiseModel',
    'DomainRandomizer',
    'ExperimentRunner',
    'ExperimentLogger',
    'PerformanceMetrics',
    'ConfigLoader'
]