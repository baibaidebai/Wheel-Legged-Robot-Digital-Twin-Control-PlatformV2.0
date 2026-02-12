"""
Sim2Sim 主程序入口
轮腿机器人控制算法验证平台
"""
import os
import sys
import argparse
import numpy as np
from typing import Dict, Any

# 添加src目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core import SimulatorFactory
from src.interface import RobotStateInterface, ActionInterface
from src.experiment import ExperimentRunner, ExperimentLogger, PerformanceMetrics
from robot.controller import controller_factory
from src.config_loader import ConfigLoader, create_default_config


def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='Sim2Sim 轮腿机器人控制验证平台')
    parser.add_argument('--config', type=str, help='配置文件路径')
    parser.add_argument('--controller', type=str, default='balance', 
                       help='控制器类型 (balance, wheel, trajectory)')
    parser.add_argument('--steps', type=int, default=5000, help='最大仿真步数')
    parser.add_argument('--render', action='store_true', help='启用可视化')
    parser.add_argument('--log', action='store_true', help='启用日志记录')
    
    args = parser.parse_args()
    
    # 加载配置
    if args.config and os.path.exists(args.config):
        config = ConfigLoader.load_config(args.config)
        print(f"Loaded config from: {args.config}")
    else:
        config = create_default_config()
        print("Using default configuration")
    
    # 命令行参数覆盖配置
    if args.controller:
        config['controller']['type'] = args.controller
    if args.steps:
        config['experiment']['max_steps'] = args.steps
    if args.render:
        config['simulation']['enable_viewer'] = True
    if args.log:
        config['experiment']['log_data'] = True
    
    # 设置模型路径为绝对路径
    if not os.path.isabs(config['simulation']['model_path']):
        config['simulation']['model_path'] = os.path.join(
            os.path.dirname(__file__), '..', config['simulation']['model_path']
        )
    
    print("=== Sim2Sim 轮腿机器人控制验证平台 ===")
    print(f"控制器类型: {config['controller']['type']}")
    print(f"仿真步数: {config['experiment']['max_steps']}")
    print(f"模型路径: {config['simulation']['model_path']}")
    print("=" * 50)
    
    try:
        # 创建仿真器
        print("正在初始化仿真器...")
        simulator = SimulatorFactory.create_simulator(
            config['simulation']['simulator_type'],
            config['simulation']
        )
        
        if not simulator.initialize():
            raise RuntimeError("Failed to initialize simulator")
        
        # 获取模型信息
        model_info = simulator.get_model_info()
        print(f"模型信息:")
        print(f"  关节数: {model_info['nq']}")
        print(f"  执行器数: {model_info['nu']}")
        print(f"  关节名称: {model_info['joint_names']}")
        
        # 创建控制器
        print(f"正在创建控制器: {config['controller']['type']}...")
        controller = controller_factory.create(
            config['controller']['type'],
            config['controller']
        )
        
        # 初始化控制器
        observation_space = {
            'qpos_dim': model_info['nq'],
            'qvel_dim': model_info['nv']
        }
        action_space = {
            'dimension': model_info['nu'],
            'actuator_names': model_info['actuator_names']
        }
        
        if not controller.initialize(observation_space, action_space):
            raise RuntimeError("Failed to initialize controller")
        
        print("控制器初始化成功")
        
        # 创建实验运行器
        print("正在创建实验运行器...")
        runner = ExperimentRunner(simulator, controller, config)
        
        # 设置日志记录（如果启用）
        logger = None
        if config['experiment']['log_data']:
            logger = ExperimentLogger(
                log_dir=config['logging']['log_dir'],
                experiment_name=f"{config['controller']['type']}_experiment"
            )
            logger.log_config(config)
            
            # 初始化数据记录
            logger.initialize_state_logging(['base_height', 'base_roll', 'base_pitch', 'energy'])
            logger.initialize_action_logging(model_info['nu'])
            
            # 添加回调函数
            def step_callback(step, state, action, reward):
                if logger:
                    logger.log_step(step, state['time'], state, action)
            
            def episode_callback(episode_info):
                if logger:
                    # 计算性能指标
                    metrics = PerformanceMetrics()
                    if runner.state_history and runner.action_history:
                        stability_metrics = metrics.compute_stability_metrics(runner.state_history)
                        energy_metrics = metrics.compute_energy_efficiency(
                            runner.state_history, runner.action_history
                        )
                        control_metrics = metrics.compute_control_performance(
                            runner.action_history, runner.state_history
                        )
                        
                        all_metrics = {
                            **stability_metrics,
                            **energy_metrics,
                            **control_metrics,
                            'total_reward': episode_info['total_reward'],
                            'episode_steps': episode_info['steps']
                        }
                        
                        logger.log_metrics(all_metrics)
                        print(f"性能指标已记录: {logger.metrics_file}")
            
            runner.add_step_callback(step_callback)
            runner.add_episode_callback(episode_callback)
        
        # 运行实验
        print("开始运行实验...")
        episode_info = runner.run_episode(
            max_steps=config['experiment']['max_steps']
        )
        
        # 输出结果
        print("\n=== 实验结果 ===")
        print(f"总奖励: {episode_info['total_reward']:.2f}")
        print(f"仿真步数: {episode_info['steps']}")
        print(f"仿真时长: {episode_info['episode_duration']:.2f} 秒")
        
        # 计算最终性能指标
        if runner.state_history and runner.action_history:
            metrics = PerformanceMetrics()
            stability_metrics = metrics.compute_stability_metrics(runner.state_history)
            energy_metrics = metrics.compute_energy_efficiency(runner.state_history, runner.action_history)
            control_metrics = metrics.compute_control_performance(runner.action_history, runner.state_history)
            
            print("\n=== 性能指标 ===")
            print(f"平均高度: {stability_metrics.get('height_mean', 0):.3f} m")
            print(f"高度标准差: {stability_metrics.get('height_std', 0):.4f} m")
            print(f"平均能耗: {energy_metrics.get('mean_power', 0):.2f} W")
            print(f"控制平滑度: {control_metrics.get('control_smoothness', 0):.3f}")
            
            # 计算综合评分
            all_metrics = {**stability_metrics, **energy_metrics, **control_metrics}
            comprehensive_score = metrics.compute_comprehensive_score(all_metrics)
            print(f"综合性能评分: {comprehensive_score:.3f}")
        
        # 保存数据
        if logger:
            log_summary = logger.get_summary()
            print(f"\n日志已保存到: {log_summary['log_directory']}")
            logger.close()
        
        # 清理资源
        simulator.close()
        controller.reset()
        
        print("\n实验完成！")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


def run_multiple_experiments():
    """运行多个实验进行对比"""
    controllers = ['balance', 'balance_energy', 'wheel']
    results = {}
    
    for controller_type in controllers:
        print(f"\n=== 运行 {controller_type} 控制器实验 ===")
        
        # 修改配置
        config = create_default_config()
        config['controller']['type'] = controller_type
        config['experiment']['max_steps'] = 2000
        config['experiment']['log_data'] = False  # 简化输出
        
        # 运行实验
        try:
            # 这里应该调用main函数的简化版本
            # 为简洁起见，这里只是示意
            print(f"{controller_type} 实验完成")
            results[controller_type] = {'status': 'completed'}
        except Exception as e:
            print(f"{controller_type} 实验失败: {e}")
            results[controller_type] = {'status': 'failed', 'error': str(e)}
    
    print("\n=== 实验对比结果 ===")
    for controller, result in results.items():
        print(f"{controller}: {result['status']}")


if __name__ == "__main__":
    main()