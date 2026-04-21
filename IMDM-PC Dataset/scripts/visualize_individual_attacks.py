#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ADS-B 攻击模式可视化 - 单独输出版本
1. 无大标题
2. 学术规范名称
3. 正常轨迹也是曲折的
4. 每个攻击类型单独输出一个图片
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from typing import Dict
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11

class IndividualAttackVisualizer:
    """单独攻击模式可视化器"""
    
    def __init__(self):
        self.colors = {
            'normal': '#4A90E2',
            'spoofed': '#E24A4A',
        }
        
        self.attack_academic_names = {
            1.1: 'Latitude Random Perturbation',
            1.2: 'Latitude Linear Drift',
            1.3: 'Position Random Perturbation',
            1.4: 'Position Linear Drift',
            1.5: 'Velocity-Altitude Random Perturbation',
            1.6: 'Velocity-Altitude Linear Drift',
            2.1: 'Message Random Spike Injection',
            2.2: 'Message Maximum Value Flip',
            2.3: 'Message Fixed Jump',
        }
        
        self.attack_features = {
            1.1: ('latitude', 'Geoaltitude (ft)'),
            1.2: ('latitude', 'Baroaltitude (ft)'),
            1.3: ('geoaltitude', 'Geoaltitude (ft)'),
            1.4: ('baroaltitude', 'Baroaltitude (ft)'),
            1.5: ('velocity', 'Velocity (knots)'),
            1.6: ('velocity', 'Velocity (knots)'),
            2.1: ('velocity', 'Velocity (knots)'),
            2.2: ('altitude', 'Altitude (ft)'),
            2.3: ('altitude', 'Altitude (ft)'),
        }
    
    def generate_nearly_identical_trajectory(self, attack_type: float,
                                             feature_type: str,
                                             n_points: int = 200) -> Dict:
        """
        生成几乎重合的轨迹
        
        问题3解决：正常轨迹和攻击轨迹都是曲折的，共享基础趋势
        """
        # 增加点数到200，使网格更密集
        attack_start = 60   # 30%处开始
        attack_end = 140    # 70%处结束
        
        if feature_type in ['latitude', 'geoaltitude']:
            base_value = 1200
            noise_std = 8
            attack_noise_std = 20
        elif feature_type in ['longitude', 'baroaltitude']:
            base_value = 1100
            noise_std = 7
            attack_noise_std = 18
        elif feature_type == 'velocity':
            base_value = 250
            noise_std = 2
            attack_noise_std = 5
        elif feature_type == 'altitude':
            base_value = 850
            noise_std = 6
            attack_noise_std = 15
        else:
            base_value = 1000
            noise_std = 2
            attack_noise_std = 5
        
        # 生成共同的曲折基础趋势
        t = np.linspace(0, 4*np.pi, n_points)
        base_trend = base_value + 30 * np.sin(t * 0.3) + 15 * np.cos(t * 0.7)
        
        # 问题3解决：正常轨迹 = 基础趋势 + 小噪声（保持曲折）
        normal_noise = np.random.randn(n_points) * noise_std
        normal_trajectory = base_trend + normal_noise
        
        # 攻击轨迹：攻击段使用稍大的噪声
        spoofed_trajectory = base_trend.copy()
        spoofed_trajectory[:attack_start] += normal_noise[:attack_start]
        spoofed_trajectory[attack_end:] += normal_noise[attack_end:]
        
        attack_noise = np.random.randn(attack_end - attack_start) * attack_noise_std
        attack_name = self.attack_academic_names.get(attack_type, '')
        
        if 'Random' in attack_name and 'Spike' not in attack_name:
            spoofed_trajectory[attack_start:attack_end] += attack_noise
        elif 'Linear' in attack_name:
            linear_trend = np.linspace(0, base_value * 0.05, attack_end - attack_start)
            spoofed_trajectory[attack_start:attack_end] += linear_trend + attack_noise * 0.5
        elif 'Spike' in attack_name:
            spoofed_trajectory[attack_start:attack_end] += normal_noise[attack_start:attack_end]
            spike_points = np.random.choice(range(attack_start, attack_end), 
                                           size=max(3, (attack_end-attack_start)//10), 
                                           replace=False)
            for pt in spike_points:
                spoofed_trajectory[pt] += np.random.randn() * attack_noise_std * 2
        elif 'Flip' in attack_name:
            spoofed_trajectory[attack_start:attack_end] += normal_noise[attack_start:attack_end]
            flip_start = attack_start + (attack_end - attack_start) // 3
            flip_end = flip_start + 10
            spoofed_trajectory[flip_start:flip_end] += base_value * 0.1
        elif 'Jump' in attack_name:
            jump_point = attack_start + (attack_end - attack_start) // 2
            spoofed_trajectory[attack_start:jump_point] += normal_noise[attack_start:jump_point]
            spoofed_trajectory[jump_point:attack_end] += normal_noise[jump_point:attack_end] + base_value * 0.08
        else:
            spoofed_trajectory[attack_start:attack_end] += attack_noise * 0.5
        
        is_attacked = np.zeros(n_points, dtype=int)
        is_attacked[attack_start:attack_end] = 1
        
        return {
            'timestamp': np.arange(n_points),
            'normal_trajectory': normal_trajectory,
            'spoofed_trajectory': spoofed_trajectory,
            'is_attacked': is_attacked,
            'attack_start': attack_start,
            'attack_end': attack_end
        }
    
    def plot_single_attack(self, traj: Dict, 
                          xlabel: str, ylabel: str, 
                          title: str,
                          output_file: str):
        """
        绘制单个攻击模式并保存
        
        问题4解决：单独输出每个攻击类型
        """
        # 问题1解决：创建单个图，无大标题
        fig, ax = plt.subplots(figsize=(10, 7))
        
        attack_start = traj['attack_start']
        attack_end = traj['attack_end']
        
        # 只显示攻击前后各10个点
        display_start = max(0, attack_start - 10)
        display_end = min(len(traj['timestamp']), attack_end + 10)
        
        x_data = traj['timestamp'][display_start:display_end]
        y_normal = traj['normal_trajectory'][display_start:display_end]
        y_spoofed = traj['spoofed_trajectory'][display_start:display_end]
        is_attacked_segment = traj['is_attacked'][display_start:display_end]
        
        normal_mask = (is_attacked_segment == 0)
        spoofed_mask = (is_attacked_segment == 1)
        
        # 问题3解决：绘制完整的正常轨迹（曲折的）
        ax.plot(x_data, y_normal,
               marker='o', color=self.colors['normal'], 
               linewidth=2, markersize=4,
               label='Original Trajectory', 
               alpha=0.8, zorder=2,
               linestyle='-', markeredgewidth=0)
        
        # 绘制攻击段 - 红色五角星
        if np.sum(spoofed_mask) > 0:
            ax.plot(x_data[spoofed_mask], y_spoofed[spoofed_mask],
                   marker='*',
                   color=self.colors['spoofed'], 
                   linewidth=2, markersize=9,
                   label='Attacked Trajectory', 
                   alpha=0.9, zorder=3,
                   linestyle='-', markeredgewidth=0)
        
        ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        
        # 图例位置
        right_third_data = y_normal[int(len(y_normal)*0.66):]
        if len(right_third_data) > 0:
            right_mean = np.mean(right_third_data)
            y_center = (np.max(y_normal) + np.min(y_normal)) / 2
            legend_loc = 'lower right' if right_mean > y_center else 'upper right'
        else:
            legend_loc = 'upper right'
        
        ax.legend(loc=legend_loc, fontsize=11, framealpha=0.92,
                 edgecolor='gray', fancybox=True, shadow=False)
        
        ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.6)
        ax.set_facecolor('#FAFAFA')
        
        # 移除标题（不显示攻击方式名称）
        # ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
        
        # 问题2解决：刻度线放到内侧
        ax.tick_params(labelsize=11, direction='in', length=6, width=1.2)
        
        # 问题1解决：X轴刻度更密集，使网格线更符合学术规范
        x_min, x_max = x_data.min(), x_data.max()
        x_range = x_max - x_min
        # 使用更小的刻度间隔
        if x_range <= 50:
            x_major = 5
        elif x_range <= 100:
            x_major = 10
        else:
            x_major = 20
        ax.xaxis.set_major_locator(MultipleLocator(x_major))
        
        # Y轴刻度：整10、整50或整100
        all_data = np.concatenate([y_normal, y_spoofed])
        y_min, y_max = np.min(all_data), np.max(all_data)
        y_range = y_max - y_min
        
        y_margin = y_range * 0.15
        y_min_display = y_min - y_margin
        y_max_display = y_max + y_margin
        
        # 问题1解决：Y轴刻度更密集
        if y_range < 50:
            y_major = 5
        elif y_range < 100:
            y_major = 10
        elif y_range < 200:
            y_major = 20
        else:
            y_major = 50
        
        y_min_aligned = np.floor(y_min_display / y_major) * y_major
        y_max_aligned = np.ceil(y_max_display / y_major) * y_major
        
        ax.set_ylim(y_min_aligned, y_max_aligned)
        ax.yaxis.set_major_locator(MultipleLocator(y_major))
        
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
            spine.set_edgecolor('#CCCCCC')
        
        # 保存单个图片（PDF格式）
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none', format='pdf')
        plt.close()
    
    def create_individual_visualizations(self, 
                                        output_dir: str = 'individual_attacks'):
        """
        问题4解决：创建10个单独的攻击可视化图片
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*80)
        print("Creating individual attack pattern visualizations")
        print("="*80 + "\n")
        
        attack_types = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 2.1, 2.2, 2.3]
        letters = 'abcdefghi'
        
        for idx, attack_type in enumerate(attack_types):
            feature_type, ylabel = self.attack_features[attack_type]
            attack_name = self.attack_academic_names[attack_type]
            
            title = f'({letters[idx]}) {attack_name}'
            
            print(f"[{idx+1}/9] Generating {attack_name}")
            
            traj = self.generate_nearly_identical_trajectory(
                attack_type, feature_type, n_points=200
            )
            
            filename = f'{output_dir}/{letters[idx]}_{attack_name.replace(" ", "_").replace("-", "_")}.pdf'
            
            self.plot_single_attack(traj, 'Time (s)', ylabel, title, filename)
            
            print(f"        Saved: {filename}")
        
        print("\n" + "="*80)
        print("All individual attack visualizations completed!")
        print("="*80)
        print(f"\nOutput directory: {output_dir}/")
        print("="*80 + "\n")


def main():
    visualizer = IndividualAttackVisualizer()
    visualizer.create_individual_visualizations(
        'attack_pattern_visualizations/individual_attacks'
    )


if __name__ == '__main__':
    main()

