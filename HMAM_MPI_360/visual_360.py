# -*- coding: utf-8 -*-
"""visual_360.py — 精简版可视化 (仿 HMAM_MPI/visual.py 的 visualize),
只保留 raster + 各群体平均放电率直方图, 并对以下情况做了防护:
  * 某群体无 spike (旧版 times.max() 会报错)
  * 群体神经元数 < neurons_per_group (旧版 np.random.choice 会报错)
  * 图片按 suffix 保存整图 (旧版在循环外保存, 只保留最后一个脑区的文件名)
图内文字一律英文 (远程服务器无中文字体)。
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

COLOR_MAP = {"E": "red", "I": "blue"}


def smooth_firing_rate(spike_times, total_neurons, sample_bin=1, sigma=3, drop=0):
    t_min = drop
    t_max = int(spike_times.max()) + 1
    if t_max <= t_min:
        t_max = t_min + 1
    time_bins = np.arange(t_min, t_max + 1, sample_bin)
    binned_rate, _ = np.histogram(spike_times, bins=time_bins)
    binned_rate = binned_rate * 1000 / max(total_neurons, 1)
    return gaussian_filter1d(binned_rate.astype(float), sigma=sigma), time_bins


def visualize(suffix, spike_data, duration=1000, drop=0, neurons_per_group=200,
              group_spacing=50, model_name=None, NeuronNumber=None, sample_bin=1):
    os.makedirs("output/raster", exist_ok=True)
    os.makedirs("output/hist", exist_ok=True)
    if not spike_data:
        print("spike_data empty, skip visualize")
        return

    # 过滤掉完全没有数据的脑区
    spike_data = {a: p for a, p in spike_data.items()
                  if any(len(chunks) > 0 for chunks in p.values())}
    if not spike_data:
        print("no spikes recorded in any area, skip visualize")
        return

    n_area = len(spike_data)
    fig_raster, axs_raster = plt.subplots(n_area, 1, figsize=(12, 5 * n_area), sharex=True)
    fig_hist, axs_hist = plt.subplots(n_area, 1, figsize=(10, 4 * n_area))
    if n_area == 1:
        axs_raster = [axs_raster]
        axs_hist = [axs_hist]

    for area_idx, (area, pop_dict) in enumerate(spike_data.items()):
        current_y_offset = 0
        raster_point = []
        avg_rates = []
        y_ticks, y_labels, group_labels = [], [], []
        for pop, data_chunks in pop_dict.items():
            if len(data_chunks) == 0:
                continue
            all_spikes = np.vstack(data_chunks)
            if all_spikes.size == 0:
                continue
            times = all_spikes[:, 0]
            ids = all_spikes[:, 1].astype(int)
            mask = times >= drop
            times = times[mask]
            ids = ids[mask]
            total_neurons = int(NeuronNumber[area][pop]) if NeuronNumber else int(ids.max()) + 1
            n_show = min(neurons_per_group, total_neurons)
            selected_neurons = np.random.choice(total_neurons, n_show, replace=False)

            mask = np.isin(ids, selected_neurons)
            filtered_times = times[mask]
            filtered_ids = ids[mask]

            duration_ms = max(duration - drop, 1e-9)
            avg_rate = len(times) / total_neurons / (duration_ms / 1000)

            if filtered_ids.size > 0:
                neuron_id_map = {nid: idx + current_y_offset
                                 for idx, nid in enumerate(selected_neurons)}
                y_positions = np.array([neuron_id_map[i] for i in filtered_ids])
                raster_point.append((filtered_times, y_positions,
                                     COLOR_MAP.get(pop[0], "gray")))
            avg_rates.append(avg_rate)
            y_ticks.append(current_y_offset + n_show // 2)
            y_labels.append(pop)
            group_labels.append(pop)
            current_y_offset += n_show + group_spacing

        ax_raster = axs_raster[area_idx]
        for times, y_pos, color in raster_point:
            ax_raster.scatter(times, y_pos, s=1, color=color)
        ax_raster.set_yticks(y_ticks)
        ax_raster.set_yticklabels(y_labels)
        ax_raster.set_ylabel(area)
        if area_idx == n_area - 1:
            ax_raster.set_xlabel("Time (ms)")
        ax_raster.set_title(f"{area} Raster" + (f" - {model_name}" if model_name else ""))

        ax_hist = axs_hist[area_idx]
        if group_labels:
            bars = ax_hist.bar(group_labels, avg_rates,
                               color=[COLOR_MAP.get(p[0], "gray") for p in group_labels])
            for bar, rate in zip(bars, avg_rates):
                ax_hist.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                             f"{rate:.1f}", ha='center', va='bottom', fontsize=8)
        ax_hist.set_ylabel("Avg Firing Rate (Hz)")
        ax_hist.set_title(f"{area} Average Firing Rate" +
                          (f" - {model_name}" if model_name else ""))
        ax_hist.set_xticks(range(len(group_labels)))
        ax_hist.set_xticklabels(group_labels, rotation=45)

    fig_raster.tight_layout()
    fig_hist.tight_layout()
    fig_raster.savefig(f"output/raster/raster_{suffix}.png", dpi=150)
    fig_hist.savefig(f"output/hist/hist_{suffix}.png", dpi=150)
    plt.close(fig_raster)
    plt.close(fig_hist)
    print(f"saved output/raster/raster_{suffix}.png and output/hist/hist_{suffix}.png")
