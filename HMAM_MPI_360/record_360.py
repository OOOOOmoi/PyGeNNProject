# -*- coding: utf-8 -*-
"""record_360.py — spike 记录与保存 (仿 HMAM_MPI/record.py, 去掉 config 依赖)"""
import os
import glob
import numpy as np


def record_spike(neuron_population, spike_data):
    for area, pop_dict in neuron_population.items():
        for pop, p in pop_dict.items():
            spike_times, spike_ids = p.spike_recording_data[0]
            spike_data[area][pop].append(np.column_stack((spike_times, spike_ids)))


def save_spike(spike_data, out_root="output/spike"):
    for area, pop_dict in spike_data.items():
        output_dir = os.path.join(out_root, area)
        os.makedirs(output_dir, exist_ok=True)
        # 清除该区域下旧的 csv, 避免污染本次输出
        for old_file in glob.glob(os.path.join(output_dir, "*.csv")):
            try:
                os.remove(old_file)
            except Exception as e:
                print(f"Warning: Failed to delete {old_file}: {e}")
        for pop, data_chunks in pop_dict.items():
            if len(data_chunks) == 0:
                continue
            all_data = np.vstack(data_chunks)
            save_path = os.path.join(output_dir, f"{area}_{pop}_spikes.csv")
            np.savetxt(save_path, all_data, delimiter=",",
                       fmt=("%f", "%d"), header="Times [ms], Neuron ID")
