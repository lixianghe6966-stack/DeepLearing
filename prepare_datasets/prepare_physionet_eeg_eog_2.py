'''
融合 sleepedfx.py 预处理逻辑到 prepare_physionet_eeg_eog.py
保持完全兼容的输出格式
'''

import argparse
import glob
import ntpath
import os
import shutil
from datetime import datetime

import numpy as np
from mne.io import read_raw_edf
import dhedfreader


# Label values - 使用 sleepedfx.py 的标签映射
ann2label = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # N4合并到N3
    "Sleep stage R": 4,
    "Sleep stage ?": 5,
    "Movement time": 5
}

EPOCH_SEC_SIZE = 30


def remove_bad_labels(data, labels):
    """移除无效标签（标签为5或-1）"""
    bad_idx = [i for i, x in enumerate(labels) if x == 5 or x == -1]
    if len(bad_idx) > 0:
        x = np.delete(data, bad_idx, axis=0)
        y = np.delete(labels, bad_idx, axis=0)
        return x, y
    return data, labels


def pick_idx(labels):
    """选择有效睡眠区间"""
    # 找到第一个N1阶段
    n1_indices = np.where(labels == 1)[0]
    if len(n1_indices) > 0:
        start_idx = n1_indices[0]
    else:
        # 如果没有N1，则从第一个非W阶段开始
        non_w_indices = np.where(labels != 0)[0]
        if len(non_w_indices) > 0:
            start_idx = non_w_indices[0]
        else:
            start_idx = 0
    
    # 找到最后一个非W阶段
    non_w_indices = np.where(labels != 0)[0]
    if len(non_w_indices) > 0:
        end_idx = non_w_indices[-1] + 1  # +1 因为Python切片不包含结束索引
    else:
        end_idx = len(labels)
    
    # 前后各扩展60个epoch
    if start_idx < 60:
        start_idx_select = 0
    else:
        start_idx_select = start_idx - 60
    
    end_idx_select = end_idx + 60
    if end_idx_select > len(labels):
        end_idx_select = len(labels)
    
    return start_idx_select, end_idx_select


def get_labels_from_annotations(anno, total_epochs):
    """根据注释生成标签数组"""
    labels = np.full(total_epochs, -1)  # 初始化为-1
    
    for a in anno:
        onset_sec, duration_sec, ann_char = a
        ann_str = "".join(ann_char)
        
        # 查找对应的标签
        label = None
        for key in ann2label:
            if key in ann_str:
                label = ann2label[key]
                break
        
        if label is not None:
            # 计算epoch范围
            start_epoch = int(onset_sec / EPOCH_SEC_SIZE)
            duration_epoch = int(duration_sec / EPOCH_SEC_SIZE)
            end_epoch = start_epoch + duration_epoch
            
            # 确保不超出范围
            end_epoch = min(end_epoch, total_epochs)
            
            # 分配标签
            labels[start_epoch:end_epoch] = label
    
    return labels


def process_edf_file(psg_fname, ann_fname, select_ch):
    """处理单个EDF文件"""
    
    # 1. 读取原始PSG信号
    raw = read_raw_edf(psg_fname, preload=True, stim_channel=None)
    sampling_rate = raw.info['sfreq']
    
    # 2. 读取原始头信息（为了兼容性）
    with open(psg_fname, 'r', errors='ignore') as f:
        reader_raw = dhedfreader.BaseEDFReader(f)
        reader_raw.read_header()
        h_raw = reader_raw.header
    
    # 3. 读取注释和注释头信息
    with open(ann_fname, 'r', errors='ignore') as f:
        reader_ann = dhedfreader.BaseEDFReader(f)
        reader_ann.read_header()
        h_ann = reader_ann.header
        _, _, ann = zip(*reader_ann.records())
    
    # 4. 提取选择的通道
    if select_ch:
        # 检查通道是否存在
        available_ch = raw.info['ch_names']
        valid_channels = []
        for ch in select_ch:
            if ch in available_ch:
                valid_channels.append(ch)
            else:
                print(f"警告：通道 '{ch}' 在文件中不存在")
        
        if not valid_channels:
            print(f"警告：没有有效的通道，使用所有可用非刺激通道")
            valid_channels = [ch for ch in available_ch if 'stim' not in ch.lower()]
    else:
        # 如果没有指定通道，使用所有非刺激通道
        available_ch = raw.info['ch_names']
        valid_channels = [ch for ch in available_ch if 'stim' not in ch.lower()]
    
    print(f"使用通道: {valid_channels}")
    
    # 5. 提取数据
    raw_ch_df = raw.to_data_frame()[valid_channels]
    raw_data = raw_ch_df.values
    
    # 6. 分割为30秒epoch
    step = int(sampling_rate * EPOCH_SEC_SIZE)
    n_epochs = raw_data.shape[0] // step
    
    if n_epochs == 0:
        print(f"错误：文件太短，无法分割为30秒epoch")
        return None
    
    # 确保长度是30秒的整数倍
    raw_data = raw_data[:n_epochs * step]
    
    # 重塑为epoch
    x = raw_data.reshape(n_epochs, step, len(valid_channels))
    
    # 7. 生成标签
    labels = get_labels_from_annotations(ann[0], n_epochs)
    
    # 8. 移除无效标签
    x, y = remove_bad_labels(x, labels)
    
    if len(y) == 0:
        print(f"错误：所有epoch都被移除")
        return None
    
    # 9. 选择有效睡眠区间
    start_idx, end_idx = pick_idx(y)
    x = x[start_idx:end_idx]
    y = y[start_idx:end_idx]
    
    print(f"处理完成: {ntpath.basename(psg_fname)}")
    print(f"  原始epoch数: {n_epochs}")
    print(f"  移除无效标签后: {len(y)}")
    print(f"  选择区间后: {len(y)} (从epoch {start_idx} 到 {end_idx})")
    print(f"  标签分布: W:{sum(y==0)}, N1:{sum(y==1)}, N2:{sum(y==2)}, N3:{sum(y==3)}, REM:{sum(y==4)}")
    
    # 10. 返回结果和头信息
    return {
        'x': x.astype(np.float32),
        'y': y.astype(np.int32),
        'fs': sampling_rate,
        'ch_label': valid_channels,
        'header_raw': h_raw,
        'header_annotation': h_ann,
        'filename': ntpath.basename(psg_fname)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data_edf",
                        help="File path to the PSG and annotation files.")
    parser.add_argument("--output_dir", type=str, default="data_npz",
                        help="Directory where to save numpy files outputs.")
    parser.add_argument("--select_ch", type=str, nargs='+', default=None,
                        help="The selected channels (can specify multiple). If not specified, use all available channels.")
    args = parser.parse_args()
    
    # 输出目录
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    else:
        # 清空输出目录
        for filename in os.listdir(args.output_dir):
            file_path = os.path.join(args.output_dir, filename)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
            except Exception as e:
                print(f"删除文件 {file_path} 时出错: {e}")
    
    # 选择通道
    select_ch = args.select_ch
    
    # 查找EDF文件
    psg_fnames = glob.glob(os.path.join(args.data_dir, "*PSG.edf"))
    ann_fnames = glob.glob(os.path.join(args.data_dir, "*Hypnogram.edf"))
    
    # 确保文件数量匹配
    if len(psg_fnames) != len(ann_fnames):
        print(f"错误：PSG文件数({len(psg_fnames)})与注释文件数({len(ann_fnames)})不匹配")
        return
    
    # 按文件名排序确保对应关系
    psg_fnames.sort()
    ann_fnames.sort()
    
    print(f"找到 {len(psg_fnames)} 个文件对")
    print(f"输出目录: {args.output_dir}")
    print(f"选择通道: {select_ch}")
    print("-" * 50)
    
    processed_count = 0
    skipped_count = 0
    
    for i, (psg_fname, ann_fname) in enumerate(zip(psg_fnames, ann_fnames)):
        try:
            print(f"\n处理文件 {i+1}/{len(psg_fnames)}:")
            print(f"  PSG: {ntpath.basename(psg_fname)}")
            print(f"  注释: {ntpath.basename(ann_fname)}")
            
            # 处理文件
            result = process_edf_file(psg_fname, ann_fname, select_ch)
            
            if result is None:
                skipped_count += 1
                continue
            
            # 保存为npz文件
            filename = ntpath.basename(psg_fname).replace("-PSG.edf", ".npz")
            output_path = os.path.join(args.output_dir, filename)
            
            np.savez(output_path, 
                     x=result['x'],
                     y=result['y'],
                     fs=result['fs'],
                     ch_label=result['ch_label'],
                     header_raw=result['header_raw'],
                     header_annotation=result['header_annotation'])
            
            print(f"  已保存: {filename} ({result['x'].shape[0]}个epoch)")
            processed_count += 1
            
        except Exception as e:
            print(f"处理文件 {psg_fname} 时出错: {e}")
            import traceback
            traceback.print_exc()
            skipped_count += 1
    
    print(f"\n" + "=" * 50)
    print(f"处理完成!")
    print(f"成功处理: {processed_count} 个文件")
    print(f"跳过处理: {skipped_count} 个文件")
    print(f"输出目录: {args.output_dir}")


if __name__ == "__main__":
    main()