# Copyright Huawei Technologies Co., Ltd. 2026. All rights reserved.
import argparse
import copy
import itertools
import concurrent.futures
from concurrent.futures import ProcessPoolExecutor
import os
import threading
import multiprocessing
import time
import logging
import shutil
import glob
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from functools import lru_cache

import pandas as pd
from tqdm import tqdm

from zrt.common.log_utils import logger
from zrt.config.hf_config import UniversalHFConfig
from zrt.config.rt_config import RuntimeConfig
from zrt.graph.export.search_output import plot_parallel_tuning, visualize_tps_comparison
from zrt.graph.graph_utils import get_outputs_path
from zrt.runner_args import QuantLinearMethod, RunnerArgs, KVCacheQuantMethod
from zrt.repository.repository import get_builtin_graph_from_json

logging.basicConfig(level=logging.WARNING)


class ConfigManager:
    def __init__(self, param_grid: Dict[str, List], neg_metrics: List[str],
                 thresholds: Dict[str, float], shared_blacklist_dict=None,
                 shared_best_tps_dict=None, shared_lock=None, save_all_result: bool = False):
        self.param_grid = param_grid
        self.neg_metrics = neg_metrics
        self.thresholds = thresholds
        self.save_all_result = save_all_result

        # 锁机制：多进程/多线程共享
        self.lock = shared_lock if shared_lock is not None else threading.Lock()

        # 黑名单：记录导致失败（如OOM）的配置参数组合
        self.black_list_dict = shared_blacklist_dict if shared_blacklist_dict is not None else {}

        # 性能看板：记录 (device_type, world_size) 下的最佳 TPS
        # 结构: {(device_type, world_size): max_tps}
        self.best_tps_dict = shared_best_tps_dict if shared_best_tps_dict is not None else {}

        self.is_auto_bs = self.param_grid.get("batch_size") == "auto"
        self.max_bs = self.param_grid.get("max_batch_size", 65536)

        input_lens = self.param_grid.get("input_len", [0])
        input_len_max = max(input_lens) if isinstance(input_lens, list) else input_lens
        world_sizes = self.param_grid.get("world_size", [1])
        world_size_max = max(world_sizes) if isinstance(world_sizes, list) else world_sizes

        threshold_str = "_".join([f"{k}_{v}" for k, v in self.thresholds.items()])
        self.folder_name = f"world_size_{world_size_max}_input_len_{input_len_max}_{threshold_str}"

        self.output_path = os.path.join(get_outputs_path(), self.folder_name)
        os.makedirs(self.output_path, exist_ok=True)

        self._fingerprint_cache: Dict[int, Tuple] = {}
        self._metric_values_cache: Dict[int, Tuple] = {}

    def generate_static_configs(self) -> List[Dict[str, Any]]:
        grid_for_iter = {k: (v if isinstance(v, list) else [v])
                         for k, v in self.param_grid.items()}

        if self.is_auto_bs:
            grid_for_iter["batch_size"] = ["auto"]

        keys = list(grid_for_iter.keys())
        values = list(grid_for_iter.values())
        total_combinations = 1
        for v in values:
            total_combinations *= len(v)

        configs = []
        for combination in itertools.product(*values):
            config = dict(zip(keys, combination))

            world_size = config.get('world_size', 1)
            tp_size = config.get('tp_size', 1)
            pp_size = config.get('pp_size', 1)
            dp_size = world_size / tp_size / pp_size

            if dp_size.is_integer() and config.get('ep_size', 1) == world_size:
                config['dp_size'] = int(dp_size)
                configs.append(config)

        if not self.is_auto_bs:
            configs.sort(key=lambda x: [x.get(m, 0) for m in self.neg_metrics])

        print(f"Config Stats | Original Combinations: {total_combinations}"
              f" | After Static Filtering: {len(configs)}")
        return configs

    def is_pruned(self, config: Dict) -> bool:
        fp = self._get_fingerprint_cached(config)
        curr_vals = self._get_metric_values_cached(config)

        with self.lock:
            if fp not in self.black_list_dict:
                return False
            recorded_vals_list = self.black_list_dict[fp]

        for recorded_vals in recorded_vals_list:
            if all(c >= r for c, r in zip(curr_vals, recorded_vals)):
                return True
        return False

    def update_black_list(self, config: Dict, result_metrics: Dict[str, float]):
        fp = self._get_fingerprint_cached(config)
        vals = self._get_metric_values_cached(config)

        with self.lock:
            if fp not in self.black_list_dict:
                self.black_list_dict[fp] = []
            if vals not in self.black_list_dict[fp]:
                self.black_list_dict[fp].append(vals)

    def update_best_tps(self, device_type: str, world_size: int, input_len: int, tps: float):
        """更新指定硬件和规模下的最佳 TPS"""
        key = (device_type, world_size, input_len)
        with self.lock:
            if tps > self.best_tps_dict.get(key, 0.0):
                self.best_tps_dict[key] = tps

    def _get_fingerprint_cached(self, config: Dict) -> Tuple:
        config_id = id(config)
        if config_id in self._fingerprint_cache:
            return self._fingerprint_cache[config_id]

        def make_hashable(obj):
            if isinstance(obj, dict):
                # 字典排序后转 (key, value) 元组列表，再整体转元组
                return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
            elif isinstance(obj, list):
                return tuple(make_hashable(item) for item in obj)
            elif isinstance(obj, tuple):
                return tuple(make_hashable(item) for item in obj)
            # 基础类型直接返回：int/float/str/bool/None
            else:
                return obj

        result = tuple(sorted((k, make_hashable(v)) for k, v in config.items() if k not in self.neg_metrics))
        self._fingerprint_cache[config_id] = result
        return result

    def _get_metric_values_cached(self, config: Dict) -> Tuple:
        config_id = id(config)
        if config_id in self._metric_values_cache:
            return self._metric_values_cache[config_id]

        result = tuple(config.get(m, 0) for m in self.neg_metrics)
        self._metric_values_cache[config_id] = result
        return result


def conver_dict_to_runtime_config(data: dict, manager: ConfigManager) -> RuntimeConfig:
    config_data = dict(data)
    if 'afratio' in config_data:
        parts = config_data['afratio'].split(':')
        config_data['ffn_worldsize'] = int(parts[0])
        config_data['attention_worldsize'] = int(parts[1])

    valid_keys = {field.name for field in RunnerArgs.__dataclass_fields__.values()}
    filtered_data = {k: v for k, v in config_data.items() if k in valid_keys}

    rt_args = RunnerArgs(**filtered_data)
    rt_config = RuntimeConfig(rt_args)

    # 核心修改：根据 device_type 和 world_size 获取当前硬件的最佳 TPS
    device_type = data.get("device_type", "unknown")
    world_size = data.get("world_size", 1)
    input_len = data.get("input_len", 1)

    current_best_tps = 0.0
    # 仅存储最佳tps
    if not manager.save_all_result:
        with manager.lock:
            current_best_tps = manager.best_tps_dict.get((device_type, world_size, input_len), 0.0)

    rt_config.current_best_tps = current_best_tps
    rt_config.optimal_search = True
    rt_config.optimal_search_output_path = manager.output_path
    rt_config.optimal_search_thresholds = manager.thresholds
    return rt_config


def run_task_wrapper(graph, config: Dict, manager: ConfigManager):
    logger.setLevel(logging.WARNING)

    if manager.is_pruned(config):
        return None
    try:
        rt_config = conver_dict_to_runtime_config(config, manager)
        from zrt.launch_runner import launch_simulate
        graph_execute = copy.deepcopy(graph)
        summary = launch_simulate(graph_execute, rt_config)

        is_success = summary["is_success"]
        tps = summary["TPS"]
        # 保持原逻辑：删除标志位
        summary_res = copy.deepcopy(summary)
        del summary_res["is_success"]
        del summary_res["is_oom"]

        result_config = dict(config)
        if 'afratio' in result_config:
            parts = result_config['afratio'].split(':')
            result_config['ffn_worldsize'] = int(parts[0])
            result_config['attention_worldsize'] = int(parts[1])

        result = {**result_config, **summary_res}

        if not is_success:
            manager.update_black_list(config, result)
            return None

        # 运行成功后，更新当前硬件/规模的最佳性能记录
        manager.update_best_tps(
            device_type=config.get("device_type", "unknown"),
            world_size=config.get("world_size", 1),
            input_len=config.get("input_len", 1),
            tps=tps
        )

        return result
    except Exception as e:
        logging.error(f"execute failed, config  {config}")
        logging.exception(e)
        return None


def binary_search_bs(graph, seed_config: Dict, manager: ConfigManager):
    """优化后的二分查找：结合黑名单机制，若最小BS不满足则提前终止"""
    low = 1
    high = manager.max_bs

    is_decode = manager.param_grid.get("disagg") == "decode"
    metric_key = "TPOT" if is_decode else "TTFT"
    threshold = manager.thresholds.get(metric_key, float('inf'))

    min_config = {**seed_config, 'batch_size': low}

    first_res = run_task_wrapper(graph, min_config, manager)
    if not first_res or first_res.get(metric_key, float('inf')) > threshold:
        return None

    best_res = first_res
    step = 10
    low = 2

    while low <= high:
        mid = (low + high) // 2
        current_config = {**seed_config, 'batch_size': mid}
        res = run_task_wrapper(graph, current_config, manager)

        if res and res.get(metric_key, float('inf')) <= threshold:
            best_res = res
            low = mid + step
        else:
            high = mid - step

    return best_res


def get_graph(param_grid: Dict):
    model_id = param_grid['model_id']
    if not isinstance(model_id, str):
        raise ValueError(f"model_id={model_id} should be string and just only one model")
    disagg = param_grid['disagg']
    if param_grid['use_builtin_model']:
        return get_builtin_graph_from_json(model_id, param_grid['model_type'], disagg)
    if Path(model_id).is_file():
        from zrt.launch_runner import get_custom_graph
        return get_custom_graph(model_id)
    raise ValueError(f"model_id={model_id} should be builtin model or json path or xlsx path")


def format_search_results(df, manager):
    df = df.sort_values("TPS", ascending=False).round(2)
    config_cols = ['device_type', 'model_id', 'output_len', 'input_len', 'batch_size',
                   'world_size', 'tp_size', 'dp_size', 'pp_size', 'ep_size', 'num_mtp_tokens',
                   'ffn_worldsize', 'attention_worldsize', 'afratio']
    metric_cols = ['TTFT', 'TPOT', 'TPS', 'compute_ratio', 'memory_ratio', 'comm_ratio', 'total']

    cols_order = config_cols + metric_cols
    new_order = [c for c in cols_order if c in df.columns] + [c for c in df.columns if c not in cols_order]
    df = df[new_order]

    is_decode = manager.param_grid.get("disagg") == "decode"
    if is_decode:
        del df["TTFT"]
    else:
        del df["TPOT"]

    df = df.rename(columns={
        'TPOT': 'TPOT_ms',
        'TTFT': 'TTFT_ms',
        'TPS': 'TPS_tokens/s',
        'total': 'total_ms',
        'comm': 'comm_ms',
        'compute': 'compute_ms',
        'memory': 'memory_ms',
    })
    return df


def _copy_file_implement(source_dir, target_dir, pattern):
    for root, dirs, _ in os.walk(source_dir):
        for dir_name in dirs:
            # 判断当前文件夹名是否匹配模糊规则
            if glob.fnmatch.fnmatch(dir_name, pattern):
                src_folder = os.path.join(root, dir_name)  # 源文件夹
                dst_folder = os.path.join(target_dir, dir_name)  # 目标位置

                # 复制整个文件夹（包括里面所有内容）
                shutil.copytree(src_folder, dst_folder, dirs_exist_ok=True)


def _copy_optimal_file(model_id, base_dir, df_out):
    # ===================== 遍历匹配 =====================
    for row in df_out.itertuples():
        device_type = row.device_type
        input_len = row.input_len
        tps = row._3    
        source_dir = os.path.join(base_dir, f"{model_id}/{device_type}")
        target_dir = os.path.join(base_dir, f"optimal-file/{device_type}")
        os.makedirs(target_dir, exist_ok=True)

        # 模糊匹配文件名
        pattern = f"*input_len_{input_len}*tps_{tps}*"

        _copy_file_implement(source_dir, target_dir, pattern)


def _analysis_results(manager, file_path):
    device_type = manager.param_grid.get("device_type")
    
    if "A5POD_2D" in device_type:
        base_device = "A5POD_2D"  # 基准设备
    else:
        base_device = device_type[0]  # 默认选择第一个设备作为基准

    # =====================================================

    # ---------------------- 读取原始CSV ----------------------
    df = pd.read_csv(file_path)

    # ---------------------- 核心计算 ----------------------
    df_use = df[["device_type", "input_len", "TPS_tokens/s"]].copy()
    df_max = df_use.groupby(["device_type", "input_len"], as_index=False)["TPS_tokens/s"].max()

    base_data = df_max[df_max["device_type"] == base_device].copy()
    base_map = base_data.set_index("input_len")["TPS_tokens/s"]

    df_max["base_TPS"] = df_max["input_len"].map(base_map)
    df_max["tps_ratio"] = (df_max["TPS_tokens/s"] / df_max["base_TPS"]).round(4)
    df_out = df_max[["device_type", "input_len", "TPS_tokens/s", "tps_ratio"]].copy()

    # ---------------------- 生成 Excel 路径 ----------------------
    excel_path = os.path.splitext(file_path)[0] + ".xlsx"

    # ---------------------- 写入同一个 Excel，不同 Sheet ----------------------
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        # 1. 原始数据
        df.to_excel(writer, sheet_name="原始数据", index=False)

        # 2. 按 input_len 拆分，每个长度一个 Sheet
        unique_lens = sorted(df_out["input_len"].unique())
        for length in unique_lens:
            # 筛选当前长度的数据
            df_len = df_out[df_out["input_len"] == length].copy()
            # Sheet 名称：长度_xxx
            sheet_name = f"input_len_{length}"
            df_len.to_excel(writer, sheet_name=sheet_name, index=False)

    model_id = manager.param_grid.get("model_id")
    excel_folder = os.path.dirname(excel_path)
    _copy_optimal_file(model_id, excel_folder, df_out)


def _report_and_save_results(df, manager):
    output_path = os.path.join(manager.output_path, f"results_summary_{manager.folder_name}.csv")
    is_decode = manager.param_grid.get("disagg") == "decode"
    target_metric = "TPOT_ms" if is_decode else "TTFT_ms"

    first_row = df.iloc[0]
    print("-" * 50)
    print(f"Under max conditions ({manager.folder_name}),")
    print(
        f"Optimal search max TPS = {first_row['TPS_tokens/s']} tokens/s,"
        f" {target_metric} = {first_row[target_metric]} ms")
    print("\nTop 10 results sorted by TPS (descending):")
    print(df.head(10).to_string())
    print("-" * 50)

    min_metric_row = df.loc[df[target_metric].idxmin()]
    print(f"\nRow with minimum {target_metric} ({min_metric_row[target_metric]} ms):")
    print(min_metric_row.to_frame().T.to_string(index=False))
    print("-" * 50)

    df.to_csv(output_path, index=False)
    print(f"Summary table saved to: {output_path}")
    plot_parallel_tuning(df, manager.output_path)
    visualize_tps_comparison(df, manager.output_path)
    _analysis_results(manager, output_path)


def execute_tasks_internal(graph, configs, manager, workers):
    results = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {}
        if manager.is_auto_bs:
            for cfg in configs:
                f = executor.submit(binary_search_bs, graph, cfg, manager)
                futures[f] = cfg
        else:
            active_configs = [cfg for cfg in configs if not manager.is_pruned(cfg)]
            for cfg in active_configs:
                f = executor.submit(run_task_wrapper, graph, cfg, manager)
                futures[f] = cfg

        for future in tqdm(concurrent.futures.as_completed(futures),
                           total=len(futures),
                           desc="Processing Tasks",
                           unit="task"):
            result = future.result()
            if result:
                results.append(result)

    print(f"Config Stats | Total: {len(configs)}, Valid: {len(results)}")
    return results


def run_search_parallel(graph, param_grid: Dict, neg_metrics: List[str], thresholds: Dict[str, float],
                        workers: int = 64, save_all_result=False):
    """
    寻优执行入口
    Args:
        graph: 计算图
        param_grid: 寻优参数配置
        neg_metrics: 负反馈指标
        thresholds: 寻优阈值
        workers: 并发进程数
        save_all_result: 是否存储全部结果，False: 仅存储硬件、world_size下的最优tps

    Returns:
        寻优汇总结果
    """
    with multiprocessing.Manager() as mp_manager:
        shared_blacklist_dict = mp_manager.dict()
        shared_best_tps_dict = mp_manager.dict()
        shared_lock = mp_manager.Lock()
        manager = ConfigManager(param_grid, neg_metrics, thresholds,
                                shared_blacklist_dict=shared_blacklist_dict,
                                shared_best_tps_dict=shared_best_tps_dict,
                                shared_lock=shared_lock,
                                save_all_result=save_all_result)
        configs = manager.generate_static_configs()

        start_time = time.time()
        print(f"Start executing parallel with ProcessPool ... workers={workers}")

        results = execute_tasks_internal(graph, configs, manager, workers)

        execution_time = time.time() - start_time
        print(f"Total time : {execution_time:.2f}s")

        if not results:
            logging.error("there is no result satisfy threshold")
            return None

        df = pd.DataFrame(results)
        df = format_search_results(df, manager)
        _report_and_save_results(df, manager)
        return df


def parse_list_arg(value):
    """解析逗号分隔的列表参数"""
    if not value:
        return []
    return [v.strip() for v in value.split(',')]


def _cast_value(value_str):
    """将字符串自动转换为 int、float 或保留为 str"""
    try:
        return int(value_str)
    except ValueError:
        try:
            return float(value_str)
        except ValueError:
            return value_str


def parse_dict_list_arg(value):
    """
    将 'k1:v1,k2:v2;k3:v3' 格式的字符串解析为包含字典的列表，
    并自动将 value 转换为 int 或 float。
    """
    result = []
    for record in value.split(';'):
        temp_dict = {}
        for pair in record.split(','):
            key, value = pair.split(':', 1)  # 限制只按第一个冒号分割
            temp_dict[key] = _cast_value(value)
        result.append(temp_dict)
    return result


def parse_batch_size(value):
    """
    同时支持：
    1. auto
    2. 数字列表，如 16,32,64
    返回 str 'auto' 或 list[int]
    """
    if value.strip().lower() == 'auto':
        return 'auto'
    # 否则解析为数字列表
    return [int(x.strip()) for x in value.split(',')]


def parse_afratio(value):
    if not value:
        return []
    items = value.replace(';', ',').split(',')
    return [item.strip() for item in items if item.strip()]


def parse_quant_method(key, value):
    """解析量化方法枚举参数"""

    linear_keys = ["linear_quant", "moe_quant", "mlp_quant", "moe_shared_quant"]
    cache_keys = ["kv_cache_quant"]
    if key in linear_keys:
        try:
            method = QuantLinearMethod(value)
        except ValueError:
            method = QuantLinearMethod.DISABLED
        return method
    elif key in cache_keys:
        try:
            method = KVCacheQuantMethod(value)
        except ValueError:
            method = KVCacheQuantMethod.DISABLED
        return method
    else:
        raise argparse.ArgumentTypeError(f"无效的key值: {key}")


def build_param_grid_from_args(args):
    """从命令行参数构建param_grid字典"""
    param_grid = {}

    # 基础参数
    param_grid['use_builtin_model'] = args.use_builtin_model
    param_grid['device_type'] = parse_list_arg(args.device_type)
    param_grid['model_id'] = args.model_id

    rt_args = RunnerArgs(model_id=args.model_id)
    hf_config = UniversalHFConfig(rt_args)
    param_grid['model_type'] = hf_config.full_dict['model_type']

    param_grid['output_len'] = args.output_len
    param_grid['input_len'] = [int(x) for x in parse_list_arg(args.input_len)]
    param_grid['batch_size'] = args.batch_size
    param_grid['max_batch_size'] = args.max_batch_size
    param_grid['world_size'] = [int(x) for x in parse_list_arg(args.world_size)]
    param_grid['tp_size'] = [int(x) for x in parse_list_arg(args.tp_size)]
    param_grid['embed_tp_size'] = [int(x) for x in parse_list_arg(args.embed_tp_size)]
    param_grid['lmhead_tp_size'] = [int(x) for x in parse_list_arg(args.lmhead_tp_size)]
    param_grid['pp_size'] = [1]
    param_grid['ep_size'] = [int(x) for x in parse_list_arg(args.ep_size)]
    param_grid['external_shared_expert_rank_size'] = args.external_shared_expert_rank_size
    param_grid['disagg'] = args.disagg
    param_grid['num_mtp_tokens'] = [int(x) for x in parse_list_arg(args.num_mtp_tokens)]
    param_grid['mtp_accept_ratio'] = [float(x) for x in parse_list_arg(args.mtp_accept_ratio)]
    param_grid['afratio'] = parse_afratio(args.afratio)

    # 量化相关参数
    if args.linear_quant:
        param_grid['linear_quant'] = [parse_quant_method("linear_quant", x) for x in parse_list_arg(args.linear_quant)]
    if args.kv_cache_quant:
        param_grid['kv_cache_quant'] \
            = [parse_quant_method("kv_cache_quant", x) for x in parse_list_arg(args.kv_cache_quant)]
    if args.moe_quant:
        param_grid['moe_quant'] = [parse_quant_method("moe_quant", x) for x in parse_list_arg(args.moe_quant)]
    if args.mlp_quant:
        param_grid['mlp_quant'] = [parse_quant_method("mlp_quant", x) for x in parse_list_arg(args.mlp_quant)]
    if args.moe_shared_quant:
        param_grid['moe_shared_quant'] \
            = [parse_quant_method("moe_shared_quant", x) for x in parse_list_arg(args.moe_shared_quant)]

    return param_grid


def do_search(args):
    multiprocessing.set_start_method('spawn', force=True)

    # 构建参数网格
    param_grid = build_param_grid_from_args(args)

    # 解析负反馈指标
    neg_metrics = parse_list_arg(args.neg_metrics)

    # 获取计算图
    graph = get_graph(param_grid)

    all_dfs = []
    for thresholds in args.thresholds:
        df_res = run_search_parallel(
            graph=graph,
            param_grid=param_grid,
            neg_metrics=neg_metrics,
            thresholds=thresholds
        )
        all_dfs.append(df_res)

    if all(item is None for item in all_dfs):
        print("寻优未找到满足阈值的结果")
    else:
        print("寻优完成，结果已保存")


def main():
    parser = argparse.ArgumentParser(description='并行寻优工具命令行接口')

    # ========== 基础参数 ==========
    parser.add_argument('--use-builtin-model', type=bool, default=True, help='是否使用内置模型')
    parser.add_argument('--device-type', type=str, required=True, default='A3_POD',
                        help='设备类型列表，逗号分隔，如: A6POD_2D,B300_POD')
    parser.add_argument('--model-id', type=str, required=True, default='deepseek-ai/DeepSeek-V4-Pro',
                        help='模型ID，如: deepseek-ai/DeepSeek-V4-Pro')
    parser.add_argument('--output-len', type=int, default=1024, help='输出长度')
    parser.add_argument('--input-len', type=str, default='3584', required=True,
                        help='输入长度列表，逗号分隔，如: 8192,16384,32768')
    parser.add_argument('--batch-size', "--bs", type=parse_batch_size, default='16',
                        help='批量大小，支持 auto 或数字列表，如 16,32,64')
    parser.add_argument('--max-batch-size', type=int, default=65536, help='最大批量大小（仅batch-size=auto有效）')
    parser.add_argument('--world-size', type=str, required=True, default='16',
                        help='world size列表，逗号分隔，如: 8,16,32')
    parser.add_argument('--tp-size', type=str, default='8', help='tp size列表，逗号分隔')
    parser.add_argument('--embed-tp-size', type=str, default='2,4,8,16', help='embed tp size列表，逗号分隔')
    parser.add_argument('--lmhead-tp-size', type=str, default='2,4,8,16', help='lmhead tp size列表，逗号分隔')
    parser.add_argument('--pp-size', type=int, default=1, help='The pp size for the whole model', choices=[1])
    parser.add_argument('--ep-size', type=str, default='8', help='ep size列表，逗号分隔')
    parser.add_argument('--external-shared-expert-rank-size', type=int, default=0, help='外部共享专家rank大小')
    parser.add_argument('--disagg', type=str, default='decode', help='任务类型，如: decode')
    parser.add_argument('--num-mtp-tokens', type=str, default='2', help='MTP token数量列表，逗号分隔')
    parser.add_argument('--mtp-accept-ratio', type=str, default='0.75', help='MTP接受率列表，逗号分隔')
    parser.add_argument('--afratio', type=str, default='1:1',
                        help='afratio列表，格式: ffn_ws:attn_ws，逗号或分号分隔，如 4:16,8:16;16:16')

    # ========== 量化相关参数 ==========
    parser.add_argument('--linear-quant', type=str, default='W8A8_FP8', help='线性量化方法，如: W8A8_FP8')
    parser.add_argument('--kv-cache-quant', type=str, default='C8_FP8', help='KV缓存量化方法，如: C8_FP8')
    parser.add_argument('--moe-quant', type=str, default='W4A8_DYNAMIC', help='MOE量化方法，如: W4A8_DYNAMIC')
    parser.add_argument('--mlp-quant', type=str, default='DISABLED', help='MLP量化方法，如: DISABLED')
    parser.add_argument('--moe-shared-quant', type=str, default='W8A8_FP8', help='MOE共享量化方法，如: W8A8_FP8')

    # ========== 寻优控制参数 ==========
    parser.add_argument('--neg-metrics', type=str, default='batch_size,input_len', help='负反馈指标列表，逗号分隔')
    parser.add_argument('--thresholds', type=parse_dict_list_arg, required=True,
                        help='阈值字典，格式: key1:value1,key2:value2;key3:value3，如: TPOT:10')

    parser.add_argument('--ep-imbalance-coefficient', type=float, default=1.0,
                        help='Used to mitigate the long‑tail effect of expert routing when EP is enabled.')
    parser.add_argument('--prefix-hit-ratio', type=float, default=0.0,
                        help='prefix hit ratio.')
    parser.add_argument('--chunked-prefill-size', type=int, default=0,
                        help='Limit the total number of tokens in a single batch and a single dp during inference to \
                                                                reduce the memory footprint and prevent OOM.')
    args = parser.parse_args()

    args = Namespace(
        use_builtin_model=True,
        device_type="A6POD_2D",
        model_id="deepseek-ai/DeepSeek-V4-Pro",
        output_len=1024,
        input_len="3584,8192",
        batch_size=parse_batch_size("16"),
        max_batch_size=64,
        world_size="16",
        tp_size="4,8",
        embed_tp_size="2,4,8",
        lmhead_tp_size="2,4,8",
        pp_size=1,
        ep_size="4,8",
        external_shared_expert_rank_size=0,
        disagg="decode",
        num_mtp_tokens="2",
        mtp_accept_ratio="0.75",
        afratio="4:16,8:16;16:16"

        # 量化参数
        linear_quant="W8A8_FP8",
        kv_cache_quant="C8_FP8",
        moe_quant="W4A8_DYNAMIC",
        mlp_quant="DISABLED",
        moe_shared_quant="W8A8_FP8",

        # 寻优控制
        neg_metrics="batch_size,input_len",
        # thresholds=parse_dict_list_arg("TPOT:12,TTFT:0.4;E2ELAT:300"), #转换器
        ep_imbalance_coefficient=1.0,
        # prefix_hit_ratio=0.0,
        # chunked_prefill_size=0
    )
    do_search(args)


if __name__ == "__main__":
    main()