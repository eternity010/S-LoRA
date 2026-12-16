from dataclasses import dataclass
import numpy as np
import torch
from typing import List, Dict, Any
import time

from slora.common.mem_allocator import MemoryAllocator
from slora.utils.infer_utils import calculate_time, mark_start, mark_end


@dataclass
class InferAdapter:
    adapter_dirs: List[str]  # all adapters on the server
    a_loc: torch.Tensor  # a_loc[i] is a list of indices occupied by adapter i
    a_start: torch.Tensor  # a_start[i] is the start location of adapter i
    a_len: torch.Tensor  # a_len[i] is the number of cells occupied by adapter i
    a_scaling: torch.Tensor  # a_scaling[i] is the scaling factor of adapter i
    mem_manager: MemoryAllocator

    idx_map: Dict[str, int]
    prefetch_tag: Dict[str, int]
    cur_tag: int

    prefetch_stream: Any

    # LoRA 适配器分数相关数据结构
    adapter_scores: Dict[str, float]  # {adapter_dir: total_score} - 适配器综合分数
    score_update_counter: Dict[str, int]  # {adapter_dir: use_count} - 使用次数统计（兼容旧接口，实际由 usage_timestamps 驱动）
    usage_timestamps: Dict[str, list]  # {adapter_dir: [timestamp, ...]} - 滑动窗口使用时间戳
    usage_window: float  # 滑动窗口大小（秒），默认 300s
    last_access_time: Dict[str, float]  # {adapter_dir: timestamp} - 最后访问时间
    current_request_count: Dict[str, int]  # {adapter_dir: count} - 当前使用该适配器的请求数
    load_time: Dict[str, float]  # {adapter_dir: timestamp} - 适配器加载时间
    pending_adapter_counts: Dict[str, int]  # {adapter_dir: count} - 队列中等待该适配器的请求数
    # 副本保护列表：{adapter_dir: expiry_timestamp} - 保护期内不被淘汰
    protected_replicas: Dict[str, float]

    @classmethod
    def init(cls, mem_manager, prefetch_stream):
        return cls(
            adapter_dirs=[],
            a_loc=torch.empty(0, dtype=torch.long, device="cuda"),
            a_start=torch.empty(0, dtype=torch.long, device="cuda"),
            a_len=torch.empty(0, dtype=torch.long, device="cuda"),
            a_scaling=torch.empty(0, dtype=torch.float16, device="cuda"),
            mem_manager=mem_manager,
            idx_map={},
            prefetch_tag={},
            cur_tag=0,
            prefetch_stream=prefetch_stream,
            # 初始化分数相关数据结构
            adapter_scores={},
            score_update_counter={},
            usage_timestamps={},
            usage_window=300.0,
            last_access_time={},
            current_request_count={},
            load_time={},
            pending_adapter_counts={},
            protected_replicas={},
        )

    def update_adapter_stats_batch(self, batch_adapter_dirs: List[str]):
        """
        按批次更新显存中适配器的使用统计信息
        
        参数:
            batch_adapter_dirs: 当前批次中使用的所有适配器目录列表
        
        更新内容:
            - 使用次数 (score_update_counter)
            - 最后访问时间 (last_access_time)
            - 当前请求计数 (current_request_count)
        """
        current_time = time.time()
        
        # 统计批次中每个适配器出现的次数
        adapter_count = {}
        for adapter_dir in batch_adapter_dirs:
            if adapter_dir is None:
                continue
            # 只更新已加载到显存中的适配器
            if adapter_dir in self.idx_map:
                adapter_count[adapter_dir] = adapter_count.get(adapter_dir, 0) + 1
        
        # 批量更新统计信息
        for adapter_dir, count in adapter_count.items():
            # 更新滑动窗口使用时间戳
            if adapter_dir not in self.usage_timestamps:
                self.usage_timestamps[adapter_dir] = []
            self.usage_timestamps[adapter_dir].extend([current_time] * count)
            
            # 同步更新兼容字段（窗口内计数）
            cutoff = current_time - self.usage_window
            self.usage_timestamps[adapter_dir] = [t for t in self.usage_timestamps[adapter_dir] if t > cutoff]
            self.score_update_counter[adapter_dir] = len(self.usage_timestamps[adapter_dir])
            
            # 更新最后访问时间
            self.last_access_time[adapter_dir] = current_time

        # 以当前批次实际出现次数刷新活跃计数，避免逐 decode step 重复累加导致永久泄漏
        for ad in self.adapter_dirs:
            self.current_request_count[ad] = adapter_count.get(ad, 0)

    def sync_active_request_counts(self, active_counts: Dict[str, int]):
        """以 GPU 真实运行批次中的精确活跃请求数覆盖 current_request_count，防止计数漂移/泄漏。"""
        self.current_request_count = {
            ad: int(active_counts.get(ad, 0))
            for ad in self.adapter_dirs
        }
    
    def decrease_request_count(self, adapter_dir: str, count: int = 1):
        """
        减少适配器的当前请求计数（请求完成时调用）
        
        参数:
            adapter_dir: 适配器目录
            count: 要减少的请求数量
        """
        if adapter_dir is not None and adapter_dir in self.idx_map:
            current_count = self.current_request_count.get(adapter_dir, 0)
            self.current_request_count[adapter_dir] = max(0, current_count - count)

    def add_protection(self, adapter_dir: str, duration_sec: float = 30.0) -> None:
        """
        添加副本保护，duration_sec 后自动过期

        Args:
            adapter_dir: adapter 目录路径
            duration_sec: 保护时长（秒），默认 30

        Requirements: 2.4, 8.1
        """
        if duration_sec is None or duration_sec <= 0:
            return
        new_expiry = time.time() + float(duration_sec)
        existing = self.protected_replicas.get(adapter_dir, 0.0)
        if new_expiry > existing:
            self.protected_replicas[adapter_dir] = new_expiry

    def remove_protection(self, adapter_dir: str) -> None:
        """手动移除副本保护"""
        self.protected_replicas.pop(adapter_dir, None)

    def get_protected_count(self) -> int:
        """获取当前有效保护的副本数（自动清理过期条目）"""
        now = time.time()
        # 清理过期条目
        expired = [k for k, v in self.protected_replicas.items() if now >= v]
        for k in expired:
            del self.protected_replicas[k]
        return len(self.protected_replicas)

    def calculate_adapter_score(self, adapter_dir: str, 
                                weight_usage: float = 0.35,
                                weight_recency: float = 0.35, 
                                weight_pending: float = 0.3) -> float:
        """
        计算适配器的综合分数
        
        参数:
            adapter_dir: 适配器目录
            weight_usage: 使用次数权重
            weight_recency: 最近访问时间权重
            weight_pending: 队列等待请求数权重
        
        返回:
            综合分数（越高越重要，越不应被淘汰）
        """
        if adapter_dir not in self.idx_map:
            return 0.0
        
        # 1. 使用次数分数（滑动窗口 + 对数归一化，避免长期运行后 max_count 膨胀压缩区分度）
        current_time = time.time()
        cutoff = current_time - self.usage_window
        
        # 获取窗口内的使用次数
        timestamps = self.usage_timestamps.get(adapter_dir, [])
        usage_count = sum(1 for t in timestamps if t > cutoff)
        
        # 窗口内全局最大使用次数
        max_usage = 1
        for ad, ts_list in self.usage_timestamps.items():
            cnt = sum(1 for t in ts_list if t > cutoff)
            if cnt > max_usage:
                max_usage = cnt
        log_max = np.log1p(max_usage)
        usage_score = np.log1p(usage_count) / log_max if log_max > 0 else 0
        
        # 2. 最近访问时间分数（越近越高）
        last_access = self.last_access_time.get(adapter_dir, 0)
        time_since_access = current_time - last_access if last_access > 0 else float('inf')
        # 使用指数衰减，5分钟后分数降为0.37
        recency_score = np.exp(-time_since_access / 300)
        
        # 3. 队列等待请求数分数（对数归一化）
        # 队列中有等待请求的 adapter 更不应该被淘汰，淘汰后马上又要加载
        pending_count = self.pending_adapter_counts.get(adapter_dir, 0)
        max_pending = max(self.pending_adapter_counts.values()) if self.pending_adapter_counts else 0
        if max_pending > 0:
            log_max_pending = np.log1p(max_pending)
            pending_score = np.log1p(pending_count) / log_max_pending if log_max_pending > 0 else 0
        else:
            pending_score = 0
        
        # 综合分数
        total_score = (weight_usage * usage_score + 
                      weight_recency * recency_score + 
                      weight_pending * pending_score)
        
        # 更新缓存的分数
        self.adapter_scores[adapter_dir] = total_score
        
        return total_score
    
    def get_adapters_by_score(self, top_k: int = None, ascending: bool = False) -> List[tuple]:
        """
        根据分数排序获取适配器列表
        
        参数:
            top_k: 返回前k个适配器，None表示返回全部
            ascending: True表示升序（分数低的优先），False表示降序（分数高的优先）
        
        返回:
            [(adapter_dir, score), ...] 按分数排序的列表
        """
        # 计算所有已加载适配器的分数
        scored_adapters = []
        for adapter_dir in self.adapter_dirs:
            score = self.calculate_adapter_score(adapter_dir)
            scored_adapters.append((adapter_dir, score))
        
        # 排序
        scored_adapters.sort(key=lambda x: x[1], reverse=not ascending)
        
        # 返回top_k
        if top_k is not None:
            return scored_adapters[:top_k]
        return scored_adapters
    
    def print_adapter_stats(self, top_k: int = 10):
        """
        打印适配器统计信息（用于调试）
        
        参数:
            top_k: 显示前k个适配器的详细信息
        """
        print(f"\n{'='*80}")
        print(f"适配器统计信息 (显存中共 {len(self.adapter_dirs)} 个适配器)")
        print(f"{'='*80}")
        
        scored_adapters = self.get_adapters_by_score(top_k=top_k, ascending=False)
        
        print(f"{'排名':<6}{'适配器':<40}{'分数':<10}{'使用次数':<10}{'活跃请求':<10}")
        print(f"{'-'*80}")
        
        for rank, (adapter_dir, score) in enumerate(scored_adapters, 1):
            adapter_short = adapter_dir[-35:] if len(adapter_dir) > 35 else adapter_dir
            usage = self.score_update_counter.get(adapter_dir, 0)
            active = self.current_request_count.get(adapter_dir, 0)
            print(f"{rank:<6}{adapter_short:<40}{score:<10.4f}{usage:<10}{active:<10}")
        
        print(f"{'='*80}\n")

    def get_lora_memory_usage(self, max_lora_ratio: float = None) -> dict:
        """
        获取 LoRA 专用空间的使用情况
        
        参数:
            max_lora_ratio: LoRA 最大占用比例（0-1），用于计算 LoRA 专用空间使用率
        
        返回:
            {
                'total_cells': 总内存空间（cells），包括 KV cache 和 LoRA 空间,
                'lora_cells': LoRA 专用空间大小（cells），0 表示与 KV cache 共享,
                'used_cells': 已使用空间（cells）（整个池子）,
                'available_cells': 可用空间（cells）（整个池子）,
                'usage_ratio': 整个池子使用率（0-1）,
                'lora_used_cells': LoRA 适配器实际占用的 cells,
                'lora_max_cells': LoRA 空间上限（cells），由 max_lora_ratio 决定,
                'lora_usage_ratio': LoRA 使用率（0-1），= lora_used / lora_max,
                'num_adapters': 当前加载的适配器数量,
                'adapter_cells': 各适配器占用的 cells 列表,
                'adapter_cells_by_dir': 同一快照中 adapter 目录到占用 cells 的映射
            }
        """
        # 从 MemoryAllocator 获取基础数据
        total_cells = self.mem_manager.tot_size
        lora_cells = total_cells - self.mem_manager.cache_size
        available_cells = self.mem_manager.can_use_mem_size
        used_cells = total_cells - available_cells
        
        # 整个池子使用率
        usage_ratio = used_cells / total_cells if total_cells > 0 else 0.0
        
        # 获取适配器信息
        num_adapters = len(self.adapter_dirs)
        adapter_cells = self.a_len.cpu().tolist() if num_adapters > 0 else []
        if len(adapter_cells) != num_adapters:
            raise RuntimeError("Adapter residency and cell counts are inconsistent")
        adapter_cells_by_dir = dict(zip(self.adapter_dirs, adapter_cells))
        
        # 计算 LoRA 实际占用
        lora_used_cells = sum(adapter_cells)
        
        # 计算 LoRA 空间上限和使用率
        if max_lora_ratio is not None and max_lora_ratio > 0:
            lora_max_cells = int(total_cells * max_lora_ratio)
        else:
            # 没有设置 max_lora_ratio 时，以整个池子为上限
            lora_max_cells = total_cells
        
        lora_usage_ratio = lora_used_cells / lora_max_cells if lora_max_cells > 0 else 0.0
        
        return {
            'total_cells': total_cells,
            'lora_cells': lora_cells,
            'used_cells': used_cells,
            'available_cells': available_cells,
            'usage_ratio': float(usage_ratio),
            'lora_used_cells': lora_used_cells,
            'lora_max_cells': lora_max_cells,
            'lora_usage_ratio': float(lora_usage_ratio),
            'num_adapters': num_adapters,
            'adapter_cells': adapter_cells,
            'adapter_cells_by_dir': adapter_cells_by_dir,
        }

    def select_eviction_candidates(self, 
                                    evict_ratio: float = 0.2,
                                    preserve_adapters: set = None,
                                    max_lora_ratio: float = None) -> List[str]:
        """
        选择要淘汰的适配器候选者
        
        参数:
            evict_ratio: 淘汰的比例（0-1），默认 0.2 (20%)
            preserve_adapters: 必须保留的适配器集合（当前批次使用的）
            max_lora_ratio: LoRA 最大占用比例（0-1），如果设置，会确保 LoRA 不超过这个比例
        
        返回:
            要淘汰的适配器目录列表
        """
        # 边界情况：没有适配器
        if len(self.adapter_dirs) == 0:
            return []
        
        # 边界情况：evict_ratio 为 0
        if evict_ratio <= 0:
            return []
        
        # 确保 evict_ratio 在有效范围内
        evict_ratio = min(evict_ratio, 1.0)
        
        # 初始化保护集合
        if preserve_adapters is None:
            preserve_adapters = set()

        # 合并副本保护列表中未过期的 adapter
        now = time.time()
        expired = [k for k, v in self.protected_replicas.items() if now >= v]
        for k in expired:
            del self.protected_replicas[k]
        preserve_adapters = preserve_adapters | set(self.protected_replicas.keys())
        
        # 获取所有适配器的分数（升序排列，分数低的在前）
        scored_adapters = self.get_adapters_by_score(ascending=True)
        
        # 过滤掉保护列表中的适配器
        evictable_adapters = []
        for adapter_dir, score in scored_adapters:
            if adapter_dir not in preserve_adapters:
                evictable_adapters.append((adapter_dir, score))
        
        # 边界情况：没有可淘汰的适配器
        if len(evictable_adapters) == 0:
            return []
        
        # 计算要淘汰的数量（基于比例）
        num_to_evict = int(len(evictable_adapters) * evict_ratio)
        
        # 确保至少淘汰 1 个（如果有可淘汰的且 evict_ratio > 0）
        if num_to_evict == 0 and evict_ratio > 0:
            num_to_evict = 1
        
        # 如果设置了 max_lora_ratio，基于固定空间上限计算需要淘汰的数量
        if max_lora_ratio is not None and 0 < max_lora_ratio < 1:
            total_cells = self.mem_manager.tot_size
            max_lora_cells = int(total_cells * max_lora_ratio)
            
            # 计算当前 LoRA 实际占用（所有适配器的总和）
            adapter_cells_list = self.a_len.cpu().tolist() if len(self.adapter_dirs) > 0 else []
            current_lora_cells = sum(adapter_cells_list)
            
            # 计算需要释放的 cells
            cells_to_free = current_lora_cells - max_lora_cells
            
            if cells_to_free > 0:
                # 建立适配器到索引的映射
                adapter_indices = {}
                for i, dir_name in enumerate(self.adapter_dirs):
                    if dir_name not in adapter_indices:
                        adapter_indices[dir_name] = i
                
                # 累计淘汰适配器直到释放足够空间
                accumulated_cells = 0
                num_by_target = 0
                for adapter_dir, score in evictable_adapters:
                    if adapter_dir in adapter_indices:
                        idx = adapter_indices[adapter_dir]
                        adapter_cells = self.a_len[idx].item()
                        accumulated_cells += adapter_cells
                        num_by_target += 1
                        
                        if accumulated_cells >= cells_to_free:
                            break
                
                # 使用两种方法中的较大值，确保释放足够空间
                num_to_evict = max(num_to_evict, num_by_target)
        
        # 确保不超过可淘汰的总数
        num_to_evict = min(num_to_evict, len(evictable_adapters))
        
        # 选择低分适配器（已经按升序排列）
        candidates_to_evict = evictable_adapters[:num_to_evict]
        
        # 返回适配器目录列表
        eviction_list = [adapter_dir for adapter_dir, score in candidates_to_evict]
        
        return eviction_list

    def check_memory_threshold(self, threshold: float = 0.9, max_lora_ratio: float = None) -> dict:
        """
        检查 LoRA 内存使用率是否超过阈值
        
        基于 LoRA 实际占用 / LoRA 空间上限 来判断，而非整个池子的使用率。
        
        参数:
            threshold: 触发淘汰的阈值（0-1），默认 0.9 (90%)
            max_lora_ratio: LoRA 最大占用比例（0-1），用于计算 LoRA 空间上限
        
        返回:
            {
                'over_threshold': 是否超过阈值 (bool),
                'current_ratio': 当前 LoRA 使用率 (float),
                'threshold': 设置的阈值 (float),
                'usage_info': 内存使用详情 (dict)
            }
        """
        # 参数验证：确保 threshold 在有效范围内
        if threshold < 0 or threshold > 1:
            raise ValueError(f"threshold 必须在 [0, 1] 范围内，当前值: {threshold}")
        
        # 获取当前内存使用情况（传入 max_lora_ratio 以计算 LoRA 使用率）
        usage_info = self.get_lora_memory_usage(max_lora_ratio=max_lora_ratio)
        
        # 使用 LoRA 使用率（lora_used / lora_max）来判断
        current_ratio = usage_info['lora_usage_ratio']
        
        # 判断是否超过阈值
        over_threshold = current_ratio >= threshold
        
        # 构建返回结果
        result = {
            'over_threshold': over_threshold,
            'current_ratio': current_ratio,
            'threshold': threshold,
            'usage_info': usage_info
        }
        
        return result

    def execute_eviction(self, adapters_to_evict: List[str], max_lora_ratio: float = None) -> dict:
        """
        执行适配器淘汰并记录结果
        
        参数:
            adapters_to_evict: 要淘汰的适配器目录列表
            max_lora_ratio: LoRA 最大占用比例（0-1），用于计算使用率
        
        返回:
            {
                'before_usage': 淘汰前的内存使用情况,
                'after_usage': 淘汰后的内存使用情况,
                'evicted_adapters': 实际淘汰的适配器列表,
                'evicted_count': 淘汰的适配器数量,
                'cells_freed': 释放的 cells 数量
            }
        """
        # 记录淘汰前的内存使用情况
        before_usage = self.get_lora_memory_usage(max_lora_ratio=max_lora_ratio)
        
        # 初始化返回结果
        result = {
            'before_usage': before_usage,
            'after_usage': None,
            'evicted_adapters': [],
            'evicted_count': 0,
            'cells_freed': 0
        }
        
        # 边界情况：没有要淘汰的适配器
        if not adapters_to_evict or len(adapters_to_evict) == 0:
            result['after_usage'] = before_usage
            return result
        
        # 构建保留列表（当前所有适配器 - 要淘汰的）
        adapters_to_evict_set = set(adapters_to_evict)
        reserve_dirs = [d for d in self.adapter_dirs if d not in adapters_to_evict_set]
        
        # 记录实际要淘汰的适配器（只统计确实存在的）
        actual_evicted = [d for d in adapters_to_evict if d in self.adapter_dirs]
        
        # 如果没有实际要淘汰的适配器
        if len(actual_evicted) == 0:
            result['after_usage'] = before_usage
            return result
        
        # 打印淘汰信息
        print(f"\n   执行淘汰: 淘汰 {len(actual_evicted)} 个适配器")
        if len(actual_evicted) <= 5:
            print(f"   淘汰列表: {[d.split('/')[-1] for d in actual_evicted]}")
        else:
            print(f"   淘汰列表（前5个）: {[d.split('/')[-1] for d in actual_evicted[:5]]}...")
        
        # 调用 offload_adapters 执行淘汰
        self.offload_adapters(reserve_dirs)
        
        # 记录淘汰后的内存使用情况
        after_usage = self.get_lora_memory_usage(max_lora_ratio=max_lora_ratio)
        
        # 计算释放的空间
        cells_freed = before_usage['used_cells'] - after_usage['used_cells']
        
        # 更新返回结果
        result['after_usage'] = after_usage
        result['evicted_adapters'] = actual_evicted
        result['evicted_count'] = len(actual_evicted)
        result['cells_freed'] = cells_freed
        
        # 打印淘汰结果
        print(f"   淘汰完成: LoRA 使用率 {before_usage['lora_usage_ratio']:.1%} → {after_usage['lora_usage_ratio']:.1%}")
        print(f"   释放空间: {cells_freed} cells, 剩余 {after_usage['num_adapters']} 个适配器\n")
        
        return result

    def check_and_evict_by_threshold(self, 
                                      threshold: float = 0.9,
                                      evict_ratio: float = 0.2,
                                      preserve_adapters: set = None,
                                      max_lora_ratio: float = None) -> dict:
        """
        检查空间使用率，超过阈值时淘汰低分适配器
        
        这是阈值淘汰的主入口方法，协调各子步骤完成完整的淘汰流程。
        
        参数:
            threshold: 触发淘汰的阈值（0-1），默认 0.9 (90%)
            evict_ratio: 淘汰的比例（0-1），默认 0.2 (20%)
            preserve_adapters: 必须保留的适配器集合（当前批次使用的）
            max_lora_ratio: LoRA 最大占用比例（0-1），用于固定 LoRA 的空间上限
        
        返回:
            {
                'triggered': 是否触发了淘汰检查,
                'evicted': 是否实际执行了淘汰,
                'reason': 未淘汰的原因（如果未淘汰）,
                'before_usage': 检查前的内存使用情况,
                'after_usage': 淘汰后的内存使用情况（如果淘汰了）,
                'evicted_adapters': 被淘汰的适配器列表,
                'evicted_count': 淘汰的适配器数量,
                'cells_freed': 释放的空间大小
            }
        """
        # 步骤 1：检查是否超过阈值（基于 LoRA 使用率）
        check_result = self.check_memory_threshold(threshold, max_lora_ratio=max_lora_ratio)
        
        # 初始化返回结果
        result = {
            'triggered': True,
            'evicted': False,
            'reason': None,
            'before_usage': check_result['usage_info'],
            'after_usage': None,
            'evicted_adapters': [],
            'evicted_count': 0,
            'cells_freed': 0
        }
        
        # 步骤 2：判断是否超过阈值
        if not check_result['over_threshold']:
            # 未超过阈值，无需淘汰
            result['triggered'] = False
            result['reason'] = 'below_threshold'
            result['after_usage'] = check_result['usage_info']
            return result
        
        # 超过阈值，打印警告信息
        print(f"\n⚠️  LoRA 内存使用率 {check_result['current_ratio']:.1%} 超过阈值 {threshold:.1%}，触发淘汰")
        
        # 显示 LoRA 占用详情
        usage_info = check_result['usage_info']
        lora_used = usage_info['lora_used_cells']
        lora_max = usage_info['lora_max_cells']
        print(f"   LoRA 当前占用: {lora_used}/{lora_max} cells ({check_result['current_ratio']:.1%})")
        print(f"   总池使用率: {usage_info['usage_ratio']:.1%} ({usage_info['used_cells']}/{usage_info['total_cells']} cells)")
        if lora_used > lora_max:
            print(f"   需释放空间: {lora_used - lora_max} cells")
        
        # 检查是否有适配器可以淘汰
        num_adapters = check_result['usage_info']['num_adapters']
        if num_adapters == 0:
            print("   没有加载任何适配器，无需淘汰")
            result['reason'] = 'no_adapters'
            result['after_usage'] = check_result['usage_info']
            return result
        
        # 步骤 3：选择淘汰候选者
        candidates = self.select_eviction_candidates(
            evict_ratio=evict_ratio,
            preserve_adapters=preserve_adapters,
            max_lora_ratio=max_lora_ratio
        )
        
        # 检查是否有候选者
        if len(candidates) == 0:
            print(f"   所有 {num_adapters} 个适配器都在使用中或受保护，无法淘汰")
            result['reason'] = 'no_candidates'
            result['after_usage'] = check_result['usage_info']
            return result
        
        # 步骤 4：执行淘汰
        eviction_result = self.execute_eviction(candidates, max_lora_ratio=max_lora_ratio)
        
        # 更新返回结果
        result['evicted'] = True
        result['reason'] = None
        result['after_usage'] = eviction_result['after_usage']
        result['evicted_adapters'] = eviction_result['evicted_adapters']
        result['evicted_count'] = eviction_result['evicted_count']
        result['cells_freed'] = eviction_result['cells_freed']
        
        return result

    def log_eviction_summary(self, evict_result: dict):
        """
        打印详细的淘汰统计信息
        
        参数:
            evict_result: check_and_evict_by_threshold 返回的结果字典
        """
        if not evict_result['triggered']:
            return
        
        print(f"\n{'='*80}")
        print(f"LoRA 阈值淘汰统计")
        print(f"{'='*80}")
        
        before = evict_result['before_usage']
        print(f"淘汰前状态:")
        print(f"  - LoRA 使用: {before['lora_used_cells']}/{before['lora_max_cells']} cells "
              f"({before['lora_usage_ratio']:.1%})")
        print(f"  - 总池使用: {before['used_cells']}/{before['total_cells']} cells "
              f"({before['usage_ratio']:.1%})")
        print(f"  - 适配器数: {before['num_adapters']}")
        
        if evict_result['evicted']:
            after = evict_result['after_usage']
            print(f"\n淘汰操作:")
            print(f"  - 淘汰数量: {evict_result['evicted_count']}")
            print(f"  - 释放空间: {evict_result['cells_freed']} cells")
            
            if evict_result['evicted_adapters']:
                print(f"  - 淘汰列表（前5个）:")
                for adapter_dir in evict_result['evicted_adapters'][:5]:
                    adapter_name = adapter_dir.split('/')[-1]
                    score = self.adapter_scores.get(adapter_dir, 0.0)
                    print(f"      · {adapter_name} (分数: {score:.4f})")
            
            print(f"\n淘汰后状态:")
            print(f"  - LoRA 使用: {after['lora_used_cells']}/{after['lora_max_cells']} cells "
                  f"({after['lora_usage_ratio']:.1%})")
            print(f"  - 适配器数: {after['num_adapters']}")
            print(f"  - LoRA 使用率变化: {before['lora_usage_ratio']:.1%} → {after['lora_usage_ratio']:.1%}")
        else:
            print(f"\n淘汰结果: 未执行淘汰")
            print(f"  - 原因: {evict_result['reason']}")
        
        print(f"{'='*80}\n")


    # @calculate_time(show=True, min_cost_ms=0)
    def load_lora_A(self, adapter, loc, prefetch=False):
        r = adapter.r
        h = adapter.network_config["hidden_size"]
        head_num = adapter.network_config["num_attention_heads"]
        head_dim = h // head_num

        for i in range(adapter.network_config["num_hidden_layers"]):
            adapter.layers[i].load_to_gpu(prefetch=prefetch)
            #self.mem_manager.key_buffer[i][loc[:r]] = adapter.layers[i].q_lora_A.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r:r * 2]] = adapter.layers[i].k_lora_A.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r * 2:r * 3]] = adapter.layers[i].v_lora_A.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r * 3:r * 4]] = adapter.layers[i].o_lora_A.transpose(0, 1).reshape(r, head_num, head_dim)

            w_combined = adapter.layers[i].w_combined
            self.mem_manager.key_buffer[i][loc] = w_combined[0]

            #self.mem_manager.key_buffer[i][loc[:r]] = w_combined[0].T.reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r:r * 2]] = w_combined[1].T.reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r * 2:r * 3]] = w_combined[2].T.reshape(r, head_num, head_dim)
            #self.mem_manager.key_buffer[i][loc[r * 3:r * 4]] = w_combined[3].T.reshape(r, head_num, head_dim)

            adapter.layers[i].offload_from_gpu()


    # @calculate_time(show=True, min_cost_ms=0)
    def load_lora_B(self, adapter, loc, prefetch=False):
        r = adapter.r
        h = adapter.network_config["hidden_size"]
        head_num = adapter.network_config["num_attention_heads"]
        head_dim = h // head_num
        for i in range(adapter.network_config["num_hidden_layers"]):
            adapter.layers[i].load_to_gpu(prefetch=prefetch)
            # this copy on gpu takes very few time, ~3ms for the following lines of copy
            #self.mem_manager.value_buffer[i][loc[:r]] = adapter.layers[i].q_lora_B.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r:r * 2]] = adapter.layers[i].k_lora_B.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r * 2:r * 3]] = adapter.layers[i].v_lora_B.transpose(0, 1).reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r * 3:r * 4]] = adapter.layers[i].o_lora_B.transpose(0, 1).reshape(r, head_num, head_dim)

            w_combined = adapter.layers[i].w_combined
            self.mem_manager.value_buffer[i][loc] = w_combined[1]

            #self.mem_manager.value_buffer[i][loc[:r]] = w_combined[4].reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r:r * 2]] = w_combined[5].reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r * 2:r * 3]] = w_combined[6].reshape(r, head_num, head_dim)
            #self.mem_manager.value_buffer[i][loc[r * 3:r * 4]] = w_combined[7].reshape(r, head_num, head_dim)

            adapter.layers[i].offload_from_gpu()

    # @calculate_time(show=True, min_cost_ms=0)
    def load_adapters(self, adapters, prefetch=False,
                      enable_threshold_eviction=True,
                      threshold=0.9,
                      evict_ratio=0.2,
                      max_lora_ratio=None,
                      active_batch_adapters=None):
        """
        加载 LoRA 适配器到 GPU 内存
        
        参数:
            adapters: 要加载的适配器列表
            prefetch: 是否为预取模式
            enable_threshold_eviction: 是否启用阈值淘汰（默认 True）
            threshold: 淘汰阈值（0-1），默认 0.9 (90%)
            evict_ratio: 淘汰比例（0-1），默认 0.2 (20%)
            max_lora_ratio: LoRA 最大占用比例（0-1），用于固定 LoRA 的空间上限
            active_batch_adapters: 当前活跃批次使用的适配器集合，用于保护
        """
        # func_name = "realload" if not prefetch else "prefetch"
        # mark_start(func_name)
        if len(adapters) == 0:
            print(f"load 0 adapters, {len(self.adapter_dirs)} in total")
            return

        if prefetch:
            self.cur_tag ^= 1
            capacity = self.mem_manager.can_use_mem_size
            new_adapters = []
            tot_size = 0
            # mark_start("load scan")
            for adapter in adapters:
                self.prefetch_tag[adapter.lora_dir] = self.cur_tag
                if adapter is not None and adapter.lora_dir not in self.idx_map:
                    if tot_size + adapter.r * 4 > capacity:
                        break
                    new_adapters.append(adapter)
                    tot_size += adapter.r * 4
            # mark_end("load scan")
            print(f"prefetch {len(new_adapters)} adapters, "
                  f"{len(self.adapter_dirs) + len(new_adapters)} in total")
        else:
            new_adapters = []
            tot_size = 0
            # mark_start("load scan")
            for adapter in adapters:
                if adapter is not None and adapter.lora_dir not in self.idx_map:
                    new_adapters.append(adapter)
                    tot_size += adapter.r * 4
            # mark_end("load scan")
            print(f"load {len(new_adapters)} adapters, {len(self.adapter_dirs) + len(new_adapters)} in total")

        # ===== 新增：加载前阈值检查 =====
        if not prefetch and enable_threshold_eviction and len(new_adapters) > 0:
            # 收集即将加载的适配器作为保护对象
            preserve_dirs = set()
            for adapter in new_adapters:
                if adapter is not None:
                    preserve_dirs.add(adapter.lora_dir)
            
            # 也保护当前预取标记中的适配器
            for adapter_dir in self.adapter_dirs:
                if adapter_dir in self.prefetch_tag and self.prefetch_tag[adapter_dir] == self.cur_tag:
                    preserve_dirs.add(adapter_dir)
            
            # **关键**：保护当前活跃批次使用的适配器
            # 避免在加载新 adapters 时淘汰正在使用的 adapters
            if active_batch_adapters:
                preserve_dirs.update(active_batch_adapters)
                print(f"   [加载时] 保护活跃批次的 {len(active_batch_adapters)} 个适配器")
            
            # 执行阈值检查和可能的淘汰
            evict_result = self.check_and_evict_by_threshold(
                threshold=threshold,
                evict_ratio=evict_ratio,
                preserve_adapters=preserve_dirs,
                max_lora_ratio=max_lora_ratio
            )
            
            # 淘汰后可选的日志输出（调试用）
            # if evict_result['evicted']:
            #     print(f"   阈值淘汰后剩余空间: {evict_result['after_usage']['available_cells']} cells")
        # ===== 新增结束 =====

        new_loc = self.mem_manager.alloc(tot_size)
        # assert len(new_loc) == tot_size
        start_offset = self.a_start.shape[0]
        self.a_start = torch.cat((self.a_start, torch.empty(len(new_adapters,), dtype=torch.long, device="cuda")))
        len_offset = self.a_len.shape[0]
        self.a_len = torch.cat((self.a_len, torch.empty(len(new_adapters,), dtype=torch.long, device="cuda")))
        loc_offset = self.a_loc.shape[0]
        self.a_loc = torch.cat((self.a_loc, torch.empty(tot_size, dtype=torch.long, device="cuda")))

        cum_loc = 0
        cum_loc_list = []
        current_time = time.time()
        for i, new_adapter in enumerate(new_adapters):
            cum_loc_list.append(cum_loc)
            self.idx_map[new_adapter.lora_dir] = len(self.adapter_dirs)
            self.adapter_dirs.append(new_adapter.lora_dir)
            self.a_start[start_offset + i] = loc_offset + cum_loc
            self.a_len[len_offset + i] = new_adapter.r * 4
            self.a_loc[loc_offset + cum_loc: loc_offset + cum_loc + new_adapter.r * 4] = (
                    new_loc[cum_loc: cum_loc + new_adapter.r * 4])
            cum_loc += new_adapter.r * 4
            
            # 记录加载时间
            if new_adapter.lora_dir not in self.load_time:
                self.load_time[new_adapter.lora_dir] = current_time
                # 初始化其他统计数据
                self.adapter_scores[new_adapter.lora_dir] = 0.0
                self.score_update_counter[new_adapter.lora_dir] = 0
                self.usage_timestamps[new_adapter.lora_dir] = []
                self.last_access_time[new_adapter.lora_dir] = current_time
                self.current_request_count[new_adapter.lora_dir] = 0
        self.a_scaling = torch.cat((self.a_scaling, torch.tensor([adapter.scaling for adapter in new_adapters], dtype=torch.float16, device="cuda")))

        #if prefetch:
        #    torch.cuda.synchronize()
        #    tic1 = time.time()

        if prefetch:
            with torch.cuda.stream(self.prefetch_stream):
                new_loc = new_loc.clone()
                for i, new_adapter in enumerate(new_adapters):
                    #self.idx_map[new_adapter.lora_dir] = len(self.adapter_dirs)
                    #self.adapter_dirs.append(new_adapter.lora_dir)
                    #self.a_start[start_offset + i] = loc_offset + cum_loc
                    #self.a_len[len_offset + i] = new_adapter.r * 4

                    cum_loc = cum_loc_list[i]
                    self.load_lora_A(new_adapter, new_loc[cum_loc: cum_loc + new_adapter.r * 4], prefetch)
                    self.load_lora_B(new_adapter, new_loc[cum_loc: cum_loc + new_adapter.r * 4], prefetch)

                    #self.load_lora_A(new_adapter, None, prefetch)
                    #self.load_lora_B(new_adapter, None, prefetch)
        else:
            for i, new_adapter in enumerate(new_adapters):
                cum_loc = cum_loc_list[i]
                self.load_lora_A(new_adapter, new_loc[cum_loc: cum_loc + new_adapter.r * 4], prefetch)
                self.load_lora_B(new_adapter, new_loc[cum_loc: cum_loc + new_adapter.r * 4], prefetch)

            #if prefetch:
        #    tic2 = time.time()
        #    torch.cuda.synchronize()
        #    tic3 = time.time()
        #    print("launch time", tic2 - tic1, flush=True)
        #    print("total time", tic3 - tic1, flush=True)
        # mark_end(func_name)
        # print(f"current adapters on batch (loaded {len(new_adapters)})",
        #       len(self.adapter_dirs), self.adapter_dirs)
        # print(self.mem_manager.can_use_mem_size_suffix // 4 / 32)

    def _prune_expired_protections(self, now: float = None) -> None:
        now = time.time() if now is None else now
        expired = [k for k, v in self.protected_replicas.items() if now >= v]
        for k in expired:
            del self.protected_replicas[k]

    def preload_adapter(
        self,
        adapter,
        preserve_sec: float = 30.0,
        active_batch_adapters=None,
        waiting_adapters=None,
        redundant_adapters=None,
        max_lora_ratio: float = None,
        active_peak_kv_cells: int = 0,
        kv_headroom_cells: int = 0,
        max_protected_replica_cells: int = None,
        allow_non_redundant_eviction: bool = True,
        singleton_min_idle_sec: float = 0.0,
    ) -> dict:
        """
        安全、预算感知的单 adapter 预取原语。

        保证：
        1. 幂等：目标 adapter 已常驻时仅续期保护，不重复拷贝也不触发淘汰；
        2. 统一池峰值 KV 护栏：绝不挤占活跃批次未来峰值 KV 与安全余量；
        3. LoRA 配额守卫：遵守 max_lora_ratio 与可选的受保护副本子配额上限；
        4. 集群冗余优先 + 冷孤本护盾的按需精确淘汰：优先淘汰跨卡冗余副本，其次仅淘汰
           已闲置 >= singleton_min_idle_sec 的冷门单副本，释放刚好满足 4 * rank 所需的
           最小空间；若可淘汰空间不足则原子放弃，绝不破坏现场。
        """
        adapter_dir = adapter.lora_dir
        adapter_cells = int(adapter.r * 4)
        active_peak_kv_cells = max(0, int(active_peak_kv_cells or 0))
        kv_headroom_cells = max(0, int(kv_headroom_cells or 0))
        singleton_min_idle_sec = max(0.0, float(singleton_min_idle_sec or 0.0))
        now = time.time()
        self._prune_expired_protections(now)

        usage = self.get_lora_memory_usage(max_lora_ratio=max_lora_ratio)
        total_cells = usage['total_cells']
        available_cells = usage['available_cells']
        current_lora_cells = usage['lora_used_cells']
        adapter_cells_by_dir = usage['adapter_cells_by_dir']

        def _make_result(
            *,
            success: bool,
            skipped: bool = False,
            reason: str = None,
            error: str = None,
            already_resident: bool = False,
            evicted_adapters=None,
            evicted_cells: int = 0,
            evicted_redundant_count: int = 0,
            load_time_ms: float = 0.0,
            post_lora_cells: int = current_lora_cells,
            cells_needed: int = 0,
            evictable_cells: int = 0,
        ) -> dict:
            return {
                "success": success,
                "skipped": skipped,
                "reason": reason,
                "error": error,
                "already_resident": already_resident,
                "adapter_dir": adapter_dir,
                "adapter_cells": adapter_cells,
                "evicted_adapters": list(evicted_adapters or []),
                "evicted_cells": int(evicted_cells),
                "evicted_redundant_count": int(evicted_redundant_count),
                "load_time_ms": float(load_time_ms),
                "peak_kv_cells": active_peak_kv_cells,
                "kv_headroom_cells": kv_headroom_cells,
                "post_lora_cells": int(post_lora_cells),
                "total_cells": int(total_cells),
                "cells_needed": int(cells_needed),
                "evictable_cells": int(evictable_cells),
            }

        # 1. 幂等：已常驻则仅续期保护，不加载、不淘汰
        if adapter_dir in self.idx_map:
            if preserve_sec and preserve_sec > 0:
                self.add_protection(adapter_dir, preserve_sec)
            return _make_result(success=True, already_resident=True)

        # 2. 计算统一池与 LoRA 配额允许的 LoRA 总占用上限
        live_kv_cells = max(0, total_cells - available_cells - current_lora_cells)
        required_kv_cells = max(live_kv_cells, active_peak_kv_cells) + kv_headroom_cells
        kv_allowed_lora_cells = total_cells - required_kv_cells
        if max_lora_ratio is not None and 0 < max_lora_ratio <= 1.0:
            ratio_allowed_lora_cells = int(total_cells * max_lora_ratio)
            allowed_lora_cells = min(kv_allowed_lora_cells, ratio_allowed_lora_cells)
        else:
            allowed_lora_cells = kv_allowed_lora_cells

        if allowed_lora_cells < adapter_cells:
            reason = (
                "insufficient_kv_headroom"
                if kv_allowed_lora_cells < adapter_cells
                else "exceeds_lora_budget"
            )
            return _make_result(
                success=False,
                skipped=True,
                reason=reason,
                cells_needed=adapter_cells,
            )

        # 3. 可选的受保护副本子配额上限检查
        if max_protected_replica_cells is not None and preserve_sec and preserve_sec > 0:
            current_protected_cells = sum(
                adapter_cells_by_dir.get(d, 0) for d in self.protected_replicas
            )
            if current_protected_cells + adapter_cells > int(max_protected_replica_cells):
                return _make_result(
                    success=False,
                    skipped=True,
                    reason="replica_budget_full",
                    cells_needed=adapter_cells,
                )

        # 4. 计算精确需腾出的 cells（同时满足配额上限与底层分配器可用空间）
        cells_to_free_for_budget = max(0, current_lora_cells + adapter_cells - allowed_lora_cells)
        cells_to_free_for_alloc = max(0, adapter_cells - available_cells)
        cells_to_free = max(cells_to_free_for_budget, cells_to_free_for_alloc)

        # 5. 构建硬保护集合（活跃批次 + 排队队列 + 未过期保护副本 + 正在预取 + 目标自身）
        protected = {adapter_dir}
        if active_batch_adapters:
            protected.update(active_batch_adapters)
        if waiting_adapters:
            protected.update(waiting_adapters)
        protected.update(self.protected_replicas.keys())
        protected.update(d for d, cnt in self.current_request_count.items() if cnt > 0)
        for d in self.adapter_dirs:
            if d in self.prefetch_tag and self.prefetch_tag[d] == self.cur_tag:
                protected.add(d)

        evicted_adapters = []
        evicted_cells = 0
        evicted_redundant_count = 0

        # 6. 若需要腾出空间：跨卡冗余优先，其次满足冷度护盾的低分闲置孤本，精确凑够即止（原子回退）
        if cells_to_free > 0:
            redundant_set = set(redundant_adapters or ())
            scored_adapters = self.get_adapters_by_score(ascending=True)
            tier1_redundant = [
                (d, score) for d, score in scored_adapters
                if d not in protected and d in redundant_set and adapter_cells_by_dir.get(d, 0) > 0
            ]
            tier2_singleton = (
                [
                    (d, score) for d, score in scored_adapters
                    if d not in protected
                    and d not in redundant_set
                    and adapter_cells_by_dir.get(d, 0) > 0
                    and (
                        singleton_min_idle_sec <= 0.0
                        or (now - float(self.last_access_time.get(d, 0.0))) >= singleton_min_idle_sec
                    )
                ]
                if allow_non_redundant_eviction
                else []
            )

            chosen = []
            accumulated_cells = 0
            chosen_redundant = 0
            for is_redundant, tier in ((True, tier1_redundant), (False, tier2_singleton)):
                for cand_dir, _score in tier:
                    if accumulated_cells >= cells_to_free:
                        break
                    chosen.append(cand_dir)
                    accumulated_cells += adapter_cells_by_dir[cand_dir]
                    if is_redundant:
                        chosen_redundant += 1
                if accumulated_cells >= cells_to_free:
                    break

            if accumulated_cells < cells_to_free:
                return _make_result(
                    success=False,
                    skipped=True,
                    reason="insufficient_evictable_lora_cells",
                    cells_needed=cells_to_free,
                    evictable_cells=accumulated_cells,
                )

            eviction_result = self.execute_eviction(chosen, max_lora_ratio=max_lora_ratio)
            evicted_adapters = eviction_result.get('evicted_adapters', [])
            evicted_cells = eviction_result.get('cells_freed', 0)
            evicted_redundant_count = sum(1 for d in evicted_adapters if d in redundant_set)

            if self.mem_manager.can_use_mem_size < adapter_cells:
                after_usage = self.get_lora_memory_usage(max_lora_ratio=max_lora_ratio)
                return _make_result(
                    success=False,
                    skipped=True,
                    reason="insufficient_pool_after_eviction",
                    evicted_adapters=evicted_adapters,
                    evicted_cells=evicted_cells,
                    evicted_redundant_count=evicted_redundant_count,
                    post_lora_cells=after_usage['lora_used_cells'],
                    cells_needed=cells_to_free,
                    evictable_cells=evicted_cells,
                )

        # 7. 关闭内部粗粒度阈值淘汰，直接精确加载目标权重并计时
        load_start = time.perf_counter()
        self.load_adapters(
            [adapter],
            prefetch=False,
            enable_threshold_eviction=False,
            max_lora_ratio=max_lora_ratio,
            active_batch_adapters=protected,
        )
        load_time_ms = (time.perf_counter() - load_start) * 1000.0

        if preserve_sec and preserve_sec > 0:
            self.add_protection(adapter_dir, preserve_sec)

        after_usage = self.get_lora_memory_usage(max_lora_ratio=max_lora_ratio)
        return _make_result(
            success=True,
            evicted_adapters=evicted_adapters,
            evicted_cells=evicted_cells,
            evicted_redundant_count=evicted_redundant_count,
            load_time_ms=load_time_ms,
            post_lora_cells=after_usage['lora_used_cells'],
            cells_needed=cells_to_free,
            evictable_cells=evicted_cells,
        )
    

    # @calculate_time(show=True, min_cost_ms=0)
    def offload_adapters(self, reserve_adapter_dirs):
        """
        卸载不需要的 LoRA 适配器，释放显存
        
        淘汰策略：
        1. 保留在 reserve_adapter_dirs 列表中的适配器
        2. 保留正在预取的适配器（通过 prefetch_tag 保护）
        3. 淘汰其他所有适配器
        
        参数:
            reserve_adapter_dirs: 需要保留的适配器目录列表
                                 如果为空列表，则卸载所有适配器
                                 如果包含所有已加载的适配器，则不卸载任何适配器
        """
        # 情况1：保留列表包含所有已加载的适配器，无需卸载
        if len(reserve_adapter_dirs) == len(self.adapter_dirs):
            print(f"offload 0 adapters, {len(self.adapter_dirs)} remains")
            return
        
        # 情况2：保留列表为空，卸载所有适配器
        if len(reserve_adapter_dirs) == 0:
            print(f"offload {len(self.adapter_dirs)} adapters, 0 remains")
            # 释放所有适配器占用的显存
            self.mem_manager.free(self.a_loc)
            # 清空所有适配器相关的数据结构
            self.adapter_dirs=[]
            self.a_loc=torch.empty(0, dtype=torch.long, device="cuda")
            self.a_start=torch.empty(0, dtype=torch.long, device="cuda")
            self.a_len=torch.empty(0, dtype=torch.long, device="cuda")
            self.a_scaling=torch.empty(0, dtype=torch.float16, device="cuda")
            self.idx_map={}
            self.adapter_scores.clear()
            self.score_update_counter.clear()
            self.usage_timestamps.clear()
            self.last_access_time.clear()
            self.current_request_count.clear()
            self.load_time.clear()
            self.protected_replicas.clear()
            return

        # 情况3：部分保留，部分淘汰
        # mark_start("offload scan")
        remove_ind = []      # 存储需要释放的内存索引
        left_ind = []        # 存储需要保留的适配器索引
        new_adapter_dirs = [] # 保留的适配器目录列表
        removed_adapter_dirs = []  # 记录被移除的适配器（用于清理统计数据）
        self.idx_map = {}    # 重建索引映射
        
        # 扫描所有已加载的适配器，决定哪些保留，哪些淘汰
        for i, adapter_dir in enumerate(self.adapter_dirs):
            # 淘汰条件：不在保留列表中 且 （不在预取中 或 预取已完成）
            # 保留条件：在保留列表中 或 正在预取（prefetch_tag 匹配当前标签）
            if (adapter_dir not in reserve_adapter_dirs and
                (adapter_dir not in self.prefetch_tag or
                 self.prefetch_tag[adapter_dir] != self.cur_tag)):
                # 标记为淘汰：记录该适配器占用的内存索引
                remove_ind.append(self.a_loc[self.a_start[i]:self.a_start[i] + self.a_len[i]])
                removed_adapter_dirs.append(adapter_dir)
            else:
                # 标记为保留：记录索引并更新映射
                left_ind.append(i)
                self.idx_map[adapter_dir] = len(new_adapter_dirs)
                new_adapter_dirs.append(adapter_dir)
        
        # 如果没有需要淘汰的适配器，直接返回
        if len(remove_ind) == 0:
            return
        # mark_end("offload scan")
        
        # 清理被卸载适配器的统计数据（分数、使用次数、访问时间等）
        for adapter_dir in removed_adapter_dirs:
            self.adapter_scores.pop(adapter_dir, None)
            self.score_update_counter.pop(adapter_dir, None)
            self.usage_timestamps.pop(adapter_dir, None)
            self.last_access_time.pop(adapter_dir, None)
            self.current_request_count.pop(adapter_dir, None)
            self.load_time.pop(adapter_dir, None)
            self.protected_replicas.pop(adapter_dir, None)
        
        # 更新适配器目录列表
        self.adapter_dirs = new_adapter_dirs
        # 计算保留适配器占用的总大小
        tot_size = torch.sum(self.a_len[left_ind]).item()
        print(f"offload {len(remove_ind)} adapters, {len(left_ind)} remains")

        # 合并所有需要释放的内存索引
        # mark_start("offload cat")
        remove_ind = torch.cat(remove_ind)
        # mark_end("offload cat")
        
        # 释放被淘汰适配器占用的显存
        # mark_start("offload free mem manager")
        self.mem_manager.free(remove_ind)
        # mark_end("offload free mem manager")
        
        # 重建保留适配器的索引结构
        # mark_start("offload torch.empty")
        new_a_len = torch.empty(len(left_ind), dtype=torch.long, device="cuda")
        new_a_start = torch.empty(len(left_ind), dtype=torch.long, device="cuda")
        new_a_scaling = torch.empty(len(left_ind), dtype=torch.float16, device="cuda")
        new_a_loc = torch.empty(tot_size, dtype=torch.long, device="cuda")
        # mark_end("offload torch.empty")

        # 复制保留适配器的长度和缩放因子
        new_a_len[:] = self.a_len[left_ind]
        # 重新计算起始位置（从0开始，连续排列）
        new_a_start[0] = 0
        new_a_start[1:] = torch.cumsum(new_a_len, dim=0)[:-1]
        new_a_scaling[:] = self.a_scaling[left_ind]
        
        # 使用 Triton 内核高效地复制保留适配器的内存位置信息
        # mark_start("offload a_loc update")
        launch_var_len_copy_triton(self.a_start[left_ind], new_a_len,
                                   self.a_loc, new_a_start, new_a_loc)
        # mark_end("offload a_loc update")

        # 更新所有索引结构
        self.a_start = new_a_start
        self.a_len = new_a_len
        self.a_loc = new_a_loc
        self.a_scaling = new_a_scaling

        # print(f"current adapters on batch (offloaded {len(remove_ind)})",
        #       len(self.adapter_dirs), self.adapter_dirs)
        # print(self.mem_manager.can_use_mem_size_suffix // 4 / 32)


import triton
import triton.language as tl


@triton.jit
def var_len_copy_kernel_triton(old_a_start, old_a_len, old_a_location, new_a_start, new_a_location,
                               BLOCK_SIZE: tl.constexpr):
    a_id = tl.program_id(0)
    length = tl.load(old_a_len + a_id)
    old_start = tl.load(old_a_start + a_id)
    new_start = tl.load(new_a_start + a_id)
    old_offset = tl.arange(0, BLOCK_SIZE)
    new_offset = tl.arange(0, BLOCK_SIZE)
    for i in range(0, length, BLOCK_SIZE):
        v = tl.load(old_a_location + old_start + i + old_offset, mask=old_offset < length)
        tl.store(new_a_location + new_start + i + new_offset, v, mask=new_offset < length)


def launch_var_len_copy_triton(old_a_start, old_a_len, old_location, new_a_start, new_a_location):
    BLOCK_SIZE = 256
    grid_size = (len(old_a_start),)

    var_len_copy_kernel_triton[grid_size](
        old_a_start, old_a_len, old_location, new_a_start, new_a_location, BLOCK_SIZE)


"""
from cupyx import jit
import cupy
import torch


@jit.rawkernel()
def var_len_copy_kernel(old_a_start, old_a_len, old_a_location, new_a_start, new_a_location,
                        BLOCK_SIZE):
    a_id = jit.blockIdx.x
    t_id = jit.threadIdx.x
    for i in range(t_id, old_a_len[a_id], BLOCK_SIZE):
        new_a_location[new_a_start[a_id] + i] = old_a_location[old_a_start[a_id] + i]


def launch_var_len_copy(old_a_start, old_a_len, old_location, new_a_start, new_a_location):
    BLOCK_SIZE = 128
    print(BLOCK_SIZE)
    grid_size = (len(old_a_start),)
    assert len(old_a_start) == len(new_a_start) == len(old_a_len)
    block_size = (BLOCK_SIZE,)

    var_len_copy_kernel(grid_size, block_size,
        (cupy.asarray(old_a_start),
         cupy.asarray(old_a_len),
         cupy.asarray(old_location),
         cupy.asarray(new_a_start),
         cupy.asarray(new_a_location),
         BLOCK_SIZE))
"""
