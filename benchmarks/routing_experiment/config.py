"""
Experiment configuration module for routing strategy comparison.
"""

from dataclasses import dataclass
import math
from typing import List, Tuple, Optional


@dataclass
class ExperimentConfig:
    """Single experiment configuration"""
    
    # Routing strategy
    routing_strategy: str  # "round-robin" | "adapter-aware"
    
    # Workload parameters
    num_adapters: int
    alpha: float  # Power Law distribution parameter
    req_rate: float  # Request rate (req/s)
    duration: int  # Experiment duration (seconds)
    cv: float = 1.0  # Coefficient of variation
    workload_type: str = "synthetic"  # synthetic | trace | validation | cache-validation | inference[-multi]-smoke
    trace_file: Optional[str] = None
    workload_name: Optional[str] = None
    
    # Token length ranges
    input_range: Tuple[int, int] = (128, 512)
    output_range: Tuple[int, int] = (64, 256)
    
    # Environment configuration
    gpu_ids: str = "1,2,3"
    num_workers: int = 3
    num_token: int = 15000
    allow_shared_gpu: bool = False  # Permit other GPU compute processes; not an exclusivity guarantee
    
    # Router parameters (adapter-aware only)
    routing_w1: float = 1.0  # Cache affinity weight
    routing_w2: float = 1.0  # Load penalty weight (Load/Capacity, Load = prefill tokens only)
    routing_w3: float = 0.0  # Rank mismatch penalty

    # Memory parameters
    max_lora_ratio: float = 0.2  # Max LoRA memory ratio (0-1)
    routing_capacity: Optional[float] = None  # Calibrated RWPT pressure capacity
    
    # Load metric ablation
    load_metric: str = "rwpt"  # queue_length | active_requests | token_count[_active] | rwpt[_active]
    profiled_rank_beta: float = 0.00845  # Offline-profiled rank-cost coefficient
    resource_routing_mode: str = "off"  # off | guard | tiered
    replication_mode: str = "off"  # off | conflict | popularity | dlora
    
    # Hot adapter replication
    enable_replication: bool = False  # 是否启用主动复制
    cooldown_sec: float = 5.0        # 同一 adapter 两次复制最小间隔
    patrol_interval_sec: float = 1.0  # 巡检周期
    protection_sec: float = 30.0      # 新副本淘汰保护时长
    replication_congestion_threshold: float = 1.0  # 归一化 RWPT 主动复制触发阈值
    
    def validate(self) -> None:
        """Validate configuration parameters"""
        if self.routing_strategy not in ["round-robin", "adapter-aware"]:
            raise ValueError(
                f"Invalid routing_strategy: {self.routing_strategy}, "
                f"must be 'round-robin' or 'adapter-aware'"
            )
        
        if not 0.1 <= self.alpha <= 1.0:
            raise ValueError(f"Alpha must be in [0.1, 1.0], got {self.alpha}")

        if self.workload_type not in ("synthetic", "trace", "beta-comparison", "validation", "cache-validation",
                                      "inference-smoke", "inference-multi-smoke"):
            raise ValueError(f"Invalid workload_type: {self.workload_type}")

        if self.workload_type in ('trace', 'beta-comparison') and not self.trace_file:
            raise ValueError("trace_file must be set when workload_type is 'trace'")
        
        if not 10 <= self.num_adapters <= 200:
            raise ValueError(
                f"num_adapters must be in [10, 200], got {self.num_adapters}"
            )
        
        if self.req_rate <= 0:
            raise ValueError(f"req_rate must be positive, got {self.req_rate}")
        
        if self.duration <= 0:
            raise ValueError(f"duration must be positive, got {self.duration}")
        
        if self.num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {self.num_workers}")
        if type(self.allow_shared_gpu) is not bool:
            raise ValueError('allow_shared_gpu must be a boolean')
        if self.workload_type == 'beta-comparison' and (
                self.allow_shared_gpu or self.num_workers != 2
                or self.routing_strategy != 'adapter-aware' or self.load_metric != 'rwpt_active'
                or self.enable_replication or self.resource_routing_mode != 'off'
                or self.replication_mode != 'off'
                or (self.routing_w1, self.routing_w2, self.routing_w3) != (1.0, 0.4, 0.0)):
            raise ValueError('beta-comparison requires two exclusive GPUs, rwpt_active, w1/w2/w3=1/0.4/0 and no replication')
        if self.workload_type == 'cache-validation' and (
                self.num_workers != 1 or self.routing_strategy != 'adapter-aware'
                or self.enable_replication or self.resource_routing_mode != 'off'
                or self.replication_mode != 'off'):
            raise ValueError('cache-validation requires one adapter-aware worker without replication')
        if self.workload_type == 'inference-smoke' and (
                self.num_workers != 1 or self.routing_strategy != 'adapter-aware'
                or self.enable_replication or self.resource_routing_mode != 'off'
                or self.replication_mode != 'off'):
            raise ValueError('inference-smoke requires one adapter-aware worker without replication')
        if self.workload_type == 'inference-multi-smoke' and (
                self.num_workers < 2 or self.routing_strategy != 'adapter-aware'
                or self.enable_replication or self.resource_routing_mode != 'off'
                or self.replication_mode != 'off'):
            raise ValueError('inference-multi-smoke requires at least two adapter-aware workers without replication')
        gpu_ids = self.gpu_ids.split(',')
        if (len(gpu_ids) != self.num_workers or len(set(gpu_ids)) != len(gpu_ids)
                or any(not gpu.isdigit() for gpu in gpu_ids)):
            raise ValueError("gpu_ids must contain one distinct numeric ID per worker")
        
        if self.num_token <= 0:
            raise ValueError(f"num_token must be positive, got {self.num_token}")

        if not 0.0 < self.max_lora_ratio < 1.0:
            raise ValueError(f"max_lora_ratio must be in (0, 1), got {self.max_lora_ratio}")
        if (self.routing_capacity is not None
                and (not math.isfinite(self.routing_capacity) or self.routing_capacity <= 0)):
            raise ValueError("routing_capacity must be finite and positive or None")
        
        if self.load_metric not in (
            "queue_length", "active_requests", "token_count", "token_count_active", "rwpt", "rwpt_active"
        ):
            raise ValueError(f"Invalid load_metric: {self.load_metric}")

        if self.resource_routing_mode not in ("off", "guard", "tiered"):
            raise ValueError(f"Invalid resource_routing_mode: {self.resource_routing_mode}")
        if self.resource_routing_mode != "off" and self.routing_strategy != "adapter-aware":
            raise ValueError("resource_routing_mode requires routing_strategy='adapter-aware'")
        if self.replication_mode not in ("off", "conflict", "popularity", "dlora"):
            raise ValueError(f"Invalid replication_mode: {self.replication_mode}")
        if self.replication_mode != "off" and self.routing_strategy != "adapter-aware":
            raise ValueError("replication_mode requires routing_strategy='adapter-aware'")

        if not math.isfinite(self.profiled_rank_beta) or self.profiled_rank_beta < 0:
            raise ValueError(
                f"profiled_rank_beta must be non-negative, got {self.profiled_rank_beta}"
            )
        
        if self.replication_congestion_threshold <= 0:
            raise ValueError(
                "replication_congestion_threshold must be positive, "
                f"got {self.replication_congestion_threshold}"
            )
    
    def to_server_args(self) -> List[str]:
        """Convert to launch_server.py command line arguments"""
        args = [
            "--parallel-mode", "data",
            "--num-workers", str(self.num_workers),
            "--gpu-ids", self.gpu_ids,
            "--num-adapter", str(self.num_adapters),
            "--num-token", str(self.num_token),
            "--routing-strategy", self.routing_strategy,
            "--max-lora-ratio", str(self.max_lora_ratio),
            "--profiled-rank-beta", str(self.profiled_rank_beta),
        ]

        if self.routing_capacity is not None:
            args.extend(["--routing-capacity", str(self.routing_capacity)])
        
        if self.routing_strategy == "adapter-aware":
            args.extend([
                "--routing-w1", str(self.routing_w1),
                "--routing-w2", str(self.routing_w2),
                "--routing-w3", str(self.routing_w3),
            ])
        
        if self.load_metric != "rwpt":
            args.extend(["--load-metric", self.load_metric])

        if self.resource_routing_mode != "off":
            args.extend(["--resource-routing-mode", self.resource_routing_mode])

        if self.replication_mode != "off":
            args.extend(["--replication-mode", self.replication_mode])
        elif self.enable_replication:
            args.append("--enable-replication")
            args.extend(["--cooldown-sec", str(self.cooldown_sec)])
            args.extend(["--patrol-interval-sec", str(self.patrol_interval_sec)])
            args.extend(["--protection-sec", str(self.protection_sec)])
            args.extend([
                "--replication-congestion-threshold",
                str(self.replication_congestion_threshold),
            ])
        
        return args
    
    def to_benchmark_args(self) -> dict:
        """Convert to run_exp.py parameters"""
        return {
            "num_adapters": self.num_adapters,
            "alpha": self.alpha,
            "req_rate": self.req_rate,
            "duration": self.duration,
            "cv": self.cv,
            "input_range": self.input_range,
            "output_range": self.output_range,
            "workload_type": self.workload_type,
            "trace_file": self.trace_file,
            "workload_name": self.workload_name,
        }
