# multi_vllm_manager.py
# 改进后的 vLLM 启动与测试模块，支持多模型、多GPU启动和服务分离

import subprocess
import time
import threading
import os
import signal
from typing import List, Tuple

DEFAULT_STARTUP_TIMEOUT = 900  # 最长等待 15 分钟
CHECK_INTERVAL = 5  # 轮询间隔秒数

import subprocess, os, time, threading, signal
from typing import List, Union, Tuple   # ← 加上 Union
from loguru import logger
class VLLMService:
    def __init__(
        self,
        model_path: str,
        port: int,
        gpu_ids: Union[int, List[int], Tuple[int, ...]],
        max_num_seqs: int = 16, log_stats: bool = True, log_interval: int = 20
    ):
        self.model_path = model_path
        self.port = port
        # 把参数原样存下来
        self.gpu_ids = gpu_ids if isinstance(gpu_ids, (list, tuple)) else [gpu_ids]
        self.cuda_visible = ",".join(map(str, self.gpu_ids))
        self.tp_size = len(self.gpu_ids)     # tensor parallel size == GPU 张数
        self.max_num_seqs = max_num_seqs
        self.proc = None
        self.log_stats = log_stats
        self.log_interval = log_interval

    def _log_stream(self, pipe):
        for line in iter(pipe.readline, ''):
            print(f"[vLLM:{self.port}] {line.rstrip()}")
    
    # def _log_stream(self, pipe):
    #     skip = ("Added request", "Aborted request")
    #     for line in iter(pipe.readline, ''):
    #         if any(s in line for s in skip):
    #             continue                    # 丢掉噪声
    #         print(f"[vLLM:{self.port}] {line.rstrip()}")

    def start(self):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible
        env["TOKENIZERS_PARALLELISM"] = "false"  # 禁止句柄级多线程分词
        
        import psutil
        num_physical_cores = psutil.cpu_count(logical=False)
        num_threads = max(2, min(8, num_physical_cores // 8))  # 64核→8；32核→4
        env["OMP_NUM_THREADS"] = str(num_threads)
        env["MKL_NUM_THREADS"] = str(num_threads)
        env["OPENBLAS_NUM_THREADS"] = str(num_threads)
        env["CUBLASLT_HEURISTIC_MODE"] = "0" 
        #env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:default"
        
        
        cmd = [
            "nice", "-n", "10",  
            "python", "vllmServer/start_vllm_server.py",
            "--model", self.model_path,
            "--port",  str(self.port),
            "--tensor-parallel-size", str(self.tp_size),
            "--max-num-seqs", str(self.max_num_seqs),
        ]
        
        logger.info(f"[Launcher] start vLLM@{self.port} on GPU {self.cuda_visible} "
              f"(tp={self.tp_size}) ← {self.model_path}")
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env
        )
        threading.Thread(target=self._log_stream,
                         args=(self.proc.stdout,), daemon=True).start()

    def wait_ready(self, timeout: int = DEFAULT_STARTUP_TIMEOUT) -> bool:
        import requests
        url = f"http://localhost:{self.port}/"
        payload = {
            "messages": [{"role": "user", "content": "ping"}],
            "enable_thinking": False,
            "tokens": 1
        }

        start_time = time.time()
        while True:
            elapsed = time.time() - start_time
            if elapsed > timeout:
                logger.info(f"[Launcher] vLLM@{self.port} 等待超时（{timeout}s）仍未就绪")
                return False
            try:
                r = requests.post(url, json=payload, timeout=5)
                if r.status_code in (200, 422):
                    logger.info(f"[Launcher] vLLM@{self.port} 服务已就绪（{elapsed:.1f}s）")
                    return True
            except Exception:
                pass
            logger.info(f"[Launcher] vLLM@{self.port} 等待服务就绪中… ({int(elapsed)}s)")
            time.sleep(CHECK_INTERVAL)

    def stop(self):
        if self.proc is None:
            return
        print(f"[Launcher] 正在关闭 vLLM@{self.port} 服务…")
        self.proc.send_signal(signal.SIGINT)
        try:
            self.proc.wait(timeout=30)
            print(f"[Launcher] vLLM@{self.port} 已关闭，退出码: {self.proc.returncode}")
        except subprocess.TimeoutExpired:
            print(f"[Launcher] vLLM@{self.port} 强制终止中…")
            self.proc.kill()


def start_multiple_vllm_services(configs: List[Tuple[str, int, int]]) -> List[VLLMService]:
    services = []
    for model_path, port, gpu_id in configs:
        service = VLLMService(model_path, port, gpu_id)
        service.start()
        services.append(service)

    for service in services:
        ready = service.wait_ready()
        if not ready:
            raise RuntimeError(f"vLLM 服务 @ port {service.port} 未能在预期时间内启动")

    return services


def stop_all_services(services: List[VLLMService]):
    for s in services:
        s.stop()


def run_test_script():
    print("[Launcher] 运行 test_vllm.py 以测试所有服务…")
    return subprocess.call(["python", "test_vllm.py"])

def start_vllm_backbone(kernel=2):
    if kernel==2:
        configs = [
            ("/nfs/ofs-llm-ssd/user/ennka/models/qwen/Qwen3-1.7B", 8801, 2),
            ("/nfs/ofs-llm-ssd/models/opensource/Qwen3-8B", 8802, 3),
        ]
    elif kernel==1 :
        configs = [
            ("/nfs/ofs-llm-ssd/user/ennka/models/qwen/Qwen3-1.7B", 8801, 1),
        ]
    else:
        configs = [
            ("/nfs/ofs-llm-ssd/user/ennka/models/qwen/Qwen3-1.7B", 8801, 5),
            ("/nfs/ofs-llm-ssd/models/opensource/Qwen3-8B", 8802, [6,7]),
        ]
    logger.info('Launching vllm servers',configs)
    services = start_multiple_vllm_services(configs)
    return services


def stop_vllm_backbone(services):
    stop_all_services(services)
    print("ALL service stop")
    return
    



if __name__ == "__main__":
    configs = [
        ("/nfs/ofs-llm-ssd/user/ennka/models/qwen/Qwen3-1.7B", 8801, 0),
        ("/nfs/ofs-llm-ssd/models/opensource/Qwen3-8B", 8802, 1)
    ]
    services = start_multiple_vllm_services(configs)
    try:
        run_test_script()
        #input("[Launcher] 测试完毕，按回车关闭所有服务…")
    finally:
        stop_all_services(services)

