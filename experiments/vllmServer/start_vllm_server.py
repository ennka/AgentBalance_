# import uvicorn
# from multiprocessing import Process
# import argparse
# import sys
# import os

# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# import uuid, re, asyncio#, logging
# from fastapi import FastAPI, Request
# from vllm.engine.async_llm_engine import AsyncLLMEngine, AsyncEngineArgs
# from vllm.sampling_params import SamplingParams
# import asyncio
# import vllm
# from loguru import logger
# from transformers import AutoTokenizer
# import uvicorn
# import argparse
# model_path1="/nfs/ofs-llab-cold/model/Qwen/qwen/Qwen3-1.7B"
# model_path2='/nfs/ofs-llm-ssd/models/opensource/Qwen3-8B'
# model_path3='/nfs/ofs-llm-ssd/user/ennka/models/qwen/Qwen3-1.7B'

# def parse_args():
#     p = argparse.ArgumentParser()
#     p.add_argument("--model", default=model_path3,    # ★ 新增
#                    help="路径或 HuggingFace 名称，如 /path/to/Qwen3-1.7B")
#     p.add_argument("--host", default="0.0.0.0")
#     p.add_argument("--port", type=int, default=8801)
#     p.add_argument("--workers", type=int, default=1)  # 多进程慎用，显存翻倍
#     p.add_argument("--max_num_seqs",type=int,default=16)
#     return p.parse_args()

# def build_app(model_path: str,
#               tensor_parallel_size: int = 1,
#               gpu_mem_util: float = 0.9,
#               max_num_seqs: int = 4) -> "FastAPI":

#     # ---- 初始化 LLM 引擎 ----
#     engine_args = AsyncEngineArgs(
#         model=model_path,
#         trust_remote_code=True,
#         tensor_parallel_size=tensor_parallel_size,
#         gpu_memory_utilization=gpu_mem_util,
#         max_num_seqs=max_num_seqs,
#     )
#     tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True,local_files_only=True )
#     logger.info(f"Tokenizer: ,local_files_only=True {model_path,}")
#     engine     = AsyncLLMEngine.from_engine_args(engine_args)

#     app = FastAPI()

#     @app.post("/")
#     async def create_item(request: Request):
#         request_data = await request.json()
#         messages = request_data["messages"]
#         temperature = request_data.get("temperature", 0.7)
#         tokens = request_data.get("tokens", 1024)
#         stop_symbol = request_data.get("stop_symbol", None)
#         enable_thinking= request_data.get("enable_thinking", True)  # ★新增

#         prompt = tokenizer.apply_chat_template(
#             messages,
#             tokenize=False,
#             add_generation_prompt=True,
#             enable_thinking=enable_thinking   # 关键行
#         )
#         #prompt += "助手："
#         sampling_params = SamplingParams(
#             temperature=temperature,
#             max_tokens=tokens,
#             stop=[stop_symbol] if stop_symbol else None
#         )
    
#         logger.info("waiting for generation")
        
#         request_id = str(uuid.uuid4())
    
#         #results = []
#         #logger.info(f"async for {request_id}::: {prompt}")

#         async for req_out in engine.generate(prompt, sampling_params, request_id=request_id):
    
#             if req_out.finished:
#                 full_text = req_out.outputs[0].text
#                 completion_ids  = req_out.outputs[0].token_ids
#                 break
            
#         thinking_text, answer_text = "", full_text.strip()
    
#         m = re.search(r"<think>(.*?)</think>", full_text, flags=re.S | re.I)
#         if m:
#             thinking_text = m.group(1).strip()
#             answer_text   = full_text[m.end():].strip()     # 取闭标签后面的部分
    
#         prompt_tokens = len(tokenizer(prompt).input_ids)
#         completion_tokens = len(completion_ids)
#         #logger.info(f"Get final output: {answer_text}")
        
#         return {
#             "text":      answer_text,        # 供现有客户端直接使用
#             "thinking":  thinking_text,      # 新增：思考过程
#             "usage": {
#                 "prompt_tokens":     prompt_tokens,
#                 "completion_tokens": completion_tokens
#             }
#         }
    
#     return app


# if __name__ == '__main__':
#     args = parse_args()

#     # 延迟导入，避免未传 --model 就加载模型

#     app = build_app(model_path=args.model,max_num_seqs=args.max_num_seqs)

#     # 建议 workers=1，多个 worker 会在每个进程里各自加载一份模型
#     uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)
import os
import argparse
import re
import uuid
from typing import List, Dict

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 全局镜像加速

from fastapi import FastAPI, Request
from loguru import logger
from transformers import AutoTokenizer
from vllm.engine.async_llm_engine import AsyncLLMEngine, AsyncEngineArgs
from vllm.sampling_params import SamplingParams
import uvicorn
import logging, sys 
# --------------------------------------------------------------------------------------
# 默认模型路径（可用 --model 覆盖）
# --------------------------------------------------------------------------------------
MODEL_FALLBACK = "/nfs/ofs-llm-ssd/user/ennka/models/qwen/Qwen3-1.7B"

# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def _setup_logging():
    """
    Turn off INFO logs like 'Added request … / Aborted request …' that come from
    vllm.engine.async_llm, and mute uvicorn HTTP access lines.
    """
    logging.getLogger("vllm.engine.async_llm").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    # 让 loguru 继续输出 INFO 级别以上（可选）
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="INFO")

def parse_args():
    p = argparse.ArgumentParser(description="Launch a single vLLM HTTP service")
    p.add_argument("--model", default=MODEL_FALLBACK,
                   help="Path or HF repo name of the model")
    p.add_argument("--host", default="0.0.0.0", help="Bind host")
    p.add_argument("--port", type=int, default=8801, help="Bind port")
    p.add_argument("--workers", type=int, default=1,
                   help="*vLLM loads one copy per worker*, keep this 1 unless足够显存")
    p.add_argument("--tensor-parallel-size", type=int, default=1,
                   help="Tensor‑parallel degree, must match number of visible GPUs")
    p.add_argument("--gpu-mem-util", type=float, default=0.90,
                   help="Fraction of each GPU memory vLLM can occupy")
    p.add_argument("--max-num-seqs", type=int, default=16,
                   help="Max concurrent sequences in vLLM engine queue")
    return p.parse_args()

# --------------------------------------------------------------------------------------
# FastAPI factory
# --------------------------------------------------------------------------------------

def build_app(model_path: str,
              tensor_parallel_size: int = 1,
              gpu_mem_util: float = 0.9,
              max_num_seqs: int = 16) -> FastAPI:
    """Create FastAPI app backed by an AsyncLLMEngine."""

    # ---- Init vLLM engine ----
    engine_args = AsyncEngineArgs(
        model=model_path,
        trust_remote_code=True,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_mem_util,
        max_num_seqs=max_num_seqs,
        # disable_log_stats=False,  
        # log_interval=30
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    logger.info(f"Tokenizer loaded from {model_path}")

    engine = AsyncLLMEngine.from_engine_args(engine_args)

    app = FastAPI()

    # ------------------ REST endpoint ------------------
    @app.post("/")
    async def create_item(request: Request):
        req: Dict = await request.json()
        messages: List[Dict] = req["messages"]
        temperature: float = req.get("temperature", 0.7)
        tokens: int = req.get("tokens", 1024)
        stop_symbol = req.get("stop_symbol")
        enable_thinking: bool = req.get("enable_thinking", True)
        thinking_budget: int | None = req.get("thinking_budget")

        # assemble prompt
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=tokens,
            stop=[stop_symbol] if stop_symbol else None,
            # thinking_budget 暂未被 vLLM 使用，留作将来扩展
        )

        request_id = str(uuid.uuid4())
        full_text = ""
        completion_ids: List[int] = []

        async for out in engine.generate(prompt, sampling_params, request_id=request_id):#疑似存在问题。
            if out.finished:
                full_text = out.outputs[0].text
                completion_ids = out.outputs[0].token_ids
                break

        # ------- Extract <think> block -------
        thinking_text = ""
        answer_text = full_text.strip()
        m = re.search(r"<think>(.*?)</think>", full_text, flags=re.S | re.I)
        if m:
            thinking_text = m.group(1).strip()
            answer_text = full_text[m.end():].strip()

        prompt_tokens = len(tokenizer(prompt).input_ids)
        completion_tokens = len(completion_ids)

        return {
            "text": answer_text,
            "thinking": thinking_text,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        }

    return app

# --------------------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------------------

if __name__ == "__main__":
    _setup_logging()
    args = parse_args()

    logger.info(
        f"Starting vLLM server @ {args.host}:{args.port} | model={args.model} | "
        f"tp={args.tensor_parallel_size} | gpu_mem={args.gpu_mem_util} | "
        f"max_seqs={args.max_num_seqs}"
    )

    app = build_app(
        model_path=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_mem_util=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs,
    )

    # *每* worker 都会各自初始化一份模型！除非显存充足，否则保持 workers=1。
    uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)
