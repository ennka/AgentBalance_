from copy import deepcopy
#from llm_info import get_pools_and_info
from AgentBalance.llm.llm_info  import get_pools_and_info
default_profile= {
        'Name': 'Qwen2.5-72B-Instruct',
        'Model_name': 'Qwen/Qwen2.5-72B-Instruct-Turbo',
        'Description': 'The Qwen2.5-72B-Instruct multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 72 billion dense parameters.\n\
        The model costs ¥0.3 per million input tokens and ¥1.2 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen2.5-72B-Instruct achieves an accuracy of 36.20.\n\
        In Math Benchmark GSM8K, Qwen2.5-72B-Instruct achieves an accuracy of 91.50.\n\
        In Coding Benchmark MBPP, Qwen2.5-72B-Instruct achieves an accuracy of 76.00.',
        'token_cost': (1.2, 1.2),
        'API_type': 'together',
        'enable_thinking': False,
        'cost_description':'None',
        'type_description':'None'
    }

sevenB_profile=    {
        'Name': 'Qwen2.5-7B-Instruct',
        'Model_name': 'Qwen/Qwen2.5-7B-Instruct-Turbo',
        'Description': 'The Qwen2.5-7B-Instruct multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 7 billion dense parameters.\n\
        The model costs ¥0.075 per million input tokens and ¥0.3 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen2.5-7B-Instruct achieves an accuracy of 26.34.\n\
        In Math Benchmark GSM8K, Qwen2.5-7B-Instruct achieves an accuracy of 85.36.\n\
        In Coding Benchmark MBPP, Qwen2.5-7B-Instruct achieves an accuracy of 63.40.',
        'token_cost': (0.3, 0.3),
        'API_type': 'together',
        'enable_thinking': False,
        'cost_description':'None',
        'type_description':'None'
    }

llm_profile= [
    {
        'Name': 'Qwen3-235B-A22B-thinking',
        'Model_name': 'Qwen/Qwen3-235B-A22B',
        'Description': 'The Qwen3-235B-A22B multilingual large language model (LLM) is a pretrained and instruction tuned generative model based on a 235B MoE architecture with 22B active parameters per forward pass.\n\
        This version enables deep thinking mode, allowing the model to engage in more deliberate internal reasoning steps during inference.\n\
        Deep thinking typically results in longer outputs, which significantly increase both token usage cost and response latency.\n\
        The model costs ¥2.5 per million input tokens and ¥10 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-235B-A22B-thinking achieves an accuracy of 49.06.\n\
        In Math Benchmark GSM8K, it achieves 98.39.\n\
        In Coding Benchmark MBPP, it achieves 85.40.',
        'token_cost': (2.5, 10),
        'API_type': 'sf',
        'enable_thinking': True
    },
    {
        'Name': 'Qwen3-235B-A22B',
        'Model_name': 'Qwen/Qwen3-235B-A22B',
        'Description': 'The Qwen3-235B-A22B multilingual large language model (LLM) is a pretrained and instruction tuned generative model based on a 235B MoE architecture with 22B active parameters per forward pass..\n\
        The model costs ¥2.5 per million input tokens and ¥10 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-235B-A22B achieves an accuracy of 44.06.\n\
        In Math Benchmark GSM8K, Qwen3-235B-A22B achieves an accuracy of 94.39.\n\
        In Coding Benchmark MBPP, Qwen3-235B-A22B achieves an accuracy of 81.40.',
        'token_cost': (2.5, 10),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen3-32B',
        'Model_name': 'Qwen/Qwen3-32B',
        'Description': 'The Qwen3-32B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 32 billion parameters.\n\
        The model costs ¥1.0 per million input tokens and ¥4 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-32B achieves an accuracy of 39.78.\n\
        In Math Benchmark GSM8K, Qwen3-32B achieves an accuracy of 93.40.\n\
        In Coding Benchmark MBPP, Qwen3-32B achieves an accuracy of 78.20.',
        'token_cost': (1.0, 4),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen3-14B',
        'Model_name': 'Qwen/Qwen3-14B',
        'Description': 'The Qwen3-14B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 14 billion parameters.\n\
        The model costs ¥0.5 per million input tokens and ¥2 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-14B achieves an accuracy of 34.27.\n\
        In Math Benchmark GSM8K, Qwen3-14B achieves an accuracy of 92.49.\n\
        In Coding Benchmark MBPP, Qwen3-14B achieves an accuracy of 73.40.',
        'token_cost': (0.5, 2),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen3-8B',
        'Model_name': 'Qwen/Qwen3-8B',
        'Description': 'The Qwen3-8B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 8 billion parameters.\n\
        The model costs ¥0.25 per million input tokens and ¥1 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-8B achieves an accuracy of 31.64.\n\
        In Math Benchmark GSM8K, Qwen3-8B achieves an accuracy of 89.84.\n\
        In Coding Benchmark MBPP, Qwen3-8B achieves an accuracy of 69.80.',
        'token_cost': (0.25, 1),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen2.5-72B-Instruct',
        'Model_name': 'Qwen/Qwen2.5-72B-Instruct',
        'Description': 'The Qwen2.5-72B-Instruct multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 72 billion dense parameters.\n\
        The model costs ¥0.3 per million input tokens and ¥1.2 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen2.5-72B-Instruct achieves an accuracy of 36.20.\n\
        In Math Benchmark GSM8K, Qwen2.5-72B-Instruct achieves an accuracy of 91.50.\n\
        In Coding Benchmark MBPP, Qwen2.5-72B-Instruct achieves an accuracy of 76.00.',
        'token_cost': (1.2, 1.2),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen2.5-7B-Instruct',
        'Model_name': 'Qwen/Qwen2.5-7B-Instruct',
        'Description': 'The Qwen2.5-7B-Instruct multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 7 billion dense parameters.\n\
        The model costs ¥0.075 per million input tokens and ¥0.3 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen2.5-7B-Instruct achieves an accuracy of 26.34.\n\
        In Math Benchmark GSM8K, Qwen2.5-7B-Instruct achieves an accuracy of 85.36.\n\
        In Coding Benchmark MBPP, Qwen2.5-7B-Instruct achieves an accuracy of 63.40.',
        'token_cost': (0.3, 0.3),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen2.5-72B-Instruct',
        'Model_name': 'Qwen/Qwen2.5-72B-Instruct-Turbo',
        'Description': 'The Qwen2.5-72B-Instruct multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 72 billion dense parameters.\n\
        The model costs ¥0.3 per million input tokens and ¥1.2 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen2.5-72B-Instruct achieves an accuracy of 36.20.\n\
        In Math Benchmark GSM8K, Qwen2.5-72B-Instruct achieves an accuracy of 91.50.\n\
        In Coding Benchmark MBPP, Qwen2.5-72B-Instruct achieves an accuracy of 76.00.',
        'token_cost': (1.2, 1.2),
        'API_type': 'together',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen2.5-7B-Instruct',
        'Model_name': 'Qwen/Qwen2.5-7B-Instruct-Turbo',
        'Description': 'The Qwen2.5-7B-Instruct multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 7 billion dense parameters.\n\
        The model costs ¥0.075 per million input tokens and ¥0.3 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen2.5-7B-Instruct achieves an accuracy of 26.34.\n\
        In Math Benchmark GSM8K, Qwen2.5-7B-Instruct achieves an accuracy of 85.36.\n\
        In Coding Benchmark MBPP, Qwen2.5-7B-Instruct achieves an accuracy of 63.40.',
        'token_cost': (0.3, 0.3),
        'API_type': 'together',
        'enable_thinking': False
    }
    
]

# Qwen/Qwen2.5-72B-Instruct-Turbo


llm_profile_total = [
    {
        'Name': 'Qwen3-235B-A22B',
        'Model_name': 'Qwen/Qwen3-235B-A22B',
        'Description': 'The Qwen3-235B-A22B multilingual large language model (LLM) is a pretrained and instruction tuned generative model based on a 235B MoE architecture with 22B active parameters per forward pass..\n\
        The model costs ¥2.5 per million input tokens and ¥10 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-235B-A22B achieves an accuracy of 44.06.\n\
        In Math Benchmark GSM8K, Qwen3-235B-A22B achieves an accuracy of 94.39.\n\
        In Coding Benchmark MBPP, Qwen3-235B-A22B achieves an accuracy of 81.40.',
        'token_cost': (2.5, 10),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen3-32B',
        'Model_name': 'Qwen/Qwen3-32B',
        'Description': 'The Qwen3-32B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 32 billion parameters.\n\
        The model costs ¥1.0 per million input tokens and ¥4 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-32B achieves an accuracy of 39.78.\n\
        In Math Benchmark GSM8K, Qwen3-32B achieves an accuracy of 93.40.\n\
        In Coding Benchmark MBPP, Qwen3-32B achieves an accuracy of 78.20.',
        'token_cost': (1.0, 4),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen3-14B',
        'Model_name': 'Qwen/Qwen3-14B',
        'Description': 'The Qwen3-14B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 14 billion parameters.\n\
        The model costs ¥0.5 per million input tokens and ¥2 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-14B achieves an accuracy of 34.27.\n\
        In Math Benchmark GSM8K, Qwen3-14B achieves an accuracy of 92.49.\n\
        In Coding Benchmark MBPP, Qwen3-14B achieves an accuracy of 73.40.',
        'token_cost': (0.5, 2),
        'API_type': 'sf',
        'enable_thinking': False
    },
    {
        'Name': 'Qwen3-8B',
        'Model_name': 'Qwen/Qwen3-8B',
        'Description': 'The Qwen3-8B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 8 billion parameters.\n\
        The model costs ¥0.25 per million input tokens and ¥1 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-8B achieves an accuracy of 31.64.\n\
        In Math Benchmark GSM8K, Qwen3-8B achieves an accuracy of 89.84.\n\
        In Coding Benchmark MBPP, Qwen3-8B achieves an accuracy of 69.80.',
        'token_cost': (0.25, 1),
        'API_type': 'sf',
        'enable_thinking': False
    },
]

week_p=[
    {
        'Name': 'Qwen3-14B',
        'Model_name': 'Qwen/Qwen3-14B',
        'Description': 'The Qwen3-14B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 14 billion parameters.\n\
        The model costs ¥0.5 per million input tokens and ¥2 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-14B achieves an accuracy of 34.27.\n\
        In Math Benchmark GSM8K, Qwen3-14B achieves an accuracy of 92.49.\n\
        In Coding Benchmark MBPP, Qwen3-14B achieves an accuracy of 73.40.',
        'token_cost': (0.5, 2),
        'API_type': 'sf',
        'enable_thinking': False
    },
            {
        'Name': 'Qwen3-32B',
        'Model_name': 'Qwen/Qwen3-32B',
        'Description': 'The Qwen3-32B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 32 billion parameters.\n\
        The model costs ¥1.0 per million input tokens and ¥4 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-32B achieves an accuracy of 39.78.\n\
        In Math Benchmark GSM8K, Qwen3-32B achieves an accuracy of 93.40.\n\
        In Coding Benchmark MBPP, Qwen3-32B achieves an accuracy of 78.20.',
        'token_cost': (1.0, 4),
        'API_type': 'sf',
        'enable_thinking': False
    }    
]

def process_simple(llm_profiles=None):
    for base in llm_profiles:
        if not 'type_description' in base:
            if base['enable_thinking']:
                base['type_description'] = (
                    "Deep thinking mode that enables more deliberate internal reasoning steps during inference. "
                    "This mode typically results in longer token usage, significantly increasing both token usage cost and large response latency. "
                )
            else:
                base['type_description'] = (
                    "Standard inference mode with balanced performance, latency, and cost. "
                    "No capability of deep reasoning, but fast in response generation and low cost and latency "
                )
                
        if not 'cost_description' in base:
            #print(base['Name'])
            input_cost, output_cost = base['token_cost']
            base['cost_description'] = (
                f"This model has an API cost of : ¥{input_cost} per million input tokens, ¥{output_cost} per million output tokens. "
            )
    return llm_profiles
                
            



def process_profile(llm_profiles=llm_profile_total):
    profile_with_thinking_model = []

    for base in llm_profiles:
        # Keep original (non-thinking) profile and add new fields
        base_copy = deepcopy(base)
        
        # Add type_description
        base_copy['type_description'] = (
            "Standard inference mode with balanced performance, latency, and cost. "
            "No capability of deep reasoning, but fast in response generation and low cost and latency "
        )
        
        # Add cost_description
        input_cost, output_cost = base_copy['token_cost']
        base_copy['cost_description'] = (
            f"This model has an per-token price of : {input_cost} CNY per million input tokens, {output_cost} CNY per million output tokens. "
        )
        
        
        profile_with_thinking_model.append(base_copy)

        # Construct thinking profile
        thinking = deepcopy(base)
        thinking['enable_thinking'] = True

        # Add type_description
        thinking['type_description'] = (
            "Deep thinking mode that enables more deliberate internal reasoning steps during inference. "
            "This mode typically results in longer token usage, significantly increasing both token usage cost and large response latency. "
        )
        
        # Add cost_description
        input_cost, output_cost = thinking['token_cost']
        thinking['cost_description'] = (
            f"This model has an API cost of : ¥{input_cost} per million input tokens, ¥{output_cost} per million output tokens. "
        )

        profile_with_thinking_model.append(thinking)

    return profile_with_thinking_model


vllm_profiles=[
    {
        'Name': 'Qwen3-8B',
        'Model_name': 'Qwen/Qwen3-8B',
        'Description': 'The Qwen3-8B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 8 billion parameters.\n\
        The model costs ¥0.25 per million input tokens and ¥1 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-8B achieves an accuracy of 31.64.\n\
        In Math Benchmark GSM8K, Qwen3-8B achieves an accuracy of 89.84.\n\
        In Coding Benchmark MBPP, Qwen3-8B achieves an accuracy of 69.80.',
        'token_cost': (0.25, 1),
        'API_type': 'vllm',
        'enable_thinking': False,
        'access_url':"http://localhost:8802"
    },
    {
        'Name': 'Qwen3-1.7B',
        'Model_name': '/nfs/ofs-llm-ssd/user/ennka/models/qwen/Qwen3-1.7B',
        'Description': 'The Qwen3-1.7B multilingual large language model (LLM) is a pretrained and instruction tuned generative model with 1.7 billion parameters.\n\
        The model costs ¥0.1 per million input tokens and ¥0.4 per million output tokens.\n\
        In General Benchmark SuperGPQA, Qwen3-1.7B achieves an accuracy of 20.92.\n\
        In Math Benchmark GSM8K, Qwen3-1.7B achieves an accuracy of 75.44.\n\
        In Coding Benchmark MBPP, Qwen3-1.7B achieves an accuracy of 55.40.',
        'token_cost': (0.1, 0.4),
        'API_type': 'vllm',
        'enable_thinking': False,
        'access_url':"http://localhost:8801"
    }]


Deepseek_profiles=[
    {
        'Name': 'DeepSeek-V3',
        'Model_name': 'deepseek-ai/DeepSeek-V3',
        'Description': 'The DeepSeek-V3 multilingual large language model (LLM) is a pretrained and instruction tuned generative model based on a 80B MoE architecture with 37B active parameters per forward pass.',
        'token_cost': (1, 4),
        'API_type': 'sf',
        'enable_thinking': False,
    },
    {
        'Name': 'DeepSeek-R1',
        'Model_name': 'deepseek-ai/DeepSeek-R1',
        'Description': 'The DeepSeek-R1 multilingual large language model (LLM) is a pretrained and instruction tuned generative model based on a 80B MoE architecture with 37B active parameters per forward pass.',
        'token_cost': (2, 8),
        'API_type': 'sf',
        'enable_thinking': True,
    },
    {
        'Name': 'Qwen3-80B',
        'Model_name': 'Qwen/Qwen3-Next-80B-A3B-Instruct',
        'Description': 'The Qwen3-Next-80B-A3B multilingual large language model (LLM) is a pretrained and instruction tuned generative model based on a 80B MoE architecture with 3B active parameters per forward pass.',
        'token_cost': (1, 4),
        'API_type': 'sf',
        'enable_thinking': False,
    }
]

import re, copy
profile_with_thinking_model=copy.deepcopy(process_profile() +[default_profile,sevenB_profile] + process_profile(vllm_profiles))

weak_profile=copy.deepcopy(process_profile(vllm_profiles) + process_profile(week_p))

full_profile=process_simple(copy.deepcopy(profile_with_thinking_model+Deepseek_profiles))


from typing import List, Dict, Tuple
import numbers, numpy as np

def _strip_old_bench(desc: str) -> str:
    lines = desc.splitlines()
    keep  = [ln for ln in lines if not re.search(r'Benchmark', ln, re.I)]
    keep  = [ln for ln in keep if not re.search(r'The model costs', ln, re.I)]
    return "\n".join(keep).rstrip()

def _fmt_metric(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    if isinstance(v, numbers.Integral):
        return str(int(v))
    if isinstance(v, numbers.Real):
        return f"{v:.2f}"
    return str(v)

def _compose_bench_text(task_type: str, metrics: dict) -> str:
    parts = [f"{k} {_fmt_metric(v)}" for k, v in metrics.items()]
    return "Its benchmark result of " + task_type + " is : " + " ; ".join(parts) +'.'

def get_info_profiles(task_type: str, profile_id=1, profile=profile_with_thinking_model) -> List[Dict]:

    # profile=profile_with_thinking_model
    if profile_id==2:
        profile = full_profile
    if profile_id==3:
        profile = weak_profile

    pools, LLM_info = get_pools_and_info(task_type=task_type,LLM_profile=profile)


    info_lookup: Dict[Tuple[str, bool], Dict] = {
        (d["model"], d["enable_thinking"]): d for d in LLM_info
    }

    new_profiles = []
    for p in profile:
        q = copy.deepcopy(p)

        base_name = q["Name"].replace("-thinking", "")
        thinking  = q.get("enable_thinking", False)
        key = (base_name, thinking)

        info = info_lookup.get(key)
        if info:
            # Strip old benchmark lines
            q["Description"] = _strip_old_bench(q["Description"])

            # Compose new benchmark text
            metrics = info.get(task_type, {})
            bench_text = _compose_bench_text(task_type, metrics)
            q["Description"] += "\n\n" + bench_text

            # Sync token_cost
            q["token_cost"] = info["token_cost"]

        new_profiles.append(q)
        
    return pools,new_profiles


from collections import OrderedDict
from copy import deepcopy
from typing import Dict, List, Tuple

def replace_with_profiles(
    pools: "OrderedDict[int, List[Tuple[str, bool]]]",
    profiles: List[Dict],
    *,
    copy_profile: bool = True,
    ) -> "OrderedDict[int, List[Dict]]":


    key2profile = {
        (p["Name"], p["enable_thinking"]): p
        for p in profiles
    }

    new_pools: "OrderedDict[int, List[Dict]]" = OrderedDict()
    for pool_id, items in pools.items():
        new_items = []
        for name, thinking in items:
            key = (name, thinking)
            if key not in key2profile:
                raise KeyError(f"profile not found: {key}")
            prof = key2profile[key]
            new_items.append(deepcopy(prof) if copy_profile else prof)
        new_pools[pool_id] = new_items

    return new_pools




if __name__=='__main__':
    for idx, profile in enumerate(profile_with_thinking_model):
        print(f"==={idx}===={profile['Name']}===Thinking-{profile['enable_thinking']}==")
        
    pools,profile2=get_info_profiles("AgentCoding",profile_id=1)
    print(pools)

    for idx, profile in enumerate(profile2):
        print(f"==={idx}===={profile['Name']}===Thinking-{profile['enable_thinking']}==")
    
    