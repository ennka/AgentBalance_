
import os, torch

# （1）控制 PyTorch 内核线程
torch.set_num_threads(1)            # intra-op
torch.set_num_interop_threads(1)    # inter-op，可选

# （2）控制底层 BLAS / OpenMP
os.environ["OMP_NUM_THREADS"]   = "1"
os.environ["MKL_NUM_THREADS"]   = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
#torch.cuda.memory._record_memory_history(enabled=True)
import sys
import os
import argparse
import yaml
import json
import time
import asyncio
from pathlib import Path
import torch
import torch.nn.functional as F
import copy
from typing import List,Union,Literal
import random
import math



os.chdir("..")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import torch
from loguru import logger

def set_seed(seed: int):
    random.seed(seed)  # 设置Python的随机数种子
    np.random.seed(seed)  # 设置numpy的随机数种子
    torch.manual_seed(seed)  # 设置PyTorch的CPU随机数种子
    torch.cuda.manual_seed(seed)  # 设置PyTorch的GPU随机数种子
    torch.cuda.manual_seed_all(seed)  # 如果有多个GPU，设置所有GPU的随机数种子
    torch.backends.cudnn.deterministic = True  # 确保CUDA运行的确定性（牺牲性能）
    torch.backends.cudnn.benchmark = False  # 禁用自动优化算法选择（为了结果一致性）
set_seed(42)

from AgentBalance.graph.abgraph import ABGraph
from AgentBalance.tools.reader.readers import JSONLReader
from AgentBalance.tools.coding.python_executor import PyExecutor
from AgentBalance.utils.globals import Time
from AgentBalance.utils.const import AgentBalance_ROOT
from AgentBalance.utils.globals import Cost, PromptTokens, CompletionTokens
from AgentBalance.utils.utils import nuclear_norm,frobenius_norm
#from AgentBalance.llm.backbone_LLM import get_llm_with_index
from ABmanager.agentbalance import *
from ABmanager.tools import get_threshold_value,get_next_k_items,default_upper_bound,default_lower_bound,get_TVs,clear_cost,process_items
from AgentBalance.llm.backbone_LLM import set_sf_token

def load_result(result_file):
    if not result_file.exists():
        with open(result_file, 'w',encoding='utf-8') as file:
            json.dump([], file)

    with open(result_file, 'r',encoding='utf-8') as file:
        data = json.load(file)
    return data

def process_dataset(data_list):
    item_list=[True, False, True, True, False, True, True, True, True, True, True, True, True, True, True, False, False, False, True, True]
    new_list = [data for data, keep in zip(data_list, item_list) if not keep]
    return new_list

def dataloader(data_list, batch_size, i_batch):
    return data_list[i_batch*batch_size:i_batch*batch_size + batch_size]

def load_config(config_path):
    with open(config_path, 'r',encoding='utf-8') as file:
        return yaml.safe_load(file)
    
def parse_args():
    parser = argparse.ArgumentParser(description="AgentPrune Experiments on HumanEval")
    parser.add_argument("--dataset_json", type=str, default="datasets/humaneval/humaneval-py.jsonl")
    parser.add_argument("--result_file", type=str, default=None)
    #parser.add_argument("--llm_name", type=str, default="gpt-4-1106-preview")#Qwen/Qwen2.5-72B-Instruct-Turbo
    parser.add_argument("--llm_name", type=str, default="Qwen/Qwen2.5-7B-Instruct-Turbo")
    parser.add_argument('--mode', type=str, default='FullConnected',
                        choices=['DirectAnswer', 'FullConnected', 'Random', 'Chain','Debate','Layered','Star'],
                        help="Mode of operation. Default is 'FullConnected'.")
    parser.add_argument('--lr', type=float, default=0.1,help="learning rate")
    parser.add_argument('--delta', type=float, default=0.1, help="noise level")
    parser.add_argument('--batch_size', type=int, default=5,help="batch size")
    #parser.add_argument('--imp_per_iterations', type=int, default=5,help="Prune every few iterations. Default 5.")
    parser.add_argument('--num_rounds',type=int,default=1,help="Number of optimization/inference rounds for one query") #Temporal
    parser.add_argument('--pruning_rate_t', type=float, default=0.3,help="The Rate of Pruning. Default 0.05.")
    parser.add_argument('--pruning_rate_v', type=float, default=0.3,help="The Rate of Pruning in vertex.")
    parser.add_argument('--train_iter', type=int, default=5, help="The number of training iterations.")
    parser.add_argument('--train_item', type=int, default=20, help="The number of training item.")
    parser.add_argument('--eval_item', type=int, default=-1,help="the iteration that starts eval.")
    parser.add_argument('--domain', type=str, default="humaneval",help="Domain (the same as dataset name), default 'humaneval'")
    parser.add_argument('--agent_names', nargs='+', type=str, default=['CodeWriting'],
                        help='Specify agent names as a list of strings')
    parser.add_argument('--agent_nums', nargs='+', type=int, default=[5],
                        help='Specify the number of agents for each name in agent_names')
    parser.add_argument('--decision_method', type=str, default='FinalWriteCode',
                        help='The decison method of the agentprune')
    parser.add_argument('--total_budget', type=float, default=0.6,help="the total budget of the Multi-agent system")
    parser.add_argument('--auto',  default=False,
                        help="Using auto-threshold mode")
    parser.add_argument('--train_auto_epoch', type=int, default=20, help="The number of training iterations.")
    parser.add_argument('--train_threshold_epoch', type=int, default=20, help="The number of training iterations.")
    parser.add_argument('--max_tries', type=int, default=2,
                        help="Max tries in get threshold item. Default 5.")
    parser.add_argument('--optimized_spatial', action='store_false', help='Enable optimized spatial')
    parser.add_argument('--optimized_temporal', action='store_false', help='Enable optimized temporal')
    parser.add_argument('--optimized_agents', action='store_false', help='Enable optimized agents')
    parser.add_argument('--file_suffix', type=str, default="_f_",
                        help="file name for save model & logits")
    parser.add_argument('--testing_index', type=int, default=0,
                        help="use for ablation study and test new methods")
    parser.add_argument('--train_seed', type=int, default=42,
                        help="random_seed in training")
    parser.add_argument('--sftoken',type=str, default=None)
    parser.add_argument("--hparams",
        type=json.loads,                  # 把命令行里的 JSON 字符串 → Python 对象
        default=[0.2, 10, 5e-3, 1, 0.3, 0] ,         #   不用再写成 JSON 字符串
    )

    #parser.add_argument('--switch_llm',type=int, default=0,help="0:do not switch. 1: switch before traning. 2:switch after training")
    
    args = parser.parse_args()
    result_path = AgentBalance_ROOT / "result"
    os.makedirs(result_path, exist_ok=True)
    if len(args.agent_names) != len(args.agent_nums):
        parser.error("The number of agent names must match the number of agent counts.")

    return args

async def main():
    args = parse_args()
    result_file = None
    dataset = JSONLReader.parse_file(args.dataset_json)
    humaneval_split=20
    train_dataset=dataset[:humaneval_split]
    
    dataset_train=train_dataset[:args.train_item]
    if args.eval_item==-1:
        test_dataset=dataset[humaneval_split:]
        args.eval_item=len(test_dataset)
    else:
        test_dataset=dataset[humaneval_split:humaneval_split+args.eval_item]
    
    current_time = Time.instance().value or time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    Time.instance().value = current_time
    result_dir = Path(f"{AgentBalance_ROOT}/result/eval")
    result_dir.mkdir(parents=True, exist_ok=True)
    llm_path_name= args.llm_name.replace("/", "-")
    result_file = result_dir / f"{llm_path_name}_{current_time}.json"
    agent_names = [name for name,num in zip(args.agent_names,args.agent_nums) for _ in range(num)]
    decision_method = args.decision_method
    kwargs = get_kwargs(args.mode,len(agent_names))    

    
    graph = ABGraph(domain="humaneval",
                  llm_name=args.llm_name,
                  agent_names=agent_names,
                  decision_method=decision_method,
                  optimized_spatial=args.optimized_spatial,
                  optimized_temporal=args.optimized_temporal,
                  optimized_agent=args.optimized_agents,
                  dataset_name='humaneval',
                  **kwargs)
    
    spatial_matrix_fixed = torch.tensor(kwargs["fixed_spatial_masks"],dtype=torch.float32).reshape((len(agent_names),len(agent_names)))
    temporal_matrix_fixed = torch.tensor(kwargs["fixed_temporal_masks"],dtype=torch.float32).reshape((len(agent_names),len(agent_names)))

    ab=agentBalance(spatial_matrix_fixed=spatial_matrix_fixed,temporal_matrix_fixed=temporal_matrix_fixed,args=args,graph=graph)
    reload_model=False#True
    inference_cost,acc, avg_time=0,0,0
    # 1/0
    if args.optimized_spatial or args.optimized_temporal or args.optimized_agents:
        #pass
        set_seed(args.train_seed)
        set_sf_token(args.sftoken)
        await train_humaneval(args,dataset_train,ab,reload_logits=False)
        set_seed(args.train_seed)
        print("Train finish")
    inference_cost,acc, avg_time = await eval_humaneval(args,test_dataset,ab)
    import ctypes
    logger.info('Clear torch cuda kernel cache')
    pool_list=ab.get_pool_lists()
    print(pool_list)
    print(f"FINISH ({acc}, {inference_cost}, {avg_time})", flush=True)
    ctypes.CDLL('libc.so.6').exit(0)  
    
async def train_humaneval(args,dataset,ab,reload_logits=False):
    #dataset=process_dataset(dataset)
    if reload_logits:
        print('Reload_logits in train_mmlu')
        ab.load_logits()
        if not args.auto:
            ab.finish_training(save_logits=False) #Prune agents/topology & stop optimization
        else:
            ab.stop_optimization()
        return
    num_batches = math.ceil(len(dataset) / args.batch_size)

    train_solved, train_executed = 0, 0
    for i_iter in range(args.train_iter):
        #break
        train_item_utilities=[]
        #tasks_name=[]
        for i_batch in range(num_batches):            
            print(f"Training at iter {i_iter} Batch {i_batch + 1}/{num_batches}".center(80, '-'))
            start_ts = time.time()
            current_batch = dataloader(dataset, args.batch_size, i_batch)
            if current_batch is None:
                print("No more data available.")
                break

        # 执行批次任务
            raw_answers, log_probs, item_costs, arun_times, len_penalties = await ab.execute_batch(current_batch, args.num_rounds)
            loss_list = []
            utilities = []
        
        # 逐条处理批次中的数据
            for task, answer, log_prob, item_cost, arun_time, len_penalty in zip(current_batch, raw_answers, log_probs, item_costs, arun_times, len_penalties ):
                if not isinstance(answer,list):
                    raise TypeError(f"Expected a list for the answer, but got {type(answer).__name__}")
                answer = answer[0].lstrip("```python\n").rstrip("\n```")
                #test=current_batch[0]["test"]
                test=task["test"]
                #print(current_batch)
                is_solved, _, _ = PyExecutor().execute(answer, [test], timeout=60)
                train_solved += is_solved
                train_executed += 1
                accuracy = train_solved / train_executed
                utility = is_solved
                utilities.append(utility)
                item_loss = ab.calculate_loss(utility, log_prob, item_cost, arun_time, len_penalty)
                loss_list.append(item_loss)
                updated_item = {
                "Question": task,
                "Tests": test,
                "Attempt answer": answer,
                "Solved": is_solved,
                "Solution": answer,
                "Accuracy": accuracy
                }

            total_loss = torch.mean(torch.stack(loss_list))

            if args.optimized_spatial or args.optimized_temporal or args.optimized_agents:
                logger.info(f"Start zero_grad")
                ab.optimizer.zero_grad()
                logger.info(f"Start backward")
                total_loss.backward()
                logger.info(f"Start step")
                ab.optimizer.step()
    
            logger.info(f"Batch Time: {time.time() - start_ts:.3f} seconds")
            logger.info(f"Accuracy: {accuracy:.4f}")
            logger.info(f"Train Solved: {train_solved}, Train  Executed: {train_executed}")  
            
            logger.info(f"Cost {Cost.instance().value}")
            # print(f"PromptTokens {PromptTokens.instance().value}")
            # print(f"CompletionTokens {CompletionTokens.instance().value}")
            logger.info(f'batch utility: {utilities}')
            train_item_utilities+=utilities
            logger.info(f'item utility: {train_item_utilities}')
                
                
            # allocated_memory = torch.cuda.memory_allocated()
            # cached_memory = torch.cuda.memory_cached()
            # total_memory = torch.cuda.get_device_properties(0).total_memory
            # logger.info(f"Cached memory: {cached_memory / (1024 ** 3):.2f} GB, Allocated memory: {allocated_memory / (1024 ** 3):.2f} GB, Total GPU memory: {total_memory / (1024 ** 3):.2f} GB")
            # logger.info('start clearing cache')
            # torch.cuda.empty_cache()      
            # torch.cuda.ipc_collect()   
            # torch.cuda.synchronize() 
            # logger.info(f'Cache clearing finish')
            # allocated_memory = torch.cuda.memory_allocated()
            # cached_memory = torch.cuda.memory_cached()
            # logger.info(f"Cached memory: {cached_memory / (1024 ** 3):.2f} GB, Allocated memory: {allocated_memory / (1024 ** 3):.2f} GB, Total GPU memory: {total_memory / (1024 ** 3):.2f} GB")

            #print(f'tasks: {tasks_name}')   
        
    #print( 30*'#',"Training is finish", 30*'#')
    #args.optimized_spatial,args.optimized_temporal, args.optimized_agents = False,False,False

    ab.finish_training()
    print( 30*'#',"Training is finish", 30*'#')
    #print('assigned_llms:',assigned_llms)
    clear_cost()

async def eval_humaneval(args,dataset,ab):
    num_batches = math.ceil(len(dataset) / args.batch_size)
    total_solved, total_executed = 0, 0
    inference_cost=0
    acc=0
    total_arun_times=[]
    for i_batch in range(num_batches):
        #break
        print(f"Evaluating Batch {i_batch + 1}/{num_batches}".center(80, '-'))
        start_ts = time.time()

        current_batch = dataloader(dataset, args.batch_size, i_batch)
        if current_batch is None:
            print("No more data available.")
            break
        # 执行批次任务
        
        logger.info('Start ab.execute batch')
        raw_answers, log_probs, item_costs, arun_times, len_penalties = await ab.execute_batch(current_batch, args.num_rounds)
        loss_list = []
        utilities = []
        # print(ab.MA_graph.optimized_agent)
        # 3/0

        # 逐条处理批次中的数据
        total_arun_times+=arun_times
        for task, answer, log_prob, item_cost, arun_time, len_penalty  in zip(current_batch, raw_answers, log_probs, item_costs, arun_times, len_penalties ):
            if not isinstance(answer,list):
                raise TypeError(f"Expected a list for the answer, but got {type(answer).__name__}")
            answer = answer[0].lstrip("```python\n").rstrip("\n```")
            #test=current_batch[0]["test"]
            test=task["test"]#print(current_batch)
            is_solved, _, _ = PyExecutor().execute(answer, [test], timeout=60)
            total_solved += is_solved
            total_executed += 1
            accuracy = total_solved / total_executed
            utility = is_solved
            utilities.append(utility)
            item_loss = ab.calculate_loss(utility, log_prob, item_cost, arun_time, len_penalty)
            loss_list.append(item_loss)

        # 保存结果
        inference_cost=Cost.instance().value
        acc=(total_solved)/(total_executed)
        print(f'batch utility: {utilities}')
        print(f"Inference Cost {Cost.instance().value}")
        print(f"Inference ACC {(total_solved)/(total_executed)}")

        print(f"Batch Time: {time.time() - start_ts:.3f} seconds")
        print(f"AVG arun times: {np.mean(total_arun_times)} seconds")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Total Solved: {total_solved}, Total Executed: {total_executed}")  
        allocated_memory = torch.cuda.memory_allocated()
        cached_memory = torch.cuda.memory_cached()
        total_memory = torch.cuda.get_device_properties(0).total_memory
        logger.info(f"Cached memory: {cached_memory / (1024 ** 3):.2f} GB, Allocated memory: {allocated_memory / (1024 ** 3):.2f} GB, Total GPU memory: {total_memory / (1024 ** 3):.2f} GB")
        logger.info('start clearing cache')
        torch.cuda.empty_cache()      
        torch.cuda.ipc_collect()   
        torch.cuda.synchronize() 
        logger.info(f'Cache clearing finish')
        allocated_memory = torch.cuda.memory_allocated()
        cached_memory = torch.cuda.memory_cached()
        logger.info(f"Cached memory: {cached_memory / (1024 ** 3):.2f} GB, Allocated memory: {allocated_memory / (1024 ** 3):.2f} GB, Total GPU memory: {total_memory / (1024 ** 3):.2f} GB")

    print("Evaluation finish")  
    ab.save_result(inference_cost,acc)
    avg_arun_time=np.mean(total_arun_times)
    
    #print('FINISH',(acc,inference_cost))
    if len(total_arun_times)==0:
        avg_arun_time=9999
    return inference_cost,acc,avg_arun_time
    
async def get_threshold_item_with_cost(args,dataset,ab) -> None:    
    if not args.auto:
        print("NO training T required")
        return
    num_batches = math.ceil(len(dataset) / 1)
    print("Num batches",num_batches)
                
    answers=[]
    loss_list=[]

    max_tries=args.max_tries
    item_for_train=[]
    
    print(max_tries)
    threshold_values=get_TVs(item_num=max_tries) #Thre从高到低排列 ->cost从低往高上涨
    for i_batch in range(num_batches):  
        print(f"Get items for threshold model for batch {i_batch + 1}/{num_batches}", 80*'-')

        current_batch = dataloader(dataset, 1, i_batch)
        
        upper_bound=default_upper_bound
        lowest_cost=True
        
        
        current_batches=current_batch * max_tries
        threshold_list=[torch.tensor(t) for t in threshold_values]
        raw_answers, log_probs, item_costs = await ab.execute_batch(current_batches, args.num_rounds,dataset=None,threshold=threshold_list)
        
        for answer, log_prob, thre,item_cost in zip(raw_answers, log_probs, threshold_list,item_costs):
            answer = answer[0].lstrip("```python\n").rstrip("\n```")
            test=current_batch[0]["test"]
            is_solved, _, _ = PyExecutor().execute(answer, [test], timeout=60)
            utility = is_solved

            item=[current_batch,thre,item_cost,utility,lowest_cost]
            item_for_train.append(item)
            if utility==1:
                "Lowest cost threshold value is recorded"
                lowest_cost=False 
            print(f"Current threshold value {thre}, Utility {utility}, item cost {item_cost}")

    clear_cost()
    return item_for_train


def get_kwargs(mode:Union[Literal['DirectAnswer'],Literal['FullConnected'],Literal['Random'],Literal['Chain'],Literal['Debate'],Literal['Layered'],Literal['Star']],
               N:int):
    initial_spatial_probability: float = 0.5
    fixed_spatial_masks:List[List[int]] = None
    initial_temporal_probability: float = 0.5
    fixed_temporal_masks:List[List[int]] = None
    node_kwargs = None
    
    def generate_layered_graph(N,layer_num=2):
        adj_matrix = [[0 for _ in range(N)] for _ in range(N)]
        base_size = N // layer_num
        remainder = N % layer_num
        layers = []
        for i in range(layer_num):
            size = base_size + (1 if i < remainder else 0)
            layers.extend([i] * size)
        random.shuffle(layers)
        for i in range(N):
            current_layer = layers[i]
            for j in range(N):
                if layers[j] == current_layer + 1:
                    adj_matrix[i][j] = 1
        return adj_matrix
    
    def generate_star_graph(n):
        matrix = [[0] * n for _ in range(n)]
        for i in range(0, n):
            for j in range(i+1,n):
                matrix[i][j] = 1
        return matrix

    if mode=='DirectAnswer':
        fixed_spatial_masks = [[0]]
        fixed_temporal_masks = [[0]]
        node_kwargs = [{'role':'Programming Expert'}]
    elif mode=='FullConnected':
        fixed_spatial_masks = [[1 if i!=j else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 for _ in range(N)] for _ in range(N)]
    elif mode=='Random':
        fixed_spatial_masks = [[random.randint(0, 1)  if i!=j else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[random.randint(0, 1) for _ in range(N)] for _ in range(N)]
    elif mode=='Chain':
        fixed_spatial_masks = [[1 if i==j+1 else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 if i==0 and j==N-1 else 0 for i in range(N)] for j in range(N)]
    elif mode == 'Debate':
        fixed_spatial_masks = [[0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    elif mode == 'Layered':
        fixed_spatial_masks = generate_layered_graph(N)
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    elif mode == 'Star':
        fixed_spatial_masks = generate_star_graph(N)
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    
    return {"initial_spatial_probability": initial_spatial_probability,
            "fixed_spatial_masks": fixed_spatial_masks,
            "initial_temporal_probability": initial_temporal_probability,
            "fixed_temporal_masks": fixed_temporal_masks,
            "node_kwargs":node_kwargs}    

if __name__ == '__main__':
    asyncio.run(main())
