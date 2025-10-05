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

import math
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import random


os.chdir("..")
from typing import List, Union, Literal
from AgentBalance.utils.const import AgentBalance_ROOT
from AgentBalance.graph.abgraph import ABGraph
from AgentBalance.tools.reader.readers import JSONLReader
from AgentBalance.utils.globals import Time, Cost, PromptTokens, CompletionTokens
from AgentBalance.utils.utils import nuclear_norm, frobenius_norm
from datasets.gsm8k_dataset import gsm_data_process, gsm_get_predict
from datasets.math_dataset import load_math_dataset,MATH_is_correct,MATH_get_predict
from ABmanager.agentbalance import *
from ABmanager.tools import get_threshold_value,get_next_k_items,default_upper_bound,default_lower_bound,get_TVs,clear_cost
from AgentBalance.llm.backbone_LLM import set_sf_token
def set_seed(seed: int):
    """设置随机数种子以确保实验结果的可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

def load_result(result_file):
    if not result_file.exists():
        with open(result_file, 'w', encoding='utf-8') as file:
            json.dump([], file)
    with open(result_file, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

def dataloader(data_list, batch_size, i_batch):
    """加载批次数据"""
    return data_list[i_batch * batch_size:i_batch * batch_size + batch_size]

def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as file:
        return yaml.safe_load(file)

def parse_args():
    parser = argparse.ArgumentParser(description="AgentPrune Experiments on gsm8k")
    parser.add_argument("--dataset_json", type=str, default="datasets/gsm8k/gsm8k.jsonl")
    parser.add_argument("--result_file", type=str, default=None)
    parser.add_argument("--llm_name", type=str, default="Qwen/Qwen2.5-72B-Instruct-Turbo")
    parser.add_argument('--mode', type=str, default='FullConnected',
                        choices=['DirectAnswer', 'FullConnected', 'Random', 'Chain', 'Debate', 'Layered', 'Star'],
                        help="Mode of operation. Default is 'FullConnected'.")
    parser.add_argument('--lr', type=float, default=0.1, help="Learning rate")
    parser.add_argument('--delta', type=float, default=0.1, help="Noise level")
    parser.add_argument('--batch_size', type=int, default=5, help="Batch size")
    #parser.add_argument('--imp_per_iterations', type=int, default=2, help="Prune every few iterations. Default 5.")
    parser.add_argument('--num_rounds', type=int, default=1, help="Number of optimization/inference rounds for one query")
    parser.add_argument('--pruning_rate_t', type=float, default=0.25, help="The Rate of Temporal Pruning")
    parser.add_argument('--pruning_rate_v', type=float, default=0.25, help="The Rate of Agent Pruning")
    parser.add_argument('--train_iter', type=int, default=5, help="The number of training iterations.")
    parser.add_argument('--train_item', type=int, default=40, help="The number of training item.")
    parser.add_argument('--eval_item', type=int, default = -1,help="the iteration that starts eval.")
    parser.add_argument('--domain', type=str, default="gsm8k", help="Domain (the same as dataset name), default 'gsm8k'")
    parser.add_argument('--agent_names', nargs='+', type=str, default=['MathSolver'],
                        help='Specify agent names as a list of strings')
    parser.add_argument('--agent_nums', nargs='+', type=int, default=[5],
                        help='Specify the number of agents for each name in agent_names')
    parser.add_argument('--decision_method', type=str, default='FinalRefer',
                        help='The decision method of the agentprune')
    parser.add_argument('--max_tries', type=int, default=2,
                        help="Max tries in get threshold item. Default 5.")
    parser.add_argument('--optimized_spatial', default=True, help='Enable optimized spatial (default: True)')
    parser.add_argument('--optimized_temporal', default=False, help='Enable optimized temporal (default: True)')
    parser.add_argument('--optimized_agents', default=True, help='Enable optimized agents (default: True)')
    parser.add_argument('--file_suffix', type=str, default="_f_",
                        help="file name for save model & logits")
    parser.add_argument('--testing_index', type=int, default=0,
                        help="use for ablation study and test new methods")
    parser.add_argument('--sftoken',type=str, default=None)
    parser.add_argument('--train_seed', type=int, default=42,
                        help="random_seed in training")
    parser.add_argument("--hparams",
        type=json.loads,                  # 把命令行里的 JSON 字符串 → Python 对象
        default=[0.2, 10, 5e-3, 0, 1, 0] ,         #   不用再写成 JSON 字符串
    )
    args = parser.parse_args()
    result_path = AgentBalance_ROOT / "result"
    os.makedirs(result_path, exist_ok=True)
    if len(args.agent_names) != len(args.agent_nums):
        parser.error("The number of agent names must match the number of agent counts.")
    return args

async def main():
    args = parse_args()
    
    math_split=40
    dataset = load_math_dataset("datasets/MATH",split="sampled_test",dataset_length=200)   
    
    dataset_train=dataset[:args.train_item]
    # print(len(dataset_train))
    # 1/0
    #test_dataset=dataset[gsm8k_split:gsm8k_split+args.eval_item]
    #dataset size: 1319
    
    if args.eval_item==-1:
        test_dataset=dataset[math_split:]
        args.eval_item=len(test_dataset)
    else:
        test_dataset=dataset[math_split:math_split+args.eval_item]
    
    current_time = Time.instance().value or time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    Time.instance().value = current_time

    result_dir = Path(f"{AgentBalance_ROOT}/result/gsm8k")
    result_dir.mkdir(parents=True, exist_ok=True)
    llm_path_name = args.llm_name.replace("/", "-")
    result_file = result_dir / f"{args.domain}_{llm_path_name}_{current_time}.json"

    agent_names = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
    decision_method = args.decision_method
    kwargs = get_kwargs(args.mode, len(agent_names))
    
    graph = ABGraph(domain="gsm8k",
                  llm_name=args.llm_name,
                  agent_names=agent_names,
                  decision_method=decision_method,
                  optimized_spatial=args.optimized_spatial,
                  optimized_temporal=args.optimized_temporal,
                  optimized_agent=args.optimized_agents,
                  dataset_name='math',
                  **kwargs)
    spatial_matrix_fixed = torch.tensor(kwargs["fixed_spatial_masks"], dtype=torch.float32).reshape((len(agent_names), len(agent_names)))
    temporal_matrix_fixed = torch.tensor(kwargs["fixed_temporal_masks"], dtype=torch.float32).reshape((len(agent_names), len(agent_names)))
    # 1/0

    ab=agentBalance(spatial_matrix_fixed=spatial_matrix_fixed,temporal_matrix_fixed=temporal_matrix_fixed,args=args,graph=graph,task='math')

    num_batches = int(len(dataset) / args.batch_size)
    total_solved, total_executed = 0, 0

    data = load_result(result_file)
    #1. split()
    reload_model=False
    
    
    if args.optimized_spatial or args.optimized_temporal or args.optimized_agent:
        #await train_gsm8k(args,dataset_train,ab,reload_logits=True)
        set_seed(args.train_seed)
        set_sf_token(args.sftoken)
        await train_math(args,dataset_train,ab,reload_logits=False) #retrain
        set_seed(args.train_seed)
    
    inference_cost,acc, avg_time = await eval_math(args,test_dataset,ab)
    print(f"FINISH ({acc}, {inference_cost}, {avg_time})", flush=True)
    

def get_kwargs(mode:Union[Literal['DirectAnswer'],Literal['FullConnected'],Literal['Random'],Literal['Chain'],Literal['Debate'],Literal['Layered'],Literal['Star']]
               ,N:int):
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


async def train_math(args,dataset,ab,reload_logits):
    if reload_logits:
        print('Reload_logits in train_mmlu')
        ab.load_logits()
        if not args.auto:
            ab.finish_training(save_logits=False) #Prune agents/topology & stop optimization
        else:
            ab.stop_optimization()
        return
    
    num_batches = math.ceil(len(dataset) / args.batch_size)
    print("?",num_batches)
    train_solved, train_executed = 0, 0
    for i_iter in range(args.train_iter):
        for i_batch in range(num_batches):            
            print(f"Training at iter {i_iter} Batch {i_batch + 1}/{num_batches}".center(80, '-'))
            start_ts = time.time()
            current_batch = dataloader(dataset, args.batch_size, i_batch)
            if current_batch is None:
                print("No more data available.")
                break

        # 执行批次任务
            #raw_answers, log_probs = await ab.execute_batch(current_batch, args.num_rounds)
            raw_answers, log_probs, item_costs, arun_times, len_penalties = await ab.execute_batch(current_batch, args.num_rounds,dataset=None)
            loss_list = []
            utilities = []

        # 逐条处理批次中的数据
            for task, answer, log_prob, true_answer, item_cost, arun_time, len_penalty in zip(current_batch, raw_answers, log_probs, [record['answer'] for record in current_batch], item_costs, arun_times, len_penalties ):
            #for task, answer, log_prob, true_answer in zip(current_batch, raw_answers, log_probs, [record['answer'] for record in current_batch]):
                # predict_answer = gsm_get_predict(answer[0])
                # is_solved = float(predict_answer) == float(true_answer)
                predict_answer = MATH_get_predict(answer[0])
                is_solved=MATH_is_correct(predict_answer,true_answer)
                train_solved += is_solved
                train_executed += 1
                accuracy = train_solved / train_executed
                utility = is_solved
                utilities.append(utility)
                # item_loss = ab.calculate_loss(utility, log_prob)
                # loss_list.append(item_loss)
                item_loss = ab.calculate_loss(utility, log_prob, item_cost, arun_time, len_penalty)
                loss_list.append(item_loss)
                updated_item = {
                    "Question": task,
                    "Answer": true_answer,
                    "Attempt Answer": predict_answer,
                    "Solved": is_solved,
                    "Accuracy": accuracy
                }
            total_loss = torch.mean(torch.stack(loss_list))
            if args.optimized_spatial or args.optimized_temporal or args.optimized_agents:
                ab.optimizer.zero_grad()
                total_loss.backward()
                ab.optimizer.step()
    
            print(f"Batch Time: {time.time() - start_ts:.3f} seconds")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Train Solved: {train_solved}, Train  Executed: {train_executed}")   
            
            # spatial_probs = torch.sigmoid(ab.MA_graph.spatial_logits)
            # temporal_probs = torch.sigmoid(ab.MA_graph.temporal_logits)
            # agent_probs=torch.sigmoid(ab.MA_graph.agent_logits)
            # print("Spatial logits:", ab.MA_graph.spatial_logits)
            # print("Temporal logits:", ab.MA_graph.temporal_logits)
            # print("Agent logits", ab.MA_graph.agent_logits)
            # print("Spatial probs:", spatial_probs)
            # print("Temporal probs:", temporal_probs)
            # print("Agent probs:", agent_probs)         

            print(f"Cost {Cost.instance().value}")
            print(f"PromptTokens {PromptTokens.instance().value}")
            print(f"CompletionTokens {CompletionTokens.instance().value}")
            
    print( 30*'#',"Training is finish", 30*'#')
    #args.optimized_spatial,args.optimized_temporal, args.optimized_agents = False,False,False
    #ab.stop_optimization()
    file_path=ab.finish_training()
    #print('assigned_llms:',assigned_llms)
    clear_cost()

async def eval_math(args,dataset,ab):
    num_batches =math.ceil(len(dataset) / args.batch_size)
    total_solved, total_executed = 0, 0
    total_arun_times=[]
    inference_cost=0
    acc=0
    for i_batch in range(num_batches):
        print(f"Evaluating Batch {i_batch + 1}/{num_batches}".center(80, '-'))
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
        total_arun_times+=arun_times
        for task, answer, log_prob, true_answer, item_cost, arun_time, len_penalty  in zip(current_batch, raw_answers, log_probs,[record['answer'] for record in current_batch], item_costs, arun_times, len_penalties ):
        #for task, answer, log_prob, true_answer in zip(current_batch, raw_answers, log_probs, [record['answer'] for record in current_batch]):
            #predict_answer = gsm_get_predict(answer[0])
            predict_answer = MATH_get_predict(answer[0])
            is_solved=MATH_is_correct(predict_answer,true_answer)
            total_solved += is_solved
            total_executed += 1
            accuracy = total_solved / total_executed
            utility = is_solved
            
            utilities.append(utility)
            # item_loss = ab.calculate_loss(utility, log_prob)
            # loss_list.append(item_loss)
            # updated_item = {
            #     "Question": task,
            #     "Answer": true_answer,
            #     "Attempt Answer": predict_answer,
            #     "Solved": is_solved,
            #     "Total Solved": total_solved,
            #     "Total Executed": total_executed,
            #     "Accuracy": accuracy
            # }

        # 保存结果
        inference_cost=Cost.instance().value
        acc=(total_solved)/(total_executed)
        print(f"Inference Cost {Cost.instance().value}")
        print(f"Inference ACC {(total_solved)/(total_executed)}")

        print(f"Batch Time: {time.time() - start_ts:.3f} seconds")
        print(f"AVG arun times: {np.mean(total_arun_times)} seconds")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Total Solved: {total_solved}, Total Executed: {total_executed}")  
    print("Evaluation finish")  
    ab.save_result(inference_cost,acc)
    avg_arun_time=np.mean(total_arun_times)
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
        raw_answers, log_probs, item_costs = await ab.execute_batch(current_batches, args.num_rounds,dataset=dataset,threshold=threshold_list)
        
        for answer, log_prob, true_answer, thre,item_cost in zip(raw_answers, log_probs, [record['answer'] for record in current_batches],threshold_list,item_costs):
            predict_answer = gsm_get_predict(answer[0])
            is_solved = float(predict_answer) == float(true_answer)
            utility = is_solved

            item=[current_batch,thre,item_cost,utility,lowest_cost]
            item_for_train.append(item)
            if utility==1:
                "Lowest cost threshold value is recorded"
                lowest_cost=False 
            print(f"Current threshold value {thre}, Utility {utility}, item cost {item_cost}")
            print(f"curren item num {len(item_for_train)}")

    clear_cost()
    return item_for_train


if __name__ == '__main__':
    asyncio.run(main())