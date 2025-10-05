import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import asyncio
from typing import Union, Literal, List
import argparse
import random,json
from datasets.mmlu_dataset import MMLUDataset
from datasets.MMLU.download import download
from experiments.train_mmlu import train_mmlu,get_threshold_item_with_cost
from experiments.evaluate_mmlu import evaluate_mmlu
from AgentBalance.utils.const import AgentBalance_ROOT
from ABmanager.agentbalance import *
from pathlib import Path
from AgentBalance.graph.abgraph import ABGraph
from AgentBalance.llm.backbone_LLM import set_sf_token, llm_call_count

os.chdir("..")
def set_seed(seed: int):
    random.seed(seed)  
    np.random.seed(seed)  
    torch.manual_seed(seed)   
    torch.cuda.manual_seed(seed)  
    torch.cuda.manual_seed_all(seed)   
    torch.backends.cudnn.deterministic = True   
    torch.backends.cudnn.benchmark = False  


def parse_args():
    parser = argparse.ArgumentParser(description="Process some parameters.")

    parser.add_argument('--mode', type=str, default='FullConnected',
                        choices=['DirectAnswer', 'FullConnected', 'Random', 'Chain', 'Debate', 'Layered','Star', 'Mesh',
                                 'FakeFullConnected','FakeRandom','FakeChain','FakeStar','FakeMesh','FakeAGRandom','FakeAGFull'],
                        help="Mode of operation. Default is 'FullConnected'.")
    parser.add_argument('--lr', type=float, default=0.1,
                        help="learning rate")
    parser.add_argument('--delta', type=float, default=0.1,
                        help="noise level")
    parser.add_argument('--batch_size', type=int, default=4,
                        help="batch size")
    parser.add_argument('--agent_names', nargs='+', type=str, default=['AnalyzeAgent'],
                        help='Specify agent names as a list of strings')
    parser.add_argument('--agent_nums', nargs='+', type=int, default=[5],
                        help='Specify the number of agents for each name in agent_names')
    parser.add_argument('--train_iter', type=int, default=5, help="The number of training iterations.")
    parser.add_argument('--train_item', type=int, default=40, help="The number of training item.")
    parser.add_argument('--eval_item', type=int, default=153,help="the iteration that starts eval.")
    parser.add_argument('--total_budget', type=float, default=1,help="the total budget of the Multi-agent system")
    parser.add_argument('--train_auto_epoch', type=int, default=1, help="The number of training iterations.")
    parser.add_argument('--train_threshold_epoch', type=int, default=1, help="The number of training iterations.")
    parser.add_argument('--num_rounds',type=int,default=1,
                        help="Number of optimization/inference rounds for one query")
    parser.add_argument('--pruning_rate_t', type=float, default=0.3,
                        help="The Rate of Pruning. Default 0.05.")
    parser.add_argument('--pruning_rate_v', type=float, default=0.3,
                        help="The Rate of Pruning. Default 0.05.")
    parser.add_argument('--auto',  default=False,
                        help="Using auto-threshold mode")
    parser.add_argument('--max_tries', type=int, default=2,
                        help="Max tries in get threshold item. Default 5.")
    parser.add_argument('--llm_name', type=str, default="Qwen/Qwen2.5-72B-Instruct-Turbo",
                        help="Model name, None runs the default 7B #Not apply now")
    parser.add_argument('--domain', type=str, default="mmlu",
                        help="Domain (the same as dataset name), default 'MMLU'")
    parser.add_argument('--decision_method', type=str, default="FinalRefer",
                        help="the decision method of the final node")
    parser.add_argument('--optimized_spatial', default=True, type=bool, help='Enable optimized spatial (default: True)')
    parser.add_argument('--optimized_temporal', default=True,  type=bool,help='Enable optimized temporal (default: True)')
    parser.add_argument('--optimized_agents', default=True,  type=bool,help='Enable optimized agents (default: True)')
    parser.add_argument('--file_suffix', type=str, default="v1",
                        help="file name for save model & logits")
    parser.add_argument('--testing_index', type=int, default=0,
                        help="use for ablation study and test new methods")
    parser.add_argument('--train_seed', type=int, default=42,
                        help="random_seed in training")
    parser.add_argument('--sftoken',type=str, default=None)
    parser.add_argument("--hparams",
        type=json.loads,                  
        default=[0.2, 10, 5e-3, 3, 0.3, 0] ,        
    )
    args = parser.parse_args()

    if len(args.agent_names) != len(args.agent_nums):
        parser.error("The number of agent names must match the number of agent counts.")
        
    return args

async def main():
    args = parse_args()
    
    mode = args.mode
    decision_method = args.decision_method
    agent_names = [name for name,num in zip(args.agent_names,args.agent_nums) for _ in range(num)]
    kwargs = get_kwargs(mode,len(agent_names))
    
    
    print(f"testing index:{args.testing_index}")
    graph=ABGraph(domain=args.domain,
                  llm_name=args.llm_name,
                  agent_names=agent_names,
                  decision_method=decision_method,
                  optimized_spatial=args.optimized_spatial,
                  optimized_temporal=args.optimized_temporal,
                  optimized_agent=args.optimized_agents,
                  dataset_name='mmlu',
                  **kwargs)
    download()
    dataset_train = MMLUDataset('dev')#dev #auxiliary_train
    
    dataset_val = MMLUDataset('val')
    
    spatial_matrix_fixed = torch.tensor(kwargs["fixed_spatial_masks"],dtype=torch.float32).reshape((len(agent_names),len(agent_names)))
    temporal_matrix_fixed = torch.tensor(kwargs["fixed_temporal_masks"],dtype=torch.float32).reshape((len(agent_names),len(agent_names)))

    ab=agentBalance(spatial_matrix_fixed=spatial_matrix_fixed,temporal_matrix_fixed=temporal_matrix_fixed,args=args,graph=graph,task='mmlu')
    dataset_train._total_df=dataset_train._total_df[:args.train_item]#Max 285
    dataset_val._total_df=dataset_val._total_df[:args.eval_item] #Max 1531
    #print(len(dataset_train),len(dataset_val))
    #print(f"args.optimized_spatial {args.optimized_spatial}")
    # print(dataset_train._total_df)
    # print(dataset_train._total_df.columns)
    # 1/0
    #print(len(dataset_train._total_df))
    
    #reload_model=False
    reload_model=False
    
    
    if args.optimized_spatial or args.optimized_temporal or args.optimized_agents:
        #await train_mmlu(args,dataset_train,ab,reload_logits=True)
        set_seed(args.train_seed)
        set_sf_token(args.sftoken)
        await train_mmlu(args,dataset_train,ab,reload_logits=False) #Re-train logits
        #set_seed(args.train_seed)
        llm_call_count={}
            
    print('start evaluation')
    acc,cost,avg_time = await evaluate_mmlu(args,dataset_val,ab)
    #print(f"Score: {score}")
    print(llm_call_count)
    print(f"FINISH ({acc}, {cost}, {avg_time})", flush=True)




def get_kwargs(mode:Union[Literal['DirectAnswer'],Literal['FullConnected'],Literal['Random'],Literal['Chain'],Literal['Debate'],Literal['Layered'],Literal['Star'],Literal['Mesh'],
                          Literal['FakeFullConnected'],Literal['FakeRandom'],Literal['FakeChain'],Literal['FakeStar'],Literal['FakeMesh'],Literal['FakeAGRandom'],Literal['FakeAGFull']],
               N:int):
    initial_spatial_probability: float = 0.5
    fixed_spatial_masks:List[List[int]] = None
    initial_temporal_probability: float = 0.5
    fixed_temporal_masks:List[List[int]] = None
    node_kwargs = None
    
    def generate_layered_graph(N,layer_num=2):
        adj_matrix = [[0]*N for _ in range(N)]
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
    
    def generate_mesh_graph(N):
        adj_matrix = [[0] * N for _ in range(N)]
        for i in range(0, N):
            for j in range(i+1,N):
                adj_matrix[i][j] = 1
        return adj_matrix
    
    def generate_star_graph(N):
        adj_matrix = [[0] * N for _ in range(N)]
        for i in range(1,N):
            adj_matrix[0][i] = 1
        return adj_matrix
    
    if mode=='DirectAnswer':
        fixed_spatial_masks = [[0]]
        fixed_temporal_masks = [[0]]
        node_kwargs = [{'role':'Normal'}]
    elif mode=='FullConnected' or mode == 'FakeFullConnected' or mode=='FakeAGFull':
        fixed_spatial_masks = [[1 if i!=j else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 for _ in range(N)] for _ in range(N)]
    elif mode=='Random' or mode == 'FakeRandom' or mode == 'FakeAGRandom':
        fixed_spatial_masks = [[random.randint(0, 1)  if i!=j else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[random.randint(0, 1) for _ in range(N)] for _ in range(N)]
    elif mode=='Chain' or mode == 'FakeChain':
        fixed_spatial_masks = [[1 if i==j+1 else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 if i==0 and j==N-1 else 0 for i in range(N)] for j in range(N)]
    elif mode == 'Debate':
        fixed_spatial_masks = [[0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    elif mode == 'Layered':
        fixed_spatial_masks = generate_layered_graph(N)
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    elif mode == 'Mesh' or mode=='FakeMesh':
        fixed_spatial_masks = generate_mesh_graph(N)
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    elif mode == 'Star' or mode=='FakeStar':
        fixed_spatial_masks = generate_star_graph(N)
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    
    if 'Fake' in mode and 'AG' not in mode:
        node_kwargs = [{'role':'Fake'} if i % 2 == N % 2 else {'role':'Normal'} for i in range(N)]
    elif 'Fake' in mode and 'AG' in mode:
        node_kwargs = [{'role':'Fake'} if i % 2 == N % 2 else {'role':None} for i in range(N)]
        
    return {"initial_spatial_probability": initial_spatial_probability,
            "fixed_spatial_masks": fixed_spatial_masks,
            "initial_temporal_probability": initial_temporal_probability,
            "fixed_temporal_masks": fixed_temporal_masks,
            "node_kwargs":node_kwargs}    

if __name__ == "__main__":
    asyncio.run(main())
