import torch
import torch.nn.functional as F
from typing import Iterator
import pandas as pd
import numpy as np
import time
import asyncio
from typing import List
import copy
import math
import random
from ABmanager.tools import get_threshold_value,get_next_k_items,default_upper_bound,default_lower_bound,get_TVs,clear_cost

from loguru import logger
from experiments.accuracy import Accuracy
from AgentBalance.utils.globals import Cost, PromptTokens, CompletionTokens
from AgentBalance.utils.utils import nuclear_norm,frobenius_norm
from typing import Optional
from AgentBalance.llm.backbone_LLM import set_sf_token, llm_call_count
def dataloader(data_list, batch_size, i_batch):
    return data_list[i_batch*batch_size:i_batch*batch_size + batch_size]

async def train_mmlu(args,dataset,ab,reload_logits) -> None:   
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
    
    def infinite_data_loader() -> Iterator[pd.DataFrame]:
        perm = np.random.permutation(len(dataset))
        while True:
            for idx in perm:
                record = dataset[idx.item()]
                yield record
                
    # def finite_data_loader() -> Iterator[pd.DataFrame]:
    #     #perm = np.random.permutation(len(dataset))
    #     perm=range(len(dataset))
    #     # for record in dataset:
    #     #     yield record
    #     for idx in perm:
    #         record = dataset[idx.item()]
    #         yield record
    
    def finite_data_loader() -> Iterator[pd.DataFrame]:
        for idx in range(len(dataset)):
            record = dataset[idx]
            yield record


    answers=[]
    loss_list=[]
    
    #ab.switch_opimizer()
    #ab.set_optimizer(0)
    for i_iter in range(args.train_iter):

        print(f"Training Iter {i_iter}", 80*'-')
        loader = finite_data_loader()
        #break
            
        for i_batch in range(num_batches):            
            print(f"Training at iter {i_iter} Batch {i_batch + 1}/{num_batches}".center(80, '-'))
            start_ts = time.time()
            current_batch = get_next_k_items(loader,args.batch_size)

            if current_batch is None:
                print("No more data available.")
                break
            raw_answers, log_probs, item_costs, arun_times, len_penalties = await ab.execute_batch(current_batch, args.num_rounds,dataset=dataset)
            
            #for task, answer, log_prob, item_cost, arun_time, len_penalty in zip(current_batch, raw_answers, log_probs, item_costs, arun_times, len_penalties ):
            for raw_answer, log_prob, correct_answer, item_cost, arun_time, len_penalty in zip(raw_answers, log_probs, [dataset.record_to_target_answer(record) for record in current_batch] , item_costs, arun_times, len_penalties ):
                answer = dataset.postprocess_answer(raw_answer)
                accuracy = Accuracy()
                accuracy.update(answer, correct_answer)
                utility = accuracy.get()
                #item_loss = ab.calculate_loss(utility,log_prob)
                item_loss = ab.calculate_loss(utility, log_prob, item_cost, arun_time, len_penalty)
                loss_list.append(item_loss)
                accuracy.print()
            total_loss = torch.mean(torch.stack(loss_list))
            loss_list: List[torch.Tensor] = []
            if args.optimized_spatial or args.optimized_temporal or args.optimized_agent:
                ab.optimizer.zero_grad()
                total_loss.backward()
                # print("check grad")
                # print(ab.MA_graph.vertex_logits.grad)
                # print(ab.MA_graph.spatial_logits.grad)
                # 1/0
                ab.optimizer.step()
            print('llm_call_count',llm_call_count)
            print(f"Iter time {time.time() - start_ts:.3f}")
            # print("Spatial logits:", ab.MA_graph.spatial_logits)
            # print("vertex logits", ab.MA_graph.vertex_logits)
            # print("topo logits", ab.MA_graph.topo_logits)
            # print("topo logits T", ab.MA_graph.topo_logits_T)
            # print("Spatial logits coordinate:", ab.MA_graph.spatial_logits_coordinate)
            # print("Temporal logits:", ab.MA_graph.temporal_logits)
            # print("Agent logits", ab.MA_graph.agent_logits)
            # if i_batch % 2 == 0:          
            #     logger.info('start clearing cache')
            #     torch.cuda.empty_cache()   
            #     torch.cuda.ipc_collect()    
            #     logger.info('Cache clearing finish')
        #ab.switch_optimizer()
        print(f"Cost {Cost.instance().value}")
        print(f"PromptTokens {PromptTokens.instance().value}")
        print(f"CompletionTokens {CompletionTokens.instance().value}")

    file_path=ab.finish_training()
    
    
    # print('assigned_llms:',assigned_llms)
    

    clear_cost()

async def get_threshold_item_with_cost(args,dataset,ab) -> None:    
    if not args.auto:
        print("NO training T required")
        return
    num_batches = math.ceil(len(dataset) / 1)
                
    # def finite_data_loader() -> Iterator[pd.DataFrame]:
    #     perm = np.random.permutation(len(dataset))
    #     #perm=range(len(dataset))
    #     for idx in perm:
    #         record = dataset[idx.item()]
    #         yield record
    def finite_data_loader() -> Iterator[pd.DataFrame]:
        for idx in range(len(dataset)):
            record = dataset[idx]
            yield record
            
    answers=[]
    loss_list=[]
    loader = finite_data_loader()

    max_tries=args.max_tries
    item_for_train=[]
    
    threshold_values=get_TVs(item_num=max_tries) #Thre从高到低排列 ->cost从低往高上涨
    for i_batch in range(num_batches):  
        print(f"Get items for threshold model for batch {i_batch + 1}/{num_batches}", 80*'-')

        current_batch = get_next_k_items(loader,1) #Load next item.
        #best_threshold=(current_batch,default_lower_bound) #Topo  & Agent
        upper_bound=default_upper_bound
        lowest_cost=True
        
        
        current_batches=current_batch * max_tries
        threshold_list=[torch.tensor(t) for t in threshold_values]
        raw_answers, log_probs, item_costs = await ab.execute_batch(current_batches, args.num_rounds,dataset=dataset,threshold=threshold_list)
        
        #print(len(raw_answers),len(log_probs),len(item_costs),len(threshold_list))

        for raw_answer, log_prob, correct_answer, thre, item_cost in zip(raw_answers, log_probs, [dataset.record_to_target_answer(record) for record in current_batches],threshold_list,item_costs):
            # print("!",len(item_for_train))
            answer = dataset.postprocess_answer(raw_answer)
            accuracy = Accuracy()
            accuracy.update(answer, correct_answer)
            utility = accuracy.get()  
            item=[current_batch,thre,item_cost,utility,lowest_cost]
            item_for_train.append(item)
            if utility==1:
                "Lowest cost threshold value is recorded"
                lowest_cost=False
            print(f"Current threshold value {thre}, Utility {utility}, item cost {item_cost}")
        #1/0
                #input_data=dataset.record_to_input(record)
        # for i_tries,threshold_value in enumerate(threshold_values):           
        #     print(f"Searching at iter {i_tries},Value {threshold_value},  Batch {i_batch + 1}/{num_batches}".center(80, '-'))
            
        #     #print(f"Cost before execute {Cost.instance().value}") 
        #     current_batchs=current_batch * max_tries
        #     torch.tensor(threshold_value)
            
        #     raw_answers, log_probs, item_costs = await ab.execute_batch(current_batch, args.num_rounds,dataset=dataset,threshold=torch.tensor(threshold_value))
        #     for raw_answer, log_prob, correct_answer, input_data, item_cost in zip(raw_answers, log_probs, [dataset.record_to_target_answer(record) for record in current_batch],[dataset.record_to_input(record) for record in current_batch],item_costs):
        #         answer = dataset.postprocess_answer(raw_answer)
        #         accuracy = Accuracy()
        #         accuracy.update(answer, correct_answer)
        #         utility = accuracy.get()  
        #         #input_data=dataset.record_to_input(record)
            
        #     #print(input_data)
        #     #item=[input_data,threshold_value,item_cost,utility,lowest_cost]
        #     #print(current_batch)
        #     item=[current_batch,threshold_value,item_cost,utility,lowest_cost]
        #     item_for_train.append(item)
        #     if utility==1:
        #         "Lowest cost threshold value is recorded"
        #         lowest_cost=False
                
        #     print(f"Current threshold value {threshold_value}, Utility {utility}, item cost {item_cost}")
        
        #print(f"Best threshold for item {best_threshold[1]}")
    clear_cost()
    return item_for_train



