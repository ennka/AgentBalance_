import os
import json
import math
import time
import asyncio
from typing import Union,Literal,Optional,Iterator,List,Any,Dict
from tqdm import tqdm
import copy
import pandas as pd
import torch
import torch.nn.functional as F
from typing import Iterator
import numpy as np
import time
import asyncio
from typing import List
import copy
from ABmanager.tools import get_threshold_value,get_next_k_items,default_upper_bound,default_lower_bound,get_TVs,clear_cost

#from AgentBalance.graph.graph import Graph
from experiments.accuracy import Accuracy
from AgentBalance.utils.globals import Cost, PromptTokens, CompletionTokens
from loguru import logger
from AgentBalance.llm.backbone_LLM import set_sf_token, llm_call_count
def dump_eval_results(self, dct: Dict[str, Any]) -> None:
    if self._art_dir_name is not None:
        eval_json_name = os.path.join(self._art_dir_name, "evaluation.json")
        with open(eval_json_name, "w") as f:
            json.dump(dct, f)

async def evaluate_mmlu(args,dataset,ab) -> None:    
    num_batches = math.ceil(len(dataset) / args.batch_size)
    total_solved, total_executed = 0, 0
    accuracy = Accuracy()
    def infinite_data_loader() -> Iterator[pd.DataFrame]:
        perm = np.random.permutation(len(dataset))
        while True:
            for idx in perm:
                record = dataset[idx.item()]
                yield record
                
    def finite_data_loader() -> Iterator[pd.DataFrame]:
        for record in dataset:
            yield record

    #loader = infinite_data_loader()
    loader=finite_data_loader()
    answers=[]
    loss_list=[]
    
    cost_list=[]
    evaluated_items=0
    total_arun_times=[]
    
    for i_batch in range(num_batches):            
        print(f"Evaluating Batch {i_batch + 1}/{num_batches}".center(80, '-'))
        start_ts = time.time()
        current_batch = get_next_k_items(loader,args.batch_size)
            
        if current_batch is None:
            print("No more data available.")
            break
        #raw_answers, log_probs,_ = await ab.execute_batch(current_batch, args.num_rounds,dataset=dataset)
        raw_answers, log_probs, item_costs, arun_times, len_penalties = await ab.execute_batch(current_batch, args.num_rounds,dataset=dataset)
        
        total_arun_times+=arun_times
        #for raw_answer, log_prob, correct_answer in zip(raw_answers, log_probs, [dataset.record_to_target_answer(record) for record in current_batch]):
        for raw_answer, log_prob, correct_answer, item_cost, arun_time, len_penalty in zip(raw_answers, log_probs, [dataset.record_to_target_answer(record) for record in current_batch] , item_costs, arun_times, len_penalties ):
            answer = dataset.postprocess_answer(raw_answer)
            accuracy.update(answer, correct_answer)
            utility = accuracy.get()
            
        current_cost=Cost.instance().value
        print(f"Batch time {time.time() - start_ts:.3f}")
        print(f"Cost {current_cost}")
        print('llm_call_count',llm_call_count)
        # print(f"PromptTokens {PromptTokens.instance().value}")
        # print(f"CompletionTokens {CompletionTokens.instance().value}")
        #accuracy.update(answer, correct_answer)
        accuracy.print()
        evaluated_items+=len(current_batch)
        cost_list.append((current_cost,evaluated_items))
        if i_batch % 2 == 0:          
            logger.info('start clearing cache')
            torch.cuda.empty_cache()   
            torch.cuda.ipc_collect()    
            logger.info('Cache clearing finish')
        #break

    print(f"finish evaluation of mmlu {accuracy.get()}")
    print(cost_list)
    
    
    ab.save_result(current_cost,accuracy.get())
    avg_arun_time=np.mean(total_arun_times)

    return accuracy.get(),current_cost,avg_arun_time
    


