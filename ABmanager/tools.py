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
from sklearn.preprocessing import StandardScaler
from AgentBalance.utils.globals import Cost, PromptTokens, CompletionTokens
default_upper_bound=[0.6,0.86] #Topology & agent
default_lower_bound=[0.3,0.14]#Topology & agent


def get_threshold_value(old_threshold,
                        upper_bound: list[float],
                        step_size_topology : float = 0.1,
                        step_size_agent=1/6, 
                        ) -> list[float]:    
    new_threshold = []
    flag=False
    
    for dim, (old_val, upper_val) in enumerate(zip(old_threshold, upper_bound)):
        # 确保上限不超过1.0且不低于0
        print("Called T V")
        safe_max = min(max(upper_val, 0.0), 1.0)
        # print(old_val)
        # print(safe_max)
        gap = safe_max - old_val
        
        if dim == 0:  #Topo threshold
            if gap > 0.4:
                new_val = (old_val + safe_max) / 2
            else:
                new_val = old_val + step_size_topology 
        else:         
            if gap > 1/2: #Agent threshold 
                new_val = (old_val + safe_max) / 2
            else:
                new_val = old_val + step_size_agent
                
        new_val = max(0.0, min(new_val, safe_max))
        new_threshold.append(new_val)
    
    print('new_threshold,old_threshold',new_threshold,old_threshold)
    print('upper_bound',upper_bound)
    if all(round(n, 1) == round(o, 1) for n, o in zip(new_threshold, old_threshold)):
        flag = True 
    if all(round(n, 1) == round(o, 1) for n, o in zip(new_threshold, upper_bound)):
        flag = True 
    return new_threshold,flag



def get_TVs(lower_bound: list[float]=default_lower_bound,
            upper_bound: list[float]=default_upper_bound,
            item_num: int=5) -> list[list[float]]:
    assert len(lower_bound) == len(upper_bound), "lower_bound 和 upper_bound 的维度必须相同"
    
    tvs = []
    
    
    steps = [(upper_bound[i] - lower_bound[i]) / (item_num - 1) for i in range(len(lower_bound))]
    
    for idx in range(item_num):
        tv = [lower_bound[i] + idx * steps[i] for i in range(len(lower_bound))]
        tvs.append(tv)
    
    return tvs[::-1]

def get_next_k_items(loader: Iterator[pd.DataFrame], k: int) -> List[pd.DataFrame]:
    items = []
    try:
        for _ in range(k):
            items.append(next(loader))  # 调用 next() 获取下一个样本
    except StopIteration:
        pass  # 迭代器耗尽时停止
    return items

def clear_cost():
    print(f"Clearing training cost:")
    print(f"Cost {Cost.instance().value}")
    print(f"PromptTokens {PromptTokens.instance().value}")
    print(f"CompletionTokens {CompletionTokens.instance().value}")
    Cost.instance().value=0
    PromptTokens.instance().value=0
    CompletionTokens.instance().value=0
    print(f"Training finish", 80*'+')


def process_items(items,item_batch,p=0.2):
    reshaped_items = []
    num_groups = len(items) // item_batch
    for i in range(num_groups):
        group = items[i * item_batch : (i + 1) * item_batch]
        reshaped_items.append(group)
    
    threshold_items=[]
    max_cost=0
    
    
    for group in reshaped_items:
        type_index=[-1]
        for index,item in enumerate(group):
            if item[3] == 0:
                type_index.append(0)
            elif item[3] == 1 and item[4] is True:
                type_index.append(1)
            else:
                type_index.append(2)
            type_index.append(-1)
                
        
        
        for index,item in enumerate(group):
            if type_index[index+1]==0:
                #负样本
                if type_index[index+2]==1 or type_index[index+2]==-1 :
                    #如果当前样本距离边缘样本很近，存在尝试后变正确的机会
                    remain_item=random.randint(1, 100)
                    item[2]*=1/(1+0.01*p*remain_item)
                    #当预算不足时，碰到难题可以适当的尝试。但如果剩余样本数越低，则倾向于使用当前所有预算，停止尝试。
                else:
                    remain_item=random.randint(1, 10)
                    #只有当样本剩余样本数量很少时，才考虑用低预算回答难题。
            elif type_index[index+1]==1:
                #边缘样本
                remain_item=random.randint(1, 100)
                #当预算和难度吻合时，正常回答该问题
                threshold_items.append([item[0],item[1],item[2]])
                max_cost=max(item[2],max_cost)
            else:
                #正样本
                remain_item=random.randint(1, 100)
                item[2]*=1/(1-0.01*p*remain_item) 
            item.append(remain_item)            
    
    auto_items = [item for group in reshaped_items for item in group]
    X = [[item[2], item[5]] for item in auto_items]
    
    for item in threshold_items:
        item[2]=item[2]/max_cost #Scale the value of item[2]
    
    budget_scaler = StandardScaler()
    budget_scaler.fit(X)
    return threshold_items,auto_items,budget_scaler

def train_threshold_model(args,ab,items,dataset):
    ab.MA_graph.autoMLP.train()
    epoch = args.train_threshold_epoch
    for i_iter in range(epoch):
        random.shuffle(items)
        epoch_loss=0
        print(f"Train threshold model in iter {i_iter}",10*'=###=')
        for item in items:
            epoch_loss+=ab.train_threshold([item],dataset=dataset)
        print("Threshold model epoch_loss",epoch_loss)
    ab.MA_graph.autoMLP.eval()
    return

def train_auto_model(args,ab,items,dataset):
    ab.MA_graph.autoMLP.train()
    epoch = args.train_auto_epoch
    for i_iter in range(epoch):
        random.shuffle(items)
        epoch_loss=0
        print(f"Train Auto model in iter {i_iter}",10*'=###=')
        for item in items:
            epoch_loss+=ab.train_auto([item],dataset=dataset)
        print("Auto model epoch_loss",epoch_loss)
    ab.MA_graph.autoMLP.eval()
    return


class LogitScaler():
    def __init__(self):
        self.mean = None
        self.std = None
        self.transformed_agent_logits=None

    def fit(self, tensor):
        if tensor.requires_grad:
            self.mean = tensor.mean().detach()  
            self.std = tensor.std().detach()   
        else:
            self.mean = tensor.mean()
            self.std = tensor.std()
        if self.std == 0:  # Handle the edge case where std is 0
            raise ValueError("Standard deviation is zero. Cannot perform Z-Score normalization.")
        self.transformed_agent_logits = self.transform(tensor).detach()
        
    def transform(self, tensor):
        if self.mean is None or self.std is None:
            raise ValueError("The normalizer has not been fitted. Call `fit` first.")
        
        # Z-Score Normalization
        z_score_tensor = (tensor - self.mean) / self.std
        
        # Sigmoid Transformation
        sigmoid_tensor = 1 / (1 + torch.exp(-z_score_tensor))
        
        return sigmoid_tensor
    
    def get_transformed(self):
        if self.transformed_agent_logits is None:
            raise ValueError("No transformed logits available. Call `fit` first.")
    
        # 返回克隆的张量，避免修改原始数据
        return self.transformed_agent_logits.clone()
        


if __name__=='__main__':
    print('hello world')
    tvs=get_TVs(lower_bound=[0.2,0],upper_bound=[0.8,1],item_num=5)
    print(tvs)