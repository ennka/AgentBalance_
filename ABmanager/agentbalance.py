from AgentBalance.utils.utils import nuclear_norm,frobenius_norm
import torch.nn.functional as F
import torch.nn as nn
import torch
import copy
import asyncio
import pickle
from AgentBalance.utils.globals import Cost
import random
from loguru import logger
import subprocess
import time

def get_gpu_memory_nvidia_smi():
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.total,memory.used,memory.free',
             '--format=csv,nounits,noheader'],
            encoding='utf-8'
        )
        
        gpus = []
        for line in output.strip().split('\n'):
            total, used, free = map(lambda x: int(x.strip()), line.split(','))
            gpus.append({
                'total_MB': total,
                'used_MB': used,
                'free_MB': free
            })
        return gpus

    except Exception as e:
        return {'error': str(e)}


class agentBalance():
    def __init__(self,args,spatial_matrix_fixed,temporal_matrix_fixed,graph,task='humaneval',path='experiments'):
        self.spatial_matrix_fixed = spatial_matrix_fixed 
        self.temporal_matrix_fixed = temporal_matrix_fixed
        self.agent_nums=args.agent_nums[0]
        self.args=args        
        self.MA_graph=graph #Multi-agent graph
        self.task=task
        self.file_suffix=args.file_suffix
        
        hparams=args.hparams
        if hparams:
            logger.info(f"Use assigned hyper param {hparams}")
            self.lambda_len=hparams[0]
            self.lambda_cal=hparams[1]
            self.lambda_delay=hparams[2]
            self.pref_idx=hparams[3]
            self.pref_strength_max=hparams[4]
            self.version=hparams[5]  # 修改：从 expansion_rate 改为 version
        #[0.2,0,0,2,0.2,2]
        else:
            logger.info("Use default hyper param")
            'hyper param: Loss'
            self.lambda_len=0.2
            self.lambda_cal=0
            self.lambda_delay=0.0
            'RA'
            self.pref_idx=2
            self.pref_strength_max=0.1
            self.version=0  # 修改：默认版本为0

        self.total_steps=self.args.train_iter * self.args.train_item

        self.sample_seen=0

        special_module = self.MA_graph.dag_builder.diffP
        special_params = [p for p in special_module.parameters() if p.requires_grad]
        special_ids = {id(p) for p in special_params}

        # 2) 汇总其余模块参数，并排除已在 special 里的参数
        modules = [
            self.MA_graph.dag_builder.allocator,
            self.MA_graph.dag_builder.selector,
            self.MA_graph.dag_builder.manager,
            self.MA_graph.dag_builder.generator,
        ]
        base_params = []
        for m in modules:
            for p in m.parameters():
                if p.requires_grad and id(p) not in special_ids:
                    base_params.append(p)

        # 3) 组装 param groups（不同 lr）
        param_groups = [
            {"params": base_params, "lr": self.args.lr},
            {"params": special_params, "lr": 1e-5},  # difficulty_predictor 
        ]
        self.optimizer = torch.optim.Adam(param_groups)
        self.MA_graph.dag_builder.to_train()

        
        # 新增：传递 version 参数到各个组件
        self.MA_graph.dag_builder.version = self.version
        self.MA_graph.dag_builder.allocator.version = self.version
        self.MA_graph.dag_builder.selector.version = self.version
        self.MA_graph.dag_builder.manager.version = self.version
        self.MA_graph.dag_builder.generator.version = self.version
        self.MA_graph.dag_builder.agent_embedding_generator.version = self.version
        
        self.MA_graph.dag_builder.allocator.pref_idx = self.pref_idx
        self.MA_graph.dag_builder.allocator.pref_strength = float(self.pref_strength_max)
        self.MA_graph.dag_builder.allocator.total_steps = self.total_steps

        self.item_path="Parameters/items/"+self.task+self.file_suffix+"_item.pkl"
        self.logit_file_path="Parameters/"+self.task+self.file_suffix
        self.log_file_path=path+"/data_logs/"+self.task+self.file_suffix+str(self.args.train_seed)+'_result.txt'
        self.auto_file_path="Parameters/automodel/"+self.task+self.file_suffix+'_auto.pt'
        self.budget_controller=None
        self.batch_size=self.args.batch_size
        self.realized_graphs=[copy.deepcopy(self.MA_graph) for i in range(self.batch_size)]
        
        
        
        return
    
    def get_realized_graph(self,i_record):
        realized_graph = self.realized_graphs[i_record]
        realized_graph.DAG_info=None
        realized_graph.dag_builder=self.MA_graph.dag_builder
        return realized_graph

    
    def get_norm_loss_ap(self,spatial_logits,temporal_logits,agent_logits):
        spatial_matrix_train = spatial_logits.reshape((self.agent_nums,self.agent_nums))
        temporal_matrix_train = temporal_logits.reshape((self.agent_nums,self.agent_nums))        
        loss_s = nuclear_norm(spatial_matrix_train)
        loss_t = nuclear_norm(temporal_matrix_train)
        frob_loss_s = frobenius_norm(self.spatial_matrix_fixed, spatial_matrix_train)
        frob_loss_t = frobenius_norm(self.temporal_matrix_fixed, temporal_matrix_train)
        add_loss = loss_s + loss_t + F.relu(frob_loss_s - self.args.delta) + F.relu(frob_loss_t - self.args.delta)
        return add_loss  
    
    def stop_optimization(self):
        print(3*"Stop optimization now！   ")
        self.MA_graph.optimized_spatial = False
        self.MA_graph.optimized_temporal = False
        self.MA_graph.optimized_agent = False
        self.args.optimized_spatial = False
        self.args.optimized_temporal = False
        self.args.optimized_agent = False
        self.MA_graph.set_logit_scaler()
        

    def finish_training(self,save_logits=False):
        print('finish training')
        self.MA_graph.dag_builder.to_eval()
        if self.MA_graph.optimized_spatial or self.MA_graph.optimized_temporal or self.MA_graph.optimized_agent:
            pass
        else:
            print("Already stop optimization")
            return
        
        if save_logits:
            self.save_logits()

        if self.args.auto:
            self.stop_optimization()
        return
        
    def ratio_prune(self):
        assigned_llms=self.MA_graph.fixed_agent(self.args.pruning_rate_v)
        spatial_masks, temporal_masks=self.MA_graph.update_masks(self.args.pruning_rate_t)
        #print(spatial_masks, temporal_masks, assigned_llms)
        return spatial_masks, temporal_masks, assigned_llms
    
    def stop_optimize_threshold(self):
        #self.MA_graph.optimized_threshold=False # Stop optimizing threshold model. Still using the threshold model.
        self.optimized_threshold=False
        
        return
    
    def start_optimize_threshold(self):
        self.MA_graph.auto_threshold=True # Start using threshold to run MA graph
        #self.MA_graph.optimized_threshold=True # Start optimizing threshold model.
        return
    
    def calculate_loss(self,utility,log_prob,cal_cost=None,delay_cost=None,len_penalty=None):
        signal=utility
        if cal_cost is not None:
            signal-=  self.lambda_cal*cal_cost 
            
        if delay_cost is not None:
            signal-=  self.lambda_delay*delay_cost
        
        "Utility Loss"
        
        single_loss = -log_prob * signal

        "Topology normalization Loss"
        add_loss=0   
            
        "Length penalty loss"
        
        if len_penalty is not None:
            single_loss +=  self.lambda_len*len_penalty
        #logger.info(f'signal for updates {signal}, single loss {single_loss}')
        
        item_loss=single_loss+add_loss
        return item_loss
    
    async def execute_batch(self,current_batch,num_rounds,dataset=None,threshold=None):
        #self.task=task
        #logger.info('In ab async execute_batch, Start')
        task=self.task
        answer_log_probs=[]
        for i_record, record in enumerate(current_batch):
            input_dict=get_record(record,task,dataset)
            if threshold is None:
                t=None
            else:
                t=threshold[i_record]
            #logger.info('In ab async execute_batch: Getting realized graph')
            realized_graph=self.get_realized_graph(i_record)
            #logger.info(f'start runing graph {get_gpu_memory_nvidia_smi()}')
            realized_graph.prepare_DAG(input_dict)
            if self.budget_controller is None:# No controller. In training.
                r=asyncio.create_task(realized_graph.arun(input_dict,num_rounds))
            else:
                1/0            
            #print('run graph finish')
        
            answer_log_probs.append(r)

        raw_results = await asyncio.gather(*answer_log_probs)


        raw_answers, log_probs, item_costs, arun_time, wall_time, len_penalties = zip(*raw_results)
        
        print("arun_time",arun_time)
        print('wall_time',wall_time)
        self.step_allocator(len(arun_time))

        if self.budget_controller is None:#in training
            pass #do nothing
        else:#in evaluation
            self.budget_controller.use(item_costs)
            self.budget_controller.show()
        #logger.info('Balancing CPU. Start sleeping')
        #time.sleep(30)
        #logger.info('sleep finish')
        # 5/0
        return raw_answers, log_probs, item_costs, arun_time, len_penalties
    
    def step_allocator(self,num_items):
        self.sample_seen += num_items
        self.MA_graph.dag_builder.allocator.set_step(self.sample_seen)
    
    def save_logits(self):
        return
    
    def load_logits(self):
        return
    
    def save_auto(self):
        torch.save(self.MA_graph.autoMLP,self.auto_file_path)
        print(f"Save auto model to {self.auto_file_path}")
        return
    
    def load_auto(self):
        self.MA_graph.autoMLP=torch.load(self.auto_file_path)
        print(f"Load auto model from {self.auto_file_path}")
        return
        
    def save_item_to_file(self, item):
        print(self.item_path)
        with open(self.item_path, 'wb') as file:
            pickle.dump(item, file)

    def load_item_from_file(self):
        with open(self.item_path, 'rb') as file:
            return pickle.load(file)
    
    def train_threshold_model(self,args,items,dataset):
        self.MA_graph.autoMLP.train()
        epoch = args.train_threshold_epoch
        for i_iter in range(epoch):
            random.shuffle(items)
            epoch_loss=0
            print(f"Train threshold model in iter {i_iter}",10*'=###=')
            for item in items:
                epoch_loss+=self.train_threshold([item],dataset=dataset)
            print("Threshold model epoch_loss",epoch_loss)
        self.MA_graph.autoMLP.eval()
        return

    def train_auto_model(self,args,items,dataset):
        self.MA_graph.autoMLP.train()
        epoch = args.train_auto_epoch
        for i_iter in range(epoch):
            random.shuffle(items)
            epoch_loss=0
            print(f"Train Auto model in iter {i_iter}",10*'=###=')
            for item in items:
                epoch_loss+=self.train_auto([item],dataset=dataset)
            print("Auto model epoch_loss",epoch_loss)
        self.MA_graph.autoMLP.eval()
        return
    
    def train_threshold(self,batch,dataset):
        total_loss=0

        self.MA_graph.autoMLP.train()
        for record_list,threshold,item_cost in batch:

            record=record_list[0]
            input_dict=get_record(record,self.task,dataset)
            #print(f'input dict in thre {input_dict}')
            y= self.MA_graph.autoMLP.get_threshold(input_dict)
            t=torch.tensor([threshold[0],threshold[1],item_cost]).to(y.device)
            loss= nn.MSELoss()(y,t)
            total_loss+=loss
            loss.backward()
        self.optimizer_T.step()
        return total_loss.item()
    
    def train_auto(self,batch,dataset):
        total_loss=0
        self.optimizer.zero_grad()
        for record_list,threshold,avg_budget,_,_,num_remain_items in batch:
            record=record_list[0]
            input_dict=get_record(record,self.task,dataset)
            #print(f'input dict in auto {input_dict}')
            y = self.MA_graph.autoMLP(input_dict,avg_budget,num_remain_items) #接受参数（1）输入 （2）平均预算 （3）整体预算
            #t=torch.tensor(threshold).to(y.device)
            # print(threshold)
            # print(type(threshold))
            t = threshold.clone().detach().to(y.device)
            
            loss = nn.MSELoss()(y,t)
            total_loss+=loss
            # 1/0
        total_loss.backward()
        self.optimizer_A.step()
        return total_loss.item()
    
    def calculate_auto_loss(self,y,pred):
        pred=pred.to(y.device)
        l1=nn.MSELoss()(y,pred) #threshold value loss
        return l1
    
    def init_budget_controller(self,budget_scaler=None):
        item_budget=self.args.eval_item
        total_budget=self.args.total_budget
        self.budget_controller=BudgetController(total_budget=total_budget,total_item=item_budget)
        if budget_scaler is not None:
            self.MA_graph.autoMLP.scaler=budget_scaler
        #self.budget_controller.set_scaller(budget_scaler)
        
        
    def switch_optimizer(self):
        if (self.args.optimized_spatial or self.args.optimized_temporal) and self.state==2:
            self.set_optimizer(1)
            #self.state==1
            print("Start optimizing topology")
            return
        if self.args.optimized_agents and self.state==1:
            self.set_optimizer(2)
            #self.state==2
            print("Start optimizing agent")
            return
    
    def set_optimizer(self,state=0):
        return
        self.state=state
        if state==0:
            self.optimizer=self.optimizer_old
        elif state==1:
            self.optimizer=self.optimizer_topology
        else:
            self.optimizer=self.optimizer_agent
        return
    
    def save_result(self,cost,acc):
        #self.log_file_path="experiments/"+self.task+self.file_suffix+self.args.train_seed+'_result.txt'
        with open(self.log_file_path, 'w') as file:
            file.write(f"cost: {cost}\n")
            file.write(f"acc: {acc}\n")
        print(f"Results saved to {self.log_file_path}")
        return
    
    def get_pool_lists(self):
        return self.MA_graph.dag_builder.allocator.pool_list
    

def get_record(record,task='humaneval',dataset=None):
    if task=='humaneval':
        task = record['prompt']
        input_dict = {"task": task}
    elif task=='gsm8k' or task=='math':
        task = record['task']
        input_dict = {"task": task}
    elif task=='mmlu':
        input_dict = dataset.record_to_input(record)
    else:
        input_dict = dataset.record_to_input(record)
    return input_dict
