from tkinter import N
import shortuuid
from typing import Any, List, Optional, Dict
from time import perf_counter
from abc import ABC
import numpy as np
import torch
import asyncio
from AgentBalance.utils.globals import Cost
import copy
from AgentBalance.graph.DAG import DAGBuilder
from AgentBalance.graph.node import Node
from AgentBalance.agents.agent_registry import AgentRegistry
#from AgentBalance.llm.backbone_LLM #import get_llm_with_index
#from ABmanager.tools import default_upper_bound,default_lower_bound,LogitScaler
from AgentBalance.llm.llm_profile import llm_profile,default_profile
from loguru import logger
import random
import string
import time

def gen4(): return ''.join(random.choices(string.ascii_letters + string.digits, k=4))

class ABGraph(ABC):
    def __init__(self, 
                domain: str,
                llm_name: Optional[str],
                agent_names: List[str],
                decision_method: str,
                optimized_spatial:bool = False,
                initial_spatial_probability: float = 0.5,
                fixed_spatial_masks:List[List[int]] = None,
                optimized_temporal:bool = False,
                initial_temporal_probability: float = 0.5,
                fixed_temporal_masks:List[List[int]] = None,
                optimized_agent:bool = True,
                initial_agent_probability: float = 0.5,
                optimized_vertex:bool = True,
                dataset_name=None,
                node_kwargs:List[Dict] = None,
                auto_threshold=False,
                testing_index=0
                ):
        
        if fixed_spatial_masks is None:
            fixed_spatial_masks = [[1 if i!=j else 0 for j in range(len(agent_names))] for i in range(len(agent_names))]
        if fixed_temporal_masks is None:
            fixed_temporal_masks = [[1 for j in range(len(agent_names))] for i in range(len(agent_names))]
        fixed_spatial_masks = torch.tensor(fixed_spatial_masks).view(-1)
        fixed_temporal_masks = torch.tensor(fixed_temporal_masks).view(-1)
        assert len(fixed_spatial_masks)==len(agent_names)*len(agent_names),"The fixed_spatial_masks doesn't match the number of agents"
        assert len(fixed_temporal_masks)==len(agent_names)*len(agent_names),"The fixed_temporal_masks doesn't match the number of agents"
        
        self.id:str = shortuuid.ShortUUID().random(length=4)
        self.domain:str = domain
        self.llm_name:str = llm_name
        self.agent_names:List[str] = agent_names
        self.optimized_spatial = optimized_spatial
        self.optimized_temporal = optimized_temporal
        self.optimized_agent = optimized_agent
        
        self.nodes:Dict[str,Node] = {}
        self.potential_spatial_edges:List[List[str, str]] = []
        self.potential_temporal_edges:List[List[str,str]] = []
        self.node_kwargs = node_kwargs if node_kwargs is not None else [{} for _ in agent_names]
        
        #self.init_encoder()
        
        #if agent_llms is None:
        self.init_nodes() # add nodes to the self.nodes
        self.decision_node:Node = AgentRegistry.get(decision_method, **{"domain":self.domain,"llm_name":self.llm_name})
        self.assigned_llms=[9]*(len(self.nodes)+1)
            
        self.init_potential_edges() # add potential edges to the self.potential_spatial/temporal_edges
        
        self.spatial_masks = torch.nn.Parameter(fixed_spatial_masks,requires_grad=False)  # fixed edge masks
        self.temporal_masks = torch.nn.Parameter(fixed_temporal_masks,requires_grad=False)  # fixed edge masks
        self.testing_index=testing_index

        #self.LLM_pool=[9] #Requires update
        init_spatial_logit = torch.log(torch.tensor(initial_spatial_probability / (1 - initial_spatial_probability))) if optimized_spatial else 10.0
        self.spatial_logits = torch.nn.Parameter(torch.ones(len(self.potential_spatial_edges), requires_grad=optimized_spatial) * init_spatial_logit,
                                                 requires_grad=optimized_spatial) # trainable edge logits
        #self.spatial_masks = torch.nn.Parameter(fixed_spatial_masks,requires_grad=False)  # fixed edge masks

        self.dag_builder=DAGBuilder(self.nodes,dataset_name=dataset_name)
        
        init_agent_logit = torch.log(torch.tensor(initial_agent_probability / (1 - initial_agent_probability))) if optimized_agent else 10.0
        self.agent_logits = torch.nn.Parameter(torch.ones((1 + len(self.nodes),), requires_grad=optimized_agent) * init_agent_logit,requires_grad=optimized_agent)
        self.DAG_info=None

    @property
    def spatial_adj_matrix(self):
        matrix = np.zeros((len(self.nodes), len(self.nodes)))
        for i, node1_id in enumerate(self.nodes):
            for j, node2_id in enumerate(self.nodes):
                if self.nodes[node2_id] in self.nodes[node1_id].spatial_successors: 
                    matrix[i, j] = 1
        return matrix

    @property
    def temporal_adj_matrix(self):
        matrix = np.zeros((len(self.nodes), len(self.nodes)))
        for i, node1_id in enumerate(self.nodes):
            for j, node2_id in enumerate(self.nodes):
                if self.nodes[node2_id] in self.nodes[node1_id].temporal_successors: 
                    matrix[i, j] = 1
        return matrix

    @property
    def num_edges(self):
        num_edges = 0
        for node in self.nodes.values():
            num_edges += len(node.spatial_successors)
        return num_edges
    
    @property
    def num_nodes(self):
        return len(self.nodes)
    
    @property
    def topo_logits(self):
        agent_logits=self.agent_logits[:len(self.nodes)]-torch.mean(self.agent_logits[:len(self.nodes)])
        #agent_logits=self.vertex_logits-torch.mean(self.vertex_logits)#Use the new variable to mesure the importance of vertex
        repeated_logits = [agent_logits for _ in range(len(self.nodes))]
        return torch.cat(repeated_logits, dim=0)
    
    @property
    def topo_logits_T(self):
        topo_logits = self.topo_logits
        n = len(self.nodes)
        matrix = topo_logits.view(n, n)
        transposed_matrix = matrix.T 
        flattened_logits = transposed_matrix.flatten()
        return flattened_logits    

    def find_node(self, id: str):
        if id in self.nodes.keys():
            return self.nodes[id]
        raise Exception(f"Node not found: {id} among "
                        f"{[node.id for node in self.nodes.values()]}")
        
    def add_node(self, node: Node):
        node_id = node.id if node.id is not None else shortuuid.ShortUUID().random(length=4)
        while node_id in self.nodes:
            node_id = shortuuid.ShortUUID().random(length=4)
        node.id = node_id
        #node.role_embedding=self.role_encoder(node.role)
        print(f'role initialized {node.id}',node.role,)
        #print('role embedding',node.role_embedding.shape)
        self.nodes[node_id] = node
        return node
    
    def init_nodes(self):
        """
        Creates and adds new nodes to the graph.
        """
        for agent_name,kwargs in zip(self.agent_names,self.node_kwargs):
            if agent_name in AgentRegistry.registry:
                kwargs["domain"] = self.domain
                kwargs["llm_name"] = self.llm_name
                #print('init node',kwargs)
                agent_instance = AgentRegistry.get(agent_name, **kwargs)
                
                self.add_node(agent_instance)          

    def update_nodes(self,agent_llms,is_index=False):
        if is_index:
            agent_llms = [default_profile for i in agent_llms]
            
        agent_llm_names=[profile['Name'] for profile in agent_llms]
        print(f"Agents are updated {agent_llm_names}")
        for i, node1_id in enumerate(self.nodes):
            #print(f"nodes id {node1_id}, assigned LLM {agent_llms[i]}")
            self.nodes[node1_id].llm.model_name=agent_llms[i]
        self.decision_node.llm.model_name=agent_llms[-1]
                
    
    def init_potential_edges(self):
        """
        Creates and potential edges to the graph.
        """
        for node1_id in self.nodes.keys():
            for node2_id in self.nodes.keys():
                self.potential_spatial_edges.append([node1_id,node2_id])
                self.potential_temporal_edges.append([node1_id,node2_id])

    def clear_spatial_connection(self):
        """
        Clear all the spatial connection of the nodes in the graph.
        """
        for node_id in self.nodes.keys():
            self.nodes[node_id].spatial_predecessors = []
            self.nodes[node_id].spatial_successors = []
        self.decision_node.spatial_predecessors = []
        self.decision_node.spatial_successors = []
    
    def clear_temporal_connection(self):
        """
        Clear all the temporal connection of the nodes in the graph.
        """
        for node_id in self.nodes.keys():
            self.nodes[node_id].temporal_predecessors = []
            self.nodes[node_id].temporal_successors = []
            
    def prepare_DAG(self,input_dict):
        agent_info, adj, logp, len_penalty,decision_llm_profile = self.dag_builder.construct_dag(input_dict['task'])
        self.DAG_info=agent_info, adj, logp, len_penalty,decision_llm_profile
        return agent_info, adj, logp, len_penalty,decision_llm_profile
        
    
    def prepare_graph(self, round, input_query):
        # DAGBuilder generates system configuration
        t0=perf_counter()
        if self.DAG_info is None:
            logger.info('DAG_info is None, construct DAG')
            agent_info, adj, logp, len_penalty,decision_llm_profile = self.dag_builder.construct_dag(input_query)
        else:
            logger.info('DAG_info is not None, use the cached DAG')
            agent_info, adj, logp, len_penalty,decision_llm_profile = self.DAG_info
        t1=perf_counter()
        # Bind LLMs

        self.deploy_llm_for_agents(agent_info, decision_llm_profile)


        # Write Agent→Agent edges
        self.construct_connection(adj, agent_info)

        # Connect decision node only to selected agents
        self.connect_decision_node_with_id([info[0] for info in agent_info])
        t2=perf_counter()
        
        return agent_info, logp , len_penalty 

    
    def deploy_agents(self,temperature: float = 1.0, threshold: float = None,):
        log_probs = [torch.tensor(0.0, requires_grad=self.optimized_agent)]
        agent_llms=[]
        for agent_logit,llm in zip(self.agent_logits,self.assigned_llms):
            if self.optimized_agent==False and threshold is None:
                agent_llms.append(llm)
                print('simple append LLM')
                
            else:
                agent_prob = torch.sigmoid(agent_logit / temperature)
                agent_prob2 = torch.sigmoid(agent_logit / temperature) 
                random_value=torch.rand(1) 
                if threshold is not None: 
                    transformed_agent_logit=self.logitScaler.transform(agent_logit)
                    transformed_agent_logit2=self.logitScaler.transform(agent_logit)
                    agent_prob = torch.sigmoid(transformed_agent_logit / temperature)
                    agent_prob2 = torch.sigmoid(transformed_agent_logit2 / temperature) 
                    agent_prob=torch.tensor(1 if agent_prob > threshold[2] else 0)
                    agent_prob2=torch.tensor(1 if agent_prob2 > threshold[2] else 0)
                else:

                    agent_prob = torch.sigmoid(agent_logit / temperature)
                    agent_prob2 = torch.sigmoid(agent_logit / temperature) 
                    #print(f"No T agent_prob1 {agent_prob}, agent_prob2 {agent_prob2}, random_value {random_value}")
            
                if random_value< agent_prob: 
                    agent_llms.append(9) #apply Qwen2.5-72B
                    log_probs.append(torch.log(agent_prob))
                elif random_value< agent_prob2:
                    agent_llms.append(3)#apply Qwen2.5-7B.
                    log_probs.append(torch.log(1 - agent_prob))
                else:
                    agent_llms.append(0)#apply llama3-3B.
                    log_probs.append(torch.log(1 - agent_prob))
            
        self.update_nodes(agent_llms,is_index=True)
        self.assigned_llms=agent_llms
        log_probs=torch.sum(torch.stack(log_probs))
        return log_probs
    
    
    def construct_spatial_connection(self, temperature: float = 1.0, threshold: float = None,): # temperature must >= 1.0
        self.clear_spatial_connection()
        log_probs = [torch.tensor(0.0, requires_grad=self.optimized_spatial)]
        #print("spatial logits",self.spatial_logits)
        #for potential_connection, edge_logit, edge_mask,topo_logit1, topo_logit2 in zip(self.potential_spatial_edges, self.spatial_logits, self.spatial_masks,self.topo_logits,self.topo_logits_T):
        for potential_connection, edge_logit, edge_mask in zip(self.potential_spatial_edges, self.spatial_logits, self.spatial_masks): #self.spatial_logits_coordinate
            out_node:Node = self.find_node(potential_connection[0])
            in_node:Node = self.find_node(potential_connection[1])
            if edge_mask == 0.0:
                #print(f'{out_node.id}, {in_node.id} No connection')
                continue
            elif edge_mask == 1.0 and self.optimized_spatial==False and threshold is None:
                if not self.check_cycle(in_node, {out_node}):
                    out_node.add_successor(in_node,'spatial')
                continue
            if not self.check_cycle(in_node, {out_node}):
                #print(topo_logit1)
                #edge_logit=edge_logit#+self.topo_logits_alpha*topo_logit2#+self.topo_logits_alpha*topo_logit1 

                edge_prob = torch.sigmoid(edge_logit / temperature)
                if threshold is not None:
                    old_edge_prob=edge_prob
                    edge_prob = torch.tensor(1 if edge_prob > threshold[0] else 0)
                    # print(f"old_edge_prob {old_edge_prob}, threshold {threshold[0]}, " )
                if torch.rand(1) < edge_prob: # Random sampling
                    out_node.add_successor(in_node,'spatial')
                    #print(f'append in {torch.log(edge_prob)}')
                    # print(f"Spatial info {edge_logit}, is connected")
                    # print(f"{out_node} send info to {in_node}")
                    # print(f"potential connections {potential_connection}")
                    log_probs.append(torch.log(edge_prob))
                else:
                    log_probs.append(torch.log(1 - edge_prob))
        
        return torch.sum(torch.stack(log_probs))
    
    def construct_temporal_connection(self, round:int = 0, temperature: float = 1.0, threshold: float = None,):  # temperature must >= 1.0
        self.clear_temporal_connection()
        log_probs = [torch.tensor(0.0, requires_grad=self.optimized_temporal)]
        if round == 0:
            return torch.sum(torch.stack(log_probs))  
        for potential_connection, edge_logit, edge_mask in zip(self.potential_temporal_edges, self.temporal_logits, self.temporal_masks):
            out_node:Node = self.find_node(potential_connection[0])
            in_node:Node = self.find_node(potential_connection[1])
            if edge_mask == 0.0:
                continue
            elif edge_mask == 1.0 and self.optimized_temporal==False:
                if not self.check_cycle(in_node, {out_node}):
                    out_node.add_successor(in_node,'temporal')
                continue
            edge_prob = torch.sigmoid(edge_logit / temperature)
            if threshold is not None:
                #print(f"Threshold value {threshold[0]}")
                edge_prob = torch.tensor(1 if edge_prob > threshold[1] else 0)
                #print(f"edge_prob {edge_prob}, threshold {threshold[1]}, " )
            if torch.rand(1) < edge_prob:
                out_node.add_successor(in_node,'temporal')
                log_probs.append(torch.log(edge_prob))
            else:
                log_probs.append(torch.log(1 - edge_prob))
                    
        return torch.sum(torch.stack(log_probs))
    
    def construct_connection(self,
                             adj_matrix: torch.Tensor,
                             agent_info_selected):
        """
        Write Agent→Agent edges based on adj_matrix only.
        Decision node connections are handled uniformly during execution.
        """
        self.clear_spatial_connection()

        id_list = [info[0] for info in agent_info_selected]
        N = adj_matrix.size(0)       
        
        assert N == len(id_list), "adj and agent_info mismatch"

        for i in range(N):
            src = self.nodes[id_list[i]]
            for j in range(i + 1, N):
                if adj_matrix[i, j] == 1:
                    src.add_successor(self.nodes[id_list[j]], 'spatial')

        # Record active nodes
        self.active_nodes = set(id_list)

    def deploy_llm_for_agents(self, agent_info_selected,decision_llm_profile=None):
        """
        Bind corresponding LLM to each node based on agent_info_selected.
        """
        agent_llm_profiles = []
        for node_id, profile_dict, *_ in agent_info_selected:
            self.nodes[node_id].llm.model_dict = profile_dict
            agent_llm_profiles.append(profile_dict)

        # Decision node uses the last profile (or can be fixed to high performance)
        if decision_llm_profile is None:
            self.decision_node.llm.model_dict = agent_llm_profiles[-1]
            self.assigned_llms = agent_llm_profiles + [agent_llm_profiles[-1]]
        else:
            if type(decision_llm_profile)==tuple:
                decision_llm_profile=decision_llm_profile[0]
            self.decision_node.llm.model_dict = decision_llm_profile
            self.assigned_llms = agent_llm_profiles + [decision_llm_profile]

            

    async def arun(self,
                   input: Dict[str, str],
                   num_round: int = 1,
                   max_tries: int = 1,
                   max_time: int = 600) -> List[Any]:
        """Returns (answers, logp, total_cost, arun_time, wall_time, len_penalty)"""
        task_id=gen4()
        logger.info(f"In async arun {task_id}")
        wall_start = perf_counter()
        
        # Preparation phase
        t0 = perf_counter()
        agent_info, logp, len_penalty = self.prepare_graph(num_round, input['task'])
        # Event-driven execution of active agents
        total_cost: float = 0.0
        indeg   = {nid: len(self.nodes[nid].spatial_predecessors) for nid in self.active_nodes}
        ready   = [nid for nid, d in indeg.items() if d == 0]
        running_tasks: set[asyncio.Task] = set()
        critical: Dict[str, float] = {}
        prepare_time = perf_counter() - t0

        async def _run_node(nid: str,task_id='0000'):
            #logger.info(f"Start async _run_node {nid}-{task_id}")
            nonlocal total_cost
            node_start = perf_counter()
            out, cost, used = await self.nodes[nid].async_execute(
                input, max_tries=max_tries, max_time=max_time
            )
            wall_used = used if (used and used > 0) else perf_counter() - node_start
            await_async_execute_time=perf_counter()
            total_cost += cost

            # Unlock successors
            for succ in self.nodes[nid].spatial_successors:
                if succ.id in indeg:
                    indeg[succ.id] -= 1
                    if indeg[succ.id] == 0:
                        ready.append(succ.id)

            # Critical path DP (after unlocking to avoid underestimating parallel segments)
            pred_crit = max(
                (critical.get(pred.id, 0.0)
                 for pred in self.nodes[nid].spatial_predecessors),
                default=0.0,
            )
            critical[nid] = wall_used + pred_crit
            #logger.info(f"_run_node time info of {nid}-{task_id}:  wall {await_async_execute_time - node_start:.3f}s, Used {used:.3f}s, others {perf_counter()-await_async_execute_time}")
            return f'{nid}-{task_id}'
            
        dag_start = perf_counter()
        time_counter1=0
        time_counter2=0
        await_time_counter=0
        while ready or running_tasks:
            # Start all ready nodes
            t0=perf_counter()
            while ready:
                nid = ready.pop()

                tasks=asyncio.create_task(_run_node(nid,task_id))
                running_tasks.add(tasks)
            t2=perf_counter()
            time_counter1+=t2-t0
            if running_tasks:
                t2=perf_counter()
                done, _ = await asyncio.wait(
                    running_tasks, return_when=asyncio.FIRST_COMPLETED
                )
                
                t1=perf_counter()
                await_time_counter+=t1-t2
                # Release completed tasks
                for t in done:
                    try:
                        finished_nid=t.result()
                    except Exception:
                        logger.exception("Node task raised")

                # Remove references for GC
                running_tasks.difference_update(done)
                time_counter2+=perf_counter()-t1

        # Cancel and wait for remaining tasks in case of exceptions
        dag_wall2=perf_counter()
        
        for t in running_tasks:
            t.cancel()
        if running_tasks:
            await asyncio.gather(*running_tasks, return_exceptions=True)

        dag_time = max(critical.values(), default=0.0)
        # Decision node
        dec_start = perf_counter()
        self.connect_decision_node_with_id([info[0] for info in agent_info])
        _, dec_cost, dec_used = await self.decision_node.async_execute(input)
        answers   = self.decision_node.outputs or ["No answer"]
        dec_time   = dec_used if (dec_used and dec_used > 0) else perf_counter() - dec_start
        total_cost += dec_cost
        
        
        # Summary
        
        logger.info(f"Task {task_id} info : prepare {prepare_time}s, DAG {dag_time}s, DEC {dec_time}s,")

        if prepare_time> 1:
            logger.info('Blocking detected')
            logger.info('Blocking detected')
            if prepare_time > 300:
                logger.info('Blocking time too long, terminating process')
                1/0

        prepare_time=min(prepare_time,0.1)
        arun_time = prepare_time + dag_time + dec_time
        wall_time = perf_counter() - wall_start
        
        
        loop = asyncio.get_running_loop()
        tasks = asyncio.all_tasks(loop)
        #logger.info(f'Show tasks info {len(tasks)}')
        #time.sleep(4)


        return answers, logp, total_cost, arun_time, wall_time, len_penalty

    async def _execute_with_retries(self, node, input, max_tries, timeout):
        tries = 0
        while tries < max_tries:
            try:
                result = await asyncio.wait_for(node.async_execute(input), timeout=timeout)
                return result  # (output, cost, running_time)
            except Exception as e:
                print(f"[Retry {tries+1}/{max_tries}] Error executing {node.role} node {node.id} : {e}")
                tries += 1
        raise RuntimeError(f"Node {node.id} failed after {max_tries} attempts.")

    
    def update_memory(self):
        for id,node in self.nodes.items():
            node.update_memory()
    
    def check_cycle(self, new_node, target_nodes):
        #t=list(target_nodes)
        if new_node in target_nodes:
            #print( new_node.id, t[0].id, 'in C')
            return True
        for successor in new_node.spatial_successors:
            if self.check_cycle(successor, target_nodes):
                #print( successor.id,t[0].id, 'in C')
                return True
        return False

    def update_masks(self, pruning_rate: float) -> torch.Tensor:
        print("Updating spatial / temporal:",self.optimized_spatial,self.optimized_temporal)
        new_spatial_masks=copy.deepcopy(self.spatial_masks)
        new_temporal_masks=copy.deepcopy(self.temporal_masks)
        if self.optimized_spatial:
            num_edges = (self.spatial_masks > 0).sum()
            num_masks = (self.spatial_masks == 0).sum()
            prune_num_edges = torch.round(num_edges*pruning_rate) if torch.round(num_edges*pruning_rate)>0 else 1
            _edge_logits = self.spatial_logits.clone()
            min_edge_logit = _edge_logits.min()
            _edge_logits[self.spatial_masks == 0] = min_edge_logit - 1.0
            sorted_edges_idx = torch.argsort(_edge_logits)
            prune_idx = sorted_edges_idx[:int(prune_num_edges + num_masks)]
            new_spatial_masks[prune_idx] = 0
            self.old_spatial_masks=self.spatial_masks
            self.spatial_masks=new_spatial_masks
        if self.optimized_temporal:
            num_edges = (self.temporal_masks > 0).sum()
            num_masks = (self.temporal_masks == 0).sum()
            prune_num_edges = torch.round(num_edges*pruning_rate) if torch.round(num_edges*pruning_rate)>0 else 1
            _edge_logits = self.temporal_logits.clone()
            min_edge_logit = _edge_logits.min()
            _edge_logits[self.temporal_masks == 0] = min_edge_logit - 1.0
            sorted_edges_idx = torch.argsort(_edge_logits)
            prune_idx = sorted_edges_idx[:int(prune_num_edges + num_masks)]
            new_temporal_masks[prune_idx] = 0
            self.old_temporal_masks=self.temporal_masks
            self.temporal_masks=new_temporal_masks
        return new_spatial_masks, new_temporal_masks
    
    def fixed_agent(self,rate=0.3):
        tensor_data = self.agent_logits.data
        flat_data = tensor_data.view(-1)
        num_elements = flat_data.numel()
        cutoff = int(num_elements * rate)
        
        _, sorted_indices = torch.sort(flat_data)
        
        assigned_llms = [9] * num_elements
        for idx in sorted_indices[:cutoff]:
            assigned_llms[idx] = 3
        self.assigned_llms=assigned_llms

        return self.assigned_llms

    def connect_decision_node_with_id(self, active_ids):
        """
        Connect only nodes in active_ids to the decision node.
        """
        for nid in active_ids:
            self.nodes[nid].add_successor(self.decision_node)    
        

    def connect_decision_node(self):
        print("connect simple")
        print(self.decision_node.spatial_predecessors)
        for node_id in self.nodes.keys():
            print(node_id)
            self.nodes[node_id].add_successor(self.decision_node)
        print(self.decision_node.spatial_predecessors)
        print('connection_finish')    
    
    def get_masks(self):
        return self.spatial_masks, self.temporal_masks    
    
    def show(self):
        #return
        print("------------show graph------------")        
        print('Spatial_ADJ')
        print(self.spatial_adj_matrix)
        #print(self.spatial_logits)
        print('Temporal_ADJ')
        print(self.temporal_adj_matrix)
        #print(self.temporal_logits)
        print('Agent applied')
        assigned_llm_names=[profile['Name'] for profile in self.assigned_llms]
        print(assigned_llm_names)
        """
        [i,j] represents node i sending information to node j.
        The index in assigned_llm represents the LLM used by the corresponding node.
        """
        
