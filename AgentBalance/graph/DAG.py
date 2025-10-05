from AgentBalance.modules.Encoder import Encoder,load_reg_head_sequential,load_DP
from AgentBalance.llm.llm_profile import llm_profile,profile_with_thinking_model,get_info_profiles,replace_with_profiles
import torch
from torch.distributions import Categorical,RelaxedBernoulli
import torch.nn as nn
from torch.distributions.relaxed_categorical import RelaxedOneHotCategorical
from loguru import logger
import copy
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.relaxed_bernoulli import RelaxedBernoulli
from torch.distributions.bernoulli import Bernoulli
import math
import random
from time import perf_counter
import os
import torch, time, json, traceback
import uuid
import torch.distributions as D
from typing import Any, Dict, List, Tuple, Sequence, Optional

class DAGBuilder:
    def __init__(self, nodes,decision_nodes=None,dataset_name=None, version=0):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.version = version
        self.init_encoder()   
        self.potential_nodes=nodes 
        self.decision_nodes=decision_nodes
        self.load_node_embeddings()
        
        self.llm_profiles=profile_with_thinking_model
        task_type=get_tasktype(dataset_name)
        logger.info('Get pool 1')
        pools,profile1=get_info_profiles(task_type,profile_id=1)

        pools=replace_with_profiles(pools,profile1)
        
        logger.info('Get pool 2')
        pools2,profile2=get_info_profiles(task_type,profile_id=2)

        pools2=replace_with_profiles(pools2,profile2)
        
        logger.info('Get pool 3')
        pools3,profile3=get_info_profiles(task_type,profile_id=3)

        pools3=replace_with_profiles(pools3,profile3)
        
        pools_list1 = list(pools.values())
        pools_list2 = list(pools2.values())
        pools_list3 = list(pools3.values())
        pool_info=[pools_list1,pools_list2,pools_list3]
        self.llm_profiles=profile2
        
        
        self.load_llm_embeddings()
        
        self.llm_pool=pools_list1
        self.id=str(uuid.uuid4())[:7]
            
        self.diffP=load_DP(device=self.device)

        self.allocator = ResourceAllocator(llm_embeddings=self.llm_embeddings,llm_profiles=self.llm_profiles,pool_info=pool_info).to(self.device)
        self.selector = LLMSelector(node_embeddings=self.node_embeddings).to(self.device)
        self.manager = AgentManager().to(self.device)
        self.generator = TopologyGenerator().to(self.device)
        
        # Agent Representation Learning
        self.agent_embedding_generator = EmbeddingGenerator(
            input_dim=768,
            output_dim=256,
            device=self.device
        )
        
        return
    
    def init_encoder(self):
        # Initialize encoders without fine-tuning
        self.pure_encoder = Encoder().to(self.device)
        self.input_encoder=self.pure_encoder
        self.role_encoder=self.pure_encoder
        self.llm_encoder=self.pure_encoder
    
    def load_node_embeddings(self):
        node_embeddings=[]
        for node_id in self.potential_nodes:
            node_embeddings.append((node_id,self.role_encoder(self.potential_nodes[node_id].role)))
        self.node_embeddings=node_embeddings
        
    def load_llm_embeddings(self):
        llm_embeddings=[]
        for llm in self.llm_profiles:
            llm_info=process_profile(llm)
            cat_llm_info=llm_info[0]+' '+llm_info[1]+' '+llm_info[2]
            
            llm_embeddings.append((llm['Name'],self.llm_encoder(llm_info[0]),self.llm_encoder(llm_info[1]),self.llm_encoder(llm_info[2]))) 
        
        self.llm_embeddings=llm_embeddings
    
    def construct_dag(self, input_query):
        t0=perf_counter()
        question_embedding=self.input_encoder(input_query).to(self.device)
        t1=perf_counter()
        
        diff=self.diffP([input_query])
        
        # Step 1: Select LLM pool based on question difficulty
        llm_pool, difficulty, allocate_log_prob, decision_profile=self.allocate_resource(question_embedding,d=diff)

        logger.info(f"Finish allocating with llm pool{[llm[0]['Name']+'::'+str(llm[0]['enable_thinking']) for llm in llm_pool]}")
        t2=perf_counter()
        
        # Step 2: Assign LLMs to each node from the selected pool
        agent_info, log_llm_prob=self.get_node_llm(question_embedding, llm_pool)
        print("Assigned LLMs to agents")
        t3=perf_counter()

        # Generate unified embeddings for heterogeneous agents
        enhanced_agent_info = self.agent_embedding_generator(question_embedding, agent_info)
        print(f"Generated enhanced agent info with {len(enhanced_agent_info)} agents")
        t3_5=perf_counter()
        
        # Step 3: Select agents and define their ordering
        agent_info_selected, log_gate_prob, log_rank_prob=self.manage_agents(question_embedding, enhanced_agent_info, difficulty)
        table=self.summarize_agents(agent_info_selected)
        print(table)
        t4=perf_counter()
        
        # Step 4: Generate topology based on agent information
        adj, log_topo_prob, len_penalty = self.generate_topology(question_embedding, agent_info_selected)
        print(f"Get topologys:\n {adj}")
        t5=perf_counter()
        total_logprob=allocate_log_prob+log_llm_prob+log_gate_prob+log_rank_prob+log_topo_prob
        return agent_info_selected, adj, total_logprob , len_penalty, decision_profile
    
    def allocate_resource(self,question_embedding,d):

        return self.allocator(question_embedding,d=d)

    def get_node_llm(self,question_embedding, llm_pool):

        agent_info, log_prob=self.selector(question_embedding, llm_pool)

        return agent_info, log_prob
    
    def manage_agents(self,question_embedding, agent_info,difficulty):

        return self.manager(question_embedding, agent_info,difficulty)
        
    def generate_topology(self,question_embedding, agent_info):

        return self.generator(question_embedding, agent_info)
    
    def to_train(self):
        self.manager.train()
        self.generator.train()
        self.allocator.train()    
        self.selector.train()
        logger.info("DAG Construtor to train")
    
    def to_eval(self):
        self.manager.eval()
        self.generator.eval()
        self.allocator.eval()    
        self.selector.eval()
        logger.info("DAG Construtor to eval")
    
    def summarize_agents(self, agent_info_selected, max_len: int = 60) -> str:
        """
        Generate formatted table showing agent ID, role, and LLM
        """
        # Collect three columns of content
        rows = []
        for node_id, profile, *_ in agent_info_selected:
            role_line = self.potential_nodes[node_id].role.splitlines()[0][:max_len]
            llm_name = profile["Name"]
            rows.append([str(node_id), role_line, llm_name])

        # Headers
        headers = ["Node ID", "Agent Role (truncated)", "LLM Backbone"]

        # Calculate column widths
        col_widths = [
            max(len(headers[0]), max(len(r[0]) for r in rows)),
            max(len(headers[1]), max(len(r[1]) for r in rows)),
            max(len(headers[2]), max(len(r[2]) for r in rows)),
        ]

        # Format string
        line_fmt = "| {{:<{w0}}} | {{:<{w1}}} | {{:<{w2}}} |".format(
            w0=col_widths[0], w1=col_widths[1], w2=col_widths[2]
        )

        # Header and divider
        header = line_fmt.format(*headers)
        divider = "|-" + "-|-".join("-" * w for w in col_widths) + "-|"

        # Data rows
        body = "\n".join(
            line_fmt.format(*row) for row in rows
        )

        return "\n".join([header, divider, body])

def process_profile(profile):
    des=profile['Name'] + ' : ' + profile['Description']
    cost_des=profile['cost_description']
    type_des=profile['type_description']
    res=[des,cost_des,type_des]

    return res

class ResourceAllocator(nn.Module):
    def __init__(
        self,
        *,
        llm_profiles: List[Dict[str, Any]],
        llm_embeddings: Optional[List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
        input_dim: int = 768,
        hidden_dim: int = 32,
        sem_dim: int = 64,
        temperature: float = 1.5,
        tau_deficit: float = 3.0,
        pref_idx: Optional[int] = None,
        pref_strength: float = 0.2,
        device=None,
        pool_info=None,
        debug: bool = False,
        version: int = 0,
    ) -> None:
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.debug = debug
        self.temperature = float(temperature)
        self.tau_deficit = float(tau_deficit)
        self.pref_idx = pref_idx
        self.pref_strength = float(pref_strength)
        self.version = version

        # Difficulty prediction head
        self.query_encoder = nn.Linear(input_dim, hidden_dim)
        self.diff_scale = nn.Parameter(torch.tensor(3.0))

        # Pool metadata
        self.llm_profiles = llm_profiles
        self.llm_embeddings = llm_embeddings or []
        
        # Build name to embedding mapping for three embeddings
        self._name2embed: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        emb_dim = None
        for name, type_emb, cost_emb, desc_emb in self.llm_embeddings:
            if type_emb is None or cost_emb is None or desc_emb is None:
                continue
            self._name2embed[name] = (type_emb.view(-1).to(self.device), 
                                     cost_emb.view(-1).to(self.device), 
                                     desc_emb.view(-1).to(self.device))
            emb_dim = emb_dim or type_emb.view(-1).shape[-1]
        self._emb_dim = emb_dim or hidden_dim
        self.pool_info=pool_info
        
        if pool_info==None:
            logger.info("Apply testing llm pools")
            pool_small  = [llm_profiles[4]]
            pool_mid    = [llm_profiles[2]]
            pool_large  = [llm_profiles[0]]
            self.llm_pools: List[List[Dict[str, Any]]] = [pool_small, pool_mid, pool_large]
        else:
            llm_pools=pool_info[0]
            self.llm_pools=llm_pools
            logger.info('Shuffle pool list')
            rows = len(llm_pools)
            cols = len(llm_pools[0])
            flattened = [item for row in llm_pools for item in row]
            random.shuffle(flattened)
            self.shuffled_llm_pools = [flattened[i * cols:(i + 1) * cols] for i in range(rows)]
        self.P = len(self.llm_pools)


        # Pre-compute pool embeddings using description embeddings
        pool_embs = []
        for pool in self.pool_info[1]:
            vecs = []
            for p in pool:
                if p["Name"] in self._name2embed:
                    desc_emb, _, _ = self._name2embed[p["Name"]]
                    vecs.append(desc_emb)
                else:
                    vecs.append(torch.zeros(self._emb_dim, device=self.device))
            
            if vecs:
                pool_embs.append(torch.stack(vecs).mean(0))
            else:
                pool_embs.append(torch.zeros(self._emb_dim, device=self.device))

        self.register_buffer("pool_embs", torch.stack(pool_embs))

        # Semantic projection layers
        self.q_proj = nn.Linear(hidden_dim, sem_dim)
        self.pool_proj = nn.Linear(self._emb_dim, sem_dim, bias=False)
        self.gamma_sim = nn.Parameter(torch.tensor(1.0))

        # Monotone ability and cost parameters
        init = torch.linspace(0.1, 1.0, self.P)
        self.theta_a = nn.Parameter(init.clone())
        self.theta_c = nn.Parameter(init.clone())
        
        self.register_buffer("_d_mean", torch.zeros(1))
        self.register_buffer("_d_scale", torch.ones(1))
        self._d_momentum = 0.01
        
        # Pool-to-ability mapping
        self.pool2ability = nn.Linear(self._emb_dim, 1, bias=True)
        nn.init.uniform_(self.pool2ability.weight,   -0.2, 0.2)
        nn.init.uniform_(self.pool2ability.bias,      0.0, 0.2)
        
        self.delta_a = nn.Parameter(torch.ones(self.P) * 0.3)
        
        # Global cost weight
        self.w_cost = nn.Parameter(torch.tensor(-2.3025851))
        
        self.pool_list=[]
        
    def forward(
        self,
        query_embedding: torch.Tensor,
        d: torch.Tensor,
        *_,
        **kwargs,
    ):
        
        # Prepare difficulty tensor and apply pool preference bias
        d = torch.as_tensor(d, dtype=torch.float32, device=self.device)
        if d.dim() == 0:
            d = d.unsqueeze(0)
        if (d.min() < 0) or (d.max() > 1):
            d = torch.sigmoid(d)

        P = self.P
        B = d.size(0)

        # Apply preference constraints
        max_allowed = P - 1 if (self.pref_idx is None) else int(min(max(self.pref_idx, 0), P - 1))
        s = float(max(0.0, min(1.0, self.pref_strength)))
        if self.training:
            d_eff = d + s * 1
        else:
            d_eff =  d + s * 1.0
        logger.info(f"Difficulty d(raw)={d}, d(eff after pref)={d_eff}, "
                    f"pref_idx(max_allowed)={max_allowed}, pref_strength={s}")

        # Cost curve (strictly monotonic)
        inc_c     = F.softplus(self.theta_c)
        cost_norm = torch.cumsum(inc_c, dim=0) / inc_c.sum().clamp(min=1e-6)
        alpha     = F.softplus(self.w_cost)

        # Ability-cost tradeoff weights
        abil_logits = self.pool2ability(self.pool_embs).squeeze(-1)
        logits      = abil_logits - alpha * cost_norm

        # Apply cap to logits: forbid pools beyond max_allowed
        if max_allowed < P - 1:
            mask = torch.ones_like(logits, dtype=torch.bool, device=self.device)
            mask[max_allowed + 1:] = False
            logits_cap = torch.full_like(logits, -1e9)
            logits_cap[mask] = logits[mask]
        else:
            logits_cap = logits

        # Compute weights and thresholds
        w        = torch.softmax(logits_cap, dim=-1)
        eps      = 0.05
        thr_eff  = eps + (1 - 2 * eps) * torch.cumsum(w, dim=0)
        edges    = thr_eff[:-1]

        logger.info(f"thr_eff(after cap)={thr_eff}, cost_norm={cost_norm}, alpha={float(alpha):.4f}")
        if P == 1:
            logger.info("[RA] hard edges (after cap): pool0: [0, 1]")
        else:
            e = edges.detach().cpu().tolist()
            parts = []
            for i in range(max_allowed + 1):
                l = 0.0 if i == 0 else e[i - 1]
                r = 1.0 if i == max_allowed else e[i]
                parts.append(f"pool{i}:[{l:.4f},{r:.4f}{')' if i < max_allowed else ']'}")
            logger.info("[RA] hard edges (after cap): " + " | ".join(parts))

        # Construct bucket probabilities for training
        if P == 1:
            g_cap = torch.ones(B, 1, device=self.device)
        else:
            if max_allowed == 0:
                g_cap = torch.ones(B, 1, device=self.device)
            else:
                edges_cap = edges[:max_allowed]
                K = float(self.tau_deficit)
                c = torch.sigmoid(K * (d_eff.unsqueeze(-1) - edges_cap.unsqueeze(0)))
                g_first = 1.0 - c[:, :1]
                g_mid   = c[:, :-1] - c[:, 1:] if c.size(1) > 1 else None
                g_last  = c[:, -1:]
                g_cap = torch.cat([g_first, g_mid, g_last], dim=-1) if g_mid is not None \
                        else torch.cat([g_first, g_last], dim=-1)
                g_cap = g_cap.clamp_min(1e-8)

        # Extend to length P for consistency
        if max_allowed < P - 1:
            g = torch.zeros(B, P, device=self.device)
            g[:, :max_allowed + 1] = g_cap
        else:
            g = g_cap if P == 1 else g_cap

        ent = -(g[:, :max_allowed + 1] * (g[:, :max_allowed + 1] + 1e-8).log()).sum(dim=-1).mean().item()
        logger.info(f"[RA] bucket_probs g(after cap)={g}, entropy≈{ent:.3f}")

        # Selection strategy: Train=sampling, Eval=hard threshold
        if self.training:
            if self.version == 1:
                logger.info("Version 1: Random pool selection")
                uniform_probs = torch.zeros(P, device=self.device)
                uniform_probs[:max_allowed + 1] = 1.0 / (max_allowed + 1)
                probs = uniform_probs
            else:
                probs = g[0] if B == 1 else g
            
            dist  = D.Categorical(probs=probs)
            idx_t = dist.sample()
            idx   = int(idx_t.item() if B == 1 else idx_t[0].item())
            
            if self.version == 1:
                log_prob = torch.zeros((), device=self.device)
            else:
                log_prob = dist.log_prob(idx_t)
                if B > 1:
                    log_prob = log_prob[0]
            
            logger.info(f"[RA-train] sampled idx={idx} probs={probs.detach().cpu().tolist()}")
        else:
            if self.version == 1:
                logger.info("Version 1: Random pool selection")
                uniform_probs = torch.zeros(P, device=self.device)
                uniform_probs[:max_allowed + 1] = 1.0 / (max_allowed + 1)
                dist = D.Categorical(probs=uniform_probs)
                idx_t = dist.sample()
                idx = int(idx_t.item())
                log_prob = torch.zeros((), device=self.device)
                logger.info(f"[RA-eval-version1] uniformly sampled idx={idx}")
            else:
                d_s = float(d_eff.squeeze(0).item())
                idx = None
                if max_allowed == 0:
                    idx = 0
                else:
                    e_list = edges[:max_allowed].detach().cpu().tolist()
                    for k, t in enumerate(e_list):
                        if d_s < t:
                            idx = k
                            break
                    if idx is None:
                        idx = max_allowed
                log_prob = torch.zeros((), device=self.device)
                logger.info(f"[RA-eval] hard select idx={idx} (after cap), d_eff={d_s:.4f}")

        # Assemble return values
        pool_profiles = self.llm_pools[idx]
        self.record_pool((idx, float(d_eff.squeeze(0).item())))
        
        # Return format consistent with DAGbuilder llm_embeddings
        llm_pool = []
        for p in pool_profiles:
            llm_name = p["Name"]
            
            if llm_name in self._name2embed:
                desc_emb, cost_emb, type_emb = self._name2embed[llm_name]
            else:
                logger.warning(f"LLM {llm_name} not found in _name2embed, using default embeddings")
                default_emb = torch.zeros(self._emb_dim, device=self.device)
                desc_emb = cost_emb = type_emb = default_emb
            
            llm_pool.append((p, desc_emb, cost_emb, type_emb))

        decision_profile = self.llm_profiles[4] if len(self.llm_profiles) > 4 else pool_profiles[-1]
        return llm_pool, d_eff.detach(), log_prob, decision_profile

    # convenience
    def search_with_name(self, name: str):
        return self._name2embed.get(name, None)
    
    def set_step(self, step: int):
        return
    
    def record_pool(self,pool_id):
        self.pool_list.append(pool_id)

class LLMSelector(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=32,
                 tau: float = 0.6,
                 epsilon: float = 1,
                 device=None, node_embeddings=None,
                 eps: float = 1e-6, scale: float = 2.0, k=3,
                 version: int = 0):
        super().__init__()
        # Encoder layers with gated fusion
        self.llm_encoder  = nn.Linear(input_dim+hidden_dim, 3 * hidden_dim)
        self.role_encoder = nn.Linear(input_dim, hidden_dim)
        self.query_proj   = nn.Linear(input_dim, hidden_dim)
        self.fusion_layer = nn.Linear(2 * input_dim, hidden_dim)
        
        # Gated fusion weights
        self.gate_logits = nn.Parameter(torch.tensor([0.5, 0.2, 0.3]))
        
        # Global LLM Pool context integration
        self.global_llm_context = GlobalLLMContext(
            input_dim=input_dim,
            device=device
        )
        
        self.k         = k
        self.tau      = tau
        self.epsilon  = epsilon
        self.eps      = eps
        self.scale    = scale
        self.device   = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.node_embeddings = node_embeddings or []
        self.version = version

    # ---------- util ----------
    @staticmethod
    def _min_max_norm(x: torch.Tensor, eps=1e-6, scale=2.0):
        x_min, x_max = x.min(), x.max()
        if torch.abs(x_max - x_min) < eps:
            return torch.zeros_like(x)
        return (x - x_min) / (x_max - x_min + eps) * 2 * scale - scale

    # ---------- forward ----------
    def forward(self, query_emb: torch.Tensor, llm_pool):
        # Extract global LLM Pool context
        global_context = self.global_llm_context(llm_pool)
        
        # Encode LLMs with gated fusion
        enc_llm, profiles, raw_list = [], [], []
        
        gate_weights = torch.softmax(self.gate_logits, dim=0)
        
        for prof, desc_emb, cost_emb, type_emb in llm_pool:
            # Fuse cost and type embeddings
            cost_type_emb = torch.cat([cost_emb,  type_emb], dim=-1)
            cost_type_emb=self.fusion_layer(cost_type_emb.to(self.device))
            fused_emb = torch.cat([desc_emb, cost_type_emb], dim=-1)
            
            # Encode fused embedding
            encoded_emb = self.llm_encoder(fused_emb.to(self.device))
            
            enc_llm.append(encoded_emb)
            profiles.append(prof)
            raw_list.append((desc_emb, cost_emb, type_emb))
            
        enc_llm = torch.stack(enc_llm)

        # Encode query
        q_vec = self.query_proj(query_emb).to(self.device)

        # Compute score matrix with global context
        cat_mat = torch.stack([
            torch.cat([self.role_encoder(nr.to(self.device)), q_vec, global_context.squeeze(0)], -1)
            for _, nr in self.node_embeddings
        ])
        raw_scores = cat_mat @ enc_llm.T
        norm_scores = self._min_max_norm(raw_scores, self.eps, self.scale)
        
        if self.version == 2:
            logger.info("Version 2: Random matching")
            norm_scores = torch.ones_like(norm_scores)
           
        # Apply temperature scaling
        if self.training:
            probs_full = torch.softmax(norm_scores / 1, dim=1)
        else:
            probs_full = torch.softmax(norm_scores / self.tau, dim=1)

        # Top-k masking for evaluation
        if self.training:
            probs_mat = probs_full
        else:
            topk_val, topk_idx = torch.topk(probs_full, k=min(self.k, probs_full.size(1)), dim=1)
            mask = torch.zeros_like(probs_full).scatter_(1, topk_idx, 1.0)
            probs_mat = probs_full * mask
            probs_mat = probs_mat / probs_mat.sum(dim=1, keepdim=True)

        # Sample or greedy selection
        agent_info, log_prob = [], torch.zeros(1, device=self.device)

        for (node_id, node_raw), probs in zip(self.node_embeddings, probs_mat):
            if self.training or random.random() < self.epsilon:
                idx = Categorical(probs).sample()
                log_prob += torch.log(probs[idx] + 1e-9)
            else:
                idx = torch.argmax(probs)

            desc_emb, cost_emb, type_emb = raw_list[idx]
            agent_info.append(
                (node_id, profiles[idx], node_raw, (desc_emb, cost_emb, type_emb))
            )
        if self.version==2:
            log_prob = torch.zeros((), device=self.device)

        return agent_info, log_prob

class GlobalLLMContext(nn.Module):
    """Minimal global LLM Pool context extraction module"""
    def __init__(self, input_dim=768, device=None):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Single linear layer for minimal parameters
        self.global_proj = nn.Linear(3*input_dim, 32, device=self.device)
    
    def forward(self, llm_pool):
        """Extract global LLM Pool context information"""
        if not llm_pool:
            return torch.zeros(1, 32, device=self.device)
        
        # Compute mean of all embeddings
        all_embeddings = []
        for prof, desc_emb, cost_emb, type_emb in llm_pool:
            avg_emb = torch.cat([desc_emb, cost_emb, type_emb], dim=-1)
            all_embeddings.append(avg_emb)
        
        all_embeddings = torch.stack(all_embeddings)
        global_mean = all_embeddings.mean(dim=0, keepdim=True)
        
        global_context = self.global_proj(global_mean)
        
        return global_context

class AgentManager(nn.Module):
    def __init__(self, input_dim=256, hidden_dim=32, gate_tau=0.5,
                min_keep=2, scale_base=1.5, device=None,
                version: int = 0):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tau        = gate_tau
        self.min_keep   = min_keep
        self.scale_base = scale_base

        # Project unified embeddings to hidden dimension
        self.dim_proj = nn.Linear(input_dim, hidden_dim, device=self.device)
        self.hidden_dim=hidden_dim
        self.version = version
        
        # Gate MLP for agent selection
        self.gate_mlp_2h = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, 64, device=self.device),
            nn.ReLU(),
            nn.Linear(64, 1, device=self.device)
        )

    # ------------------------------------------------------------
    @staticmethod
    def _min_max_norm(x: torch.Tensor, eps: float = 1e-6, scale: float = 1.5):
        """batch min‑max → [‑scale, +scale]"""
        x_min = x.min()
        x_max = x.max()
        norm  = (x - x_min) / (x_max - x_min + eps)  # [0,1]
        return norm * 2*scale - scale

    # ------------------------------------------------------------
    def forward(self, query_emb: torch.Tensor, enhanced_agent_info, difficulty=None):
        if self.version == 4:
            logger.info("Version 4: No Agent Removing")
            selected_agents = enhanced_agent_info
            log_prob = torch.ones((), device=self.device)
            return selected_agents, log_prob, 0
        
        # Process unified embeddings
        feats = []
        llm_feats = []
        for _, _, _, unified_emb in enhanced_agent_info:
            unified_h = self.dim_proj(unified_emb.to(self.device))
            feats.append(unified_h)
            llm_feats.append(unified_h)
            
        feats = torch.stack(feats)
        
        # Compute global context
        llm_feats = torch.stack(llm_feats)
        global_ctx = llm_feats.mean(dim=0, keepdim=True)
        global_ctx = global_ctx.repeat(feats.size(0), 1)

        # Concatenate features and global context
        feats_cat = torch.cat([feats, global_ctx], dim=-1)

        # Compute gate logits
        raw_logits = self.gate_mlp_2h(feats_cat).squeeze(-1)

        # Dynamic scaling based on batch std
        std_agent = raw_logits.std(dim=0).mean() 
        scale = torch.clamp(std_agent * self.scale_base, 0.8, 2.0)
        logits = self._min_max_norm(raw_logits, scale=scale)

        # Gumbel-Sigmoid for differentiable selection
        if self.training:
            g_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-9))
            gate_prob = torch.sigmoid((logits + g_noise) / self.tau)
            gate_hard = (gate_prob > 0.5).float().detach() + gate_prob - gate_prob.detach()
        else:
            tau_eval = self.tau * 0.2
            g_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-9))
            gate_prob = torch.sigmoid((logits + g_noise) / tau_eval)
            gate_hard = (gate_prob > 0.5).float()

        if self.training:
            bern = RelaxedBernoulli(torch.tensor(self.tau, device=self.device), logits=logits)
            log_prob_gate = bern.log_prob(gate_prob).sum()
        else:
            log_prob_gate = torch.tensor(0.0, device=self.device)

        kept_idx = [i for i,p in enumerate(gate_hard) if p > 0.5]
        if len(kept_idx) < self.min_keep:
            topk = torch.topk(gate_prob, self.min_keep).indices.tolist()
            kept_idx = list(set(kept_idx) | set(topk))

        new_agent_info = [enhanced_agent_info[i] for i in kept_idx]
        return new_agent_info, log_prob_gate, 0

#from torch.distributions import RelaxedBernoulli, Bernoulli

class TopologyGenerator(nn.Module):
    """
    Standard TopologyGenerator using unified_emb for topology construction
    """
    def __init__(self,
                 hidden_dim: int = 32,
                 tau: float = 0.5,
                 scale_base: float = 1.5,
                 L_max: int = 0,
                 delta: float = 0.05,
                 device=None,
                 input_dim=256,
                 version: int = 0):
        super().__init__()
        self.device      = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_dim  = hidden_dim
        self.tau         = tau
        self.scale_base  = scale_base
        self.L_max       = L_max
        self.delta       = delta
        self.input_dim   = input_dim

        # Project unified embeddings to hidden dimension
        self.dim_proj = nn.Linear(input_dim, hidden_dim, device=self.device)
        
        # Layer normalization and MLP for L_max prediction
        self.ln          = nn.LayerNorm(hidden_dim, device=self.device)
        self.lmax_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, device=self.device),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1, device=self.device)
        )
        self.lmax_head  = nn.Linear(hidden_dim, 1, device=self.device)
        self.tau_lmax   = 1.0
        self.version = version

    # ------------------------------------------------------------
    @staticmethod
    def _min_max_norm(x: torch.Tensor, eps: float = 1e-6, scale: float = 1.5):
        """batch min-max → [-scale,+scale]"""
        x_min = x.min()
        x_max = x.max()
        norm  = (x - x_min) / (x_max - x_min + eps)
        return norm * 2 * scale - scale

    # ------------------------------------------------------------
    def forward(self, query_emb: torch.Tensor, enhanced_agent_info):
        if self.version == 5:
            logger.info("Version 5: No pruning")
            N = len(enhanced_agent_info)
            # Create upper triangular matrix (including diagonal)
            adj = torch.triu(torch.ones(N, N, device=self.device), diagonal=0)
            log_prob = torch.zeros((), device=self.device)
            len_pen = torch.tensor(0.0, device=self.device)
            return adj, log_prob, len_pen
        
        # Process unified embeddings for topology construction
        agent_embs = []
        for _, _, _, unified_emb in enhanced_agent_info:
            agent_h = self.dim_proj(unified_emb.to(self.device))
            agent_embs.append(agent_h)
        
        agent_embs = torch.stack(agent_embs)
        
        # Apply layer normalization
        node_ctx = self.ln(agent_embs)

        # Compute dot-product scores
        raw_logits = (node_ctx.unsqueeze(1) * node_ctx.unsqueeze(0)).sum(-1) \
                     / float(self.hidden_dim) ** 0.5
        
        # Dynamic min-max normalization
        std_agent = raw_logits.std(dim=0).mean()
        scale = torch.clamp(std_agent * self.scale_base, 0.8, 2.0)
        logits = self._min_max_norm(raw_logits, scale=scale)

        # Keep only upper triangular part
        mask_ut = torch.triu(torch.ones_like(logits), diagonal=1).bool()
        logits  = logits * mask_ut

        # Compute edge probabilities
        if self.training:
            g_noise  = -torch.log(-torch.log(torch.rand_like(logits) + 1e-9))
            edge_prob = torch.sigmoid((logits + g_noise) / self.tau) * mask_ut
            bern      = RelaxedBernoulli(torch.tensor(self.tau, device=self.device),
                                         logits=logits)
            log_p = (bern.log_prob(edge_prob) * mask_ut).sum()
        else:
            edge_prob = torch.sigmoid(logits / self.tau) * mask_ut
            log_p     = torch.tensor(0.0, device=self.device)

        adj = (edge_prob > 0.5).float()
        len_pen = 0
        old_adj=copy.deepcopy(adj)

        # Dynamic L_max prediction and post-pruning
        N = adj.size(0)
        ctx_pool   = node_ctx.mean(dim=0, keepdim=True)
        lmax_logits = self.lmax_head(ctx_pool).repeat(1, N-1)

        if self.training:
            y_soft = F.gumbel_softmax(lmax_logits, tau=self.tau_lmax, hard=False, dim=-1)
            log_p_lm = (y_soft * F.log_softmax(lmax_logits, dim=-1)).sum()
        else:
            idx    = lmax_logits.argmax(dim=-1)
            y_soft = F.one_hot(idx, num_classes=N-1).float()
            log_p_lm = 0

        L_max_pred = 1 + (torch.arange(1, N, device=self.device) * y_soft).sum()
        log_p = log_p + log_p_lm

        # Compute longest path and prune if necessary
        N   = adj.size(0)
        dp  = torch.zeros(N, device=self.device, dtype=torch.long)
        prv = -torch.ones(N, device=self.device, dtype=torch.long)
        for j in range(N):
            for i in range(j):
                if adj[i, j] == 1 and dp[i] + 1 > dp[j]:
                    dp[j], prv[j] = dp[i] + 1, i
                    
        max_hop = dp.max().float()
        len_pen =  (max_hop - L_max_pred)
        
        if max_hop > L_max_pred + self.delta:
            logger.info(f'max Lens {L_max_pred}, Pruning!!!')
            
            j_star = int(dp.argmax())
            path   = []
            cur    = j_star
            while prv[cur] >= 0:
                p = int(prv[cur])
                path.append((p, cur))
                cur = p
            # Remove edge with minimum probability on critical path
            idx_min = min(range(len(path)), key=lambda k: edge_prob[path[k]].item())
            i_rm, j_rm = path[idx_min]
            adj[i_rm, j_rm] = 0.0

        max_hop = dp.max().float()    
        len_pen = F.relu(max_hop - L_max_pred)

        return adj, log_p, len_pen


def to_upper_triangular_ones(matrix):
    assert matrix.dim() == 2 and matrix.shape[0] == matrix.shape[1], "输入必须是一个方阵"
    print("Complete Graph 处理")
    n = matrix.shape[0]
    # 使用输入矩阵的 device 和 dtype 创建掩码
    upper_tri_mask = torch.triu(torch.ones((n, n), device=matrix.device, dtype=matrix.dtype))
    
    return upper_tri_mask

def get_tasktype(dataset):
    if dataset=='humaneval':
        return 'AgentCoding'
    if dataset=='mmlu':
        return "GeneralTasks"
    else:
        return 'MathTextReasoning'


class EmbeddingGenerator(nn.Module):
    """
    Role-first + Attention + Tiny Low-rank Residual
    接口保持不变：
      __init__(input_dim=768, output_dim=256, device=None)
      forward(query_embedding, agent_info) -> [(node_id, profile, node_raw, unified_emb), ...]
    """
    def __init__(self, input_dim=768, output_dim=256, device=None,
                 version: int = 0):  # 新增：version 参数
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dim = output_dim

        # --- 基础投射（保持与现有尺寸一致）---
        self.role_proj  = nn.Linear(input_dim, output_dim).to(self.device)   # role -> prototype
        self.query_proj = nn.Linear(input_dim, output_dim).to(self.device)   # query -> 256
        self.llm_proj   = nn.Linear(input_dim, output_dim).to(self.device)   # 每路 LLM emb -> 256

        # --- 轻量注意力：对 (desc, cost, type) 做 1-head 注意力 ---
        att_dim = min(64, output_dim)  # 64 维注意力空间
        self.att_q = nn.Linear(output_dim * 2, att_dim).to(self.device)      # [role⊕query] -> q
        self.att_k = nn.Linear(output_dim, att_dim, bias=False).to(self.device)  # x -> k
        self.att_v = nn.Linear(output_dim, att_dim, bias=False).to(self.device)  # x -> v
        self.ctx_out = nn.Linear(att_dim, output_dim).to(self.device)        # ctx(64) -> 256

        # --- 超小低秩残差：rank-k (k=8) ---
        k = 8
        self.u_proj = nn.Linear(output_dim, k, bias=False).to(self.device)   # from llm_ctx_256
        self.v_proj = nn.Linear(output_dim, k, bias=False).to(self.device)   # from query_256
        self.U = nn.Linear(k, output_dim, bias=False).to(self.device)
        self.V = nn.Linear(k, output_dim, bias=False).to(self.device)

        # 残差门控：让 Δ 的量级受控（稳定、小参数）
        self.res_gate = nn.Linear(output_dim * 2, 1).to(self.device)

        # 小幅直接上下文残差（初始化为小影响）
        self.ctx_scale = nn.Parameter(torch.tensor(0.10))  # 初值 0.10，可学习

        self.ln = nn.LayerNorm(output_dim).to(self.device)
        self.version = version  # 新增：存储 version

    def forward(self, query_embedding, agent_info):
        q_raw = query_embedding.to(self.device)
        q_h = self.query_proj(q_raw)                       # [256]

        enhanced_agent_info = []

        for node_id, profile, node_raw, llm_raw in agent_info:
            # --- role prototype ---
            role_raw = node_raw.to(self.device)
            role_h = self.role_proj(role_raw)             # [256] 作为“原型”，占主导
            if self.version==3:
                logger.info("Version 3: Simple Embedding")
                enhanced_agent_info.append((node_id, profile, node_raw, role_h))
                continue

            # --- 拆出三路 LLM emb ---
            if isinstance(llm_raw, tuple) and len(llm_raw) == 3:
                desc_emb, cost_emb, type_emb = llm_raw
            else:
                # 兼容旧格式：若只有一条，则其余置零
                desc_emb = llm_raw
                cost_emb = torch.zeros_like(desc_emb)
                type_emb = torch.zeros_like(desc_emb)

            d = self.llm_proj(desc_emb.to(self.device))   # [256]
            c = self.llm_proj(cost_emb.to(self.device))   # [256]
            t = self.llm_proj(type_emb.to(self.device))   # [256]

            # --- 轻量注意力：根据 role⊕query 决定三路贡献 ---
            q_att = self.att_q(torch.cat([role_h, q_h], dim=-1))            # [att_dim]
            K = torch.stack([self.att_k(d), self.att_k(c), self.att_k(t)], dim=0)  # [3, att_dim]
            V = torch.stack([self.att_v(d), self.att_v(c), self.att_v(t)], dim=0)  # [3, att_dim]
            # 注意力权重
            att_logits = torch.matmul(K, q_att) / math.sqrt(K.size(-1))     # [3]
            att_w = torch.softmax(att_logits, dim=0)                         # [3]
            ctx = (att_w.unsqueeze(-1) * V).sum(dim=0)                       # [att_dim]
            llm_ctx_256 = self.ctx_out(ctx)                                  # [256]

            # --- rank-k 残差 Δ（Hadamard）---
            u = self.u_proj(llm_ctx_256)   # [k]
            v = self.v_proj(q_h)           # [k]
            delta = self.U(u) * self.V(v)  # [256] 逐维相乘形成低秩残差

            # 门控（按 role⊕query 自适应控制 Δ 的幅度）
            gate = torch.sigmoid(self.res_gate(torch.cat([role_h, q_h], dim=-1)))  # [1]
            # 组合：role 原型 + 受控低秩残差 + 小幅直接上下文
            #unified = self.ln(role_h + gate * delta + self.ctx_scale * llm_ctx_256)
            #unified = self.ln(role_h + gate * delta) #+ self.ctx_scale * llm_ctx_256
            unified = self.ln(role_h + self.ctx_scale * llm_ctx_256)
            enhanced_agent_info.append((node_id, profile, node_raw, unified))

        return enhanced_agent_info
