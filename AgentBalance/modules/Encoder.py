import torch
from sentence_transformers import SentenceTransformer
import os

from pathlib import Path
from typing import List, Literal, Union

import torch
import torch.nn as nn

from typing import Optional, Union, List
from transformers import AutoConfig, AutoModel, AutoTokenizer
from typing import List, Literal, Union
from loguru import logger
os.environ["TOKENIZERS_PARALLELISM"] = "false"
def get_sentence_embedding(sentence):
    model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')
    return torch.tensor(model.encode(sentence))

DeviceLike = Literal["cpu", "cuda", "mps"] | torch.device
_MODEL_DIR = Path('Parameters/models/')
_MODEL_DIR.mkdir(exist_ok=True, parents=True)
SE_model_src='Parameters/models/sentence-transformers_all-mpnet-base-v2'

class Encoder(torch.nn.Module):
    def __init__(self, pretrain_model_name='sentence-transformers/all-mpnet-base-v2', local_model_dir='Parameters/models/'):
        super(Encoder, self).__init__()
    
        self.pretrain_model_name = pretrain_model_name
        self.local_model_dir = local_model_dir
        self.model_path = os.path.join(local_model_dir, pretrain_model_name.replace('/', '_'))

        self.embedding_model = self._load_or_download_model()
        self.update_state(False)

    def _load_or_download_model(self):
        if os.path.exists(self.model_path):
            print(f"Loading model from local path: {self.model_path}")
            model = SentenceTransformer(self.model_path)
        else:
            print(f"Model not found locally. Downloading: {self.pretrain_model_name}")
            model = SentenceTransformer(self.pretrain_model_name)
            
            os.makedirs(self.model_path, exist_ok=True)
            model.save(self.model_path)
            print(f"Model saved locally at: {self.model_path}")
        
        return model

    def forward(self, sentence):
        output = torch.tensor(self.embedding_model.encode(sentence)).float()
        # logger.info(f'In encoder： Device {output.device}')
        #logger.info(f' self.embedding_model.encode :{self.embedding_model.device}')
        return output
    
    def update_state(self,state=False):
        for param in self.parameters():
            param.requires_grad = state
        if state:
            print("All parameters in the Encoder model can be updated now.")
        else:
            print("All parameters in the Encoder model have been frozen.")
    




from pathlib import Path
from collections import OrderedDict
from typing import Union, List, Optional
import torch
import re
import torch.nn as nn

path='Your Router Path'
def load_reg_head_sequential(
    ckpt_path: Union[str, Path]=path,
    *,
    prefix: str = "reg_head",
    dropout: float = 0.0,
    hidden_size: Optional[int] = None,
    hidden_dim: Optional[int] = None,
    map_location: str = "cpu",
    strict: bool = False,
    device: Optional[torch.device] = None,
    ) -> nn.Sequential:

    ckpt_path = Path(ckpt_path)
    logger.info(f'load pretrained model from path {ckpt_path}')
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    obj = torch.load(ckpt_path, map_location=map_location)

    # 统一拿到 state_dict
    if isinstance(obj, (dict, OrderedDict)) and obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        state_dict = obj
    elif isinstance(obj, dict) and "state_dict" in obj:
        state_dict = obj["state_dict"]
    elif hasattr(obj, "state_dict"):
        state_dict = obj.state_dict()
    else:
        raise RuntimeError(f"Unsupported checkpoint type: {type(obj)}")

    # 抽取 reg_head 子字典并去前缀，得到类似 "0.weight","0.bias","3.weight","3.bias"
    head_sd = OrderedDict()
    p1 = prefix.rstrip(".") + "."
    p2 = "module." + prefix.rstrip(".") + "."
    for k, v in state_dict.items():
        if k.startswith(p1):
            head_sd[k[len(p1):]] = v
        elif k.startswith(p2):
            head_sd[k[len(p2):]] = v

    # 若没匹配到，尝试把整个 dict 当作“头-only”
    if not head_sd and any(k.split(".")[0].isdigit() for k in state_dict.keys()):
        head_sd = OrderedDict(state_dict)

    if not head_sd:
        scopes = sorted({k.split(".", 1)[0] for k in state_dict.keys()})
        raise KeyError(f"reg_head not found (prefix='{prefix}'). Try one of top scopes: {scopes[:10]}")

    # 自动推断 hidden_size / hidden_dim（优先 0.weight，其次 3.weight）
    w0 = head_sd.get("0.weight", None)   # (hidden_dim, hidden_size)
    w3 = head_sd.get("3.weight", None)   # (1, hidden_dim)
    if hidden_dim is None:
        if w0 is not None and w0.ndim == 2:
            hidden_dim = int(w0.shape[0])
        elif w3 is not None and w3.ndim == 2:
            hidden_dim = int(w3.shape[1])
        else:
            raise ValueError("Cannot infer hidden_dim: missing 2D '0.weight' or '3.weight' in reg_head.")
    if hidden_size is None:
        if w0 is not None and w0.ndim == 2:
            hidden_size = int(w0.shape[1])
        else:
            raise ValueError("Cannot infer hidden_size: missing 2D '0.weight' in reg_head. "
                             "Please pass hidden_size explicitly.")

    # 构建 nn.Sequential
    seq = nn.Sequential(
        nn.Linear(hidden_size, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )

    # 加载权重
    missing, unexpected = seq.load_state_dict(head_sd, strict=strict)
    if strict and (missing or unexpected):
        raise RuntimeError(f"Strict loading failed. missing={missing}, unexpected={unexpected}")

    if device is not None:
        seq.to(device)
    return seq



DeviceLike = Union[str, torch.device]

class DifficultyPredictor2(nn.Module):
    def __init__(
        self,
        *,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        device: DeviceLike = "cpu",
        freeze_encoder: bool = True,
        prepend_template: bool = False,
        load_path: Optional[Union[str, Path]] = None,
        model_src: str = SE_model_src,
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.freeze_encoder = freeze_encoder
        self.prepend_template = prepend_template
        self.model_src = model_src
        self.local_files_only = local_files_only

        # 这两个超参会在真正构建 reg_head 时用到
        self._init_hidden_dim = hidden_dim
        self._init_dropout = dropout

        # 延迟构建所需的占位
        self.tokenizer: Optional[AutoTokenizer] = None
        self.encoder: Optional[AutoModel] = None
        self.reg_head: Optional[nn.Sequential] = None
        self._pending_state_dict: Optional[dict] = None
        self._built: bool = False

        # 如果给了 load_path：只把 state_dict 读进来，先不创建任何大模块
        if load_path is not None:
            ckpt_path = Path(load_path)
            sd = torch.load(ckpt_path, map_location=self.device)
            if not isinstance(sd, dict):
                raise RuntimeError(f"Checkpoint at {ckpt_path} is not a state_dict.")
            self._pending_state_dict = sd
        # 如果没给 load_path：维持旧行为——需要时再构建；不做多余 I/O
        # 注意：即便没load_path，第一次使用时也只会用config构建空骨架，不会从官方权重加载。
        self._ensure_built()
        self._ensure_tokenizer()

    # -------- 核心：按需构建骨架并加载你的 checkpoint --------
    def _ensure_built(self) -> None:
        if self._built:
            return

        # 1) 读取配置（很轻量的小 JSON）
        cfg = AutoConfig.from_pretrained(self.model_src, local_files_only=self.local_files_only)

        # 2) 按配置构建“空”的 encoder（不读官方大权重）
        self.encoder = AutoModel.from_config(cfg).to(self.device)

        # 3) 构建 reg_head（根据 cfg.hidden_size 与初始化的 hidden_dim）
        hidden_size = cfg.hidden_size  # 768 for all-mpnet-base-v2
        self.reg_head = nn.Sequential(
            nn.Linear(hidden_size, self._init_hidden_dim),
            nn.GELU(),
            nn.Dropout(self._init_dropout),
            nn.Linear(self._init_hidden_dim, 1),
        ).to(self.device)

        # 4) 只在真正需要 tokenize 时再加载 tokenizer（避免无谓 I/O）
        self.tokenizer = None

        # 5) 若有你的 checkpoint：一次性加载所有权重（encoder + reg_head）
        if self._pending_state_dict is not None:
            self.load_state_dict(self._pending_state_dict, strict=True)
            self._pending_state_dict = None

        # 6) 冻结选项
        if self.freeze_encoder and self.encoder is not None:
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad_(False)

        self._built = True

    # 仅在第一次需要时才加载 tokenizer
    def _ensure_tokenizer(self):
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_src, local_files_only=self.local_files_only
            )

    # -------------------------------------------------------------
    def _encode_batch(self, texts: List[str]) -> torch.Tensor:
        self._ensure_built()
        self._ensure_tokenizer()
        toks = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        out = self.encoder(**toks).last_hidden_state
        mask = toks.attention_mask.unsqueeze(-1)
        return (out * mask).sum(1) / mask.sum(1)
    
    # -------------------- 新增：模板封装 --------------------------
    @staticmethod
    def _apply_template(texts: List[str]) -> List[str]:
        out = []
        for t in texts:
            s = "" if t is None else str(t).strip()
            s_lower = s.lower()
            # already templated? (handles English/Chinese variants just in case)
            if (
                s_lower.startswith("intent:")
                or s.startswith("[Intent]")
            ):
                out.append(s)
            else:
                out.append(
                    "Intent: Judge the task difficulty as a continuous score in [0, 1] "
                    "(0 = very easy, 1 = very hard). Base your judgment only on the prompt.\n"
                    "Question:\n" + s
                )
        return out
    # -------------------------------------------------------------

    def encode(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        """Return embeddings; gradients propagate iff ``freeze_encoder=False``."""
        vecs = []
        rng = range(0, len(texts), batch_size)
        if self.freeze_encoder:
            with torch.no_grad():
                for i in rng:
                    vecs.append(self._encode_batch(texts[i:i+batch_size]))
        else:
            for i in rng:
                vecs.append(self._encode_batch(texts[i:i+batch_size]))
        return torch.cat(vecs, 0)

    def forward(self, texts: List[str], *, apply_sigmoid: bool = False) -> torch.Tensor:
        """Return logits by default; set ``apply_sigmoid=True`` for probabilities."""
        # ---------- 在 forward 里统一套用模板 ----------
        if self.prepend_template:
            texts = self._apply_template(texts)
        # ----------------------------------------------
        emb = self.encode(texts)
        logits = self.reg_head(emb).squeeze(-1)
        #logger.info(f'logis shape {logits.shape}')
        return torch.sigmoid(logits) if apply_sigmoid else logits
    
    # -------------------------------------------------------------
    def save_head(self) -> None:
        torch.save(self.reg_head.state_dict(), self.HEAD_CKPT)
        print(f"[DifficultyPredictor2] head saved → {self.HEAD_CKPT}")

    def save_full(self, path: Union[str, Path] | None = None) -> None:
        path = Path(path or _MODEL_DIR / "difficulty_predictor2_full.pt")
        torch.save(self.state_dict(), path)
        print("[DifficultyPredictor2] full model saved →", path)

    def change_device(self, device: DeviceLike) -> None:
        self.device = torch.device(device)
        self.encoder.to(self.device)
        self.reg_head.to(self.device)
        
    @classmethod
    def load_full(cls, path: Union[str, Path], config) -> "DifficultyPredictor2":
        path = Path(path)
        model = cls(config)  # 先构造模型结构
        state_dict = torch.load(path, map_location="cpu")
        model.load_state_dict(state_dict)
        print("[DifficultyPredictor2] full model loaded ←", path)
        return model
        

def load_DP(model_path=path,device=None):
    model = DifficultyPredictor2(load_path=model_path,device=device)
    #model.load_full()
    print('loadDP finish')
    return model