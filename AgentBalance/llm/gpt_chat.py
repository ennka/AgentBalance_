import aiohttp
from typing import List, Union, Optional
from tenacity import retry, wait_random_exponential, stop_after_attempt
from typing import Dict, Any
from dotenv import load_dotenv
import os

from AgentBalance.llm.format import Message
from AgentBalance.llm.price import cost_count,update_cost
from AgentBalance.llm.llm import LLM
from AgentBalance.llm.llm_registry import LLMRegistry
from AgentBalance.llm.llm_profile import default_profile
load_dotenv()
MINE_BASE_URL = os.getenv('BASE_URL')
MINE_API_KEYS = os.getenv('API_KEY')



from AgentBalance.llm.backbone_LLM import run_llm_async

#@retry(wait=wait_random_exponential(max=100), stop=stop_after_attempt(3))
async def achat(
    model_dict: Dict,
    msg: List[Dict],
):
    """
    调用 backbone_LLM 中的 run_llm_async 来执行 LLM 调用。
    """

    try:
        response, cost, tokens, running_time = await run_llm_async(
            model_dict=model_dict,
            user_input="",
            msg=msg
        )

        update_cost(cost, tokens[0], tokens[1])
        return response, cost, running_time

    except Exception as e:
        raise Exception(f"Error in achat: {str(e)}")

async def achat_v0(
    model: str,
    msg: List[Dict],
):
    """
    调用backbone_LLM中的run_agents_with_cost_async来执行LLM调用。
    """
    #print(f'Current LLM is {model} in achat. Getting Response Now!')
    model_with_price=get_llm_with_price(model)
    try:
        # 使用backbone_LLM的run_agents_with_cost_async来调用模型
        response, cost, tokens = await run_agents_with_cost_async(
            user_input="",
            agent=model_with_price,  # 将选定的模型名称传递到agent参数
            msg=msg
        )

        update_cost(cost,tokens[0],tokens[1])
        
        return response,cost
    except Exception as e:
        # 捕获并抛出异常，以便retry机制处理
        raise Exception(f"Error in achat: {str(e)}")    




@LLMRegistry.register('GPTChat')
class GPTChat(LLM):

    def __init__(self, model_dict: str = 'Qwen/Qwen2.5-72B-Instruct-Turbo'):
        self.model_dict = model_dict
        #print(model_name)
        
    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:
        
        #print(f"IN GPT CHAT {self.model_name}")

        if max_tokens is None:
            max_tokens = self.DEFAULT_MAX_TOKENS
        if temperature is None:
            temperature = self.DEFAULT_TEMPERATURE
        if num_comps is None:
            num_comps = self.DEFUALT_NUM_COMPLETIONS
        
        if isinstance(messages, str):
            messages = [Message(role="user", content=messages)]
        return await achat(self.model_dict,messages)
    
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        pass
    
    
    