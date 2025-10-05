import aiohttp
import asyncio
import time
import numpy as np
import sys
import os
#from llm_profile import llm_profile, profile_with_thinking_model
from AgentBalance.llm.llm_profile import llm_profile, profile_with_thinking_model
import tiktoken
from together import AsyncTogether, Together
import together
import asyncio, time, json, requests
from loguru import logger

llm_call_count={}

tokenizer = None
def count_tokens(text):
    global tokenizer
    if tokenizer is None:
        tokenizer = tiktoken.get_encoding("gpt2")
    return len(tokenizer.encode(text))

Together_key = ''
together_async_client = AsyncTogether(api_key=Together_key)

token_list=['','','','']
sf_token=None
def set_sf_token(new_token):
    global sf_token
    if new_token is None:
        logger.info('Use Default token')
        sf_token=token_list[1]
    else:
        logger.info('Set New Token')
        sf_token=new_token
    check_token(sf_token)



def check_token(input_token):
    if input_token is None:
        logger.info('None Token!')
        return 
    def safe_compare(a: str, b: str) -> bool:
        """
        Constant time string comparison to prevent token inference through response time
        """
        if len(a) != len(b):
            return False
        result = 0
        for x, y in zip(a, b):
            result |= ord(x) ^ ord(y)
        return result == 0
    
    if safe_compare(input_token, token_list[0]):
        logger.info('Use Token-1')
    elif safe_compare(input_token, token_list[1]):
        logger.info('Use Token-2')
    elif safe_compare(input_token, token_list[2]):
        logger.info('Use Token-3')
    elif safe_compare(input_token, token_list[3]):
        logger.info('Use Token-4')
    else:
        logger.info('Unknown token!')
    

# --- Async version of run_sf_llm ---
async def run_sf_llm_async(model_dict, user_input, temperature=0, msg=None):
    model_name = model_dict['Model_name']
    input_price_per_million, output_price_per_million = model_dict['token_cost']
    enable_thinking = model_dict.get("enable_thinking", False)

   
    message = msg or [{"role": "user", "content": user_input}]

    url = "https://api.siliconflow.cn/v1/chat/completions"
    payload = {
        "model": model_name,
        "messages": message,
        "stream": False,
        "max_tokens": 8192,
        "temperature": temperature,
        "enable_thinking": enable_thinking,
        "thinking_budget": 8192,
        "n": 1,
        "response_format": {"type": "text"},
    }
    headers = {
        "Authorization": "Bearer " + sf_token,
        "Content-Type": "application/json"
    }
    if 'DeepSeek' in model_name:
        payload = {
        "model": model_name,
        "messages": message,
        "stream": False,
        "temperature": temperature,
        #"enable_thinking": enable_thinking,
        "thinking_budget": 8192,
        "max_tokens": 4096,
        "n": 1,
        "response_format": {"type": "text"},
        }

    for idx, sleep_time in enumerate([1, 2] + [4] * 3 + [60] * 8 +[120]*2):
        try:
            logger.info(f"Run SF-LLM Async, Model={model_name}, thinking={enable_thinking}, tries {idx}")
            start = time.time()
            timeout = aiohttp.ClientTimeout(
                total=600,        # Overall ≤ 10 minutes
                connect=30,       # Connection ≤ 30 seconds
                sock_connect=30,  # (Py3.11+) Single socket connection ≤ 30 seconds
                sock_read=300      # Between two reads ≤ 180 seconds
            )
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(url, json=payload, headers=headers) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
            elapsed = time.time() - start

            msg_out = data["choices"][0]["message"]
            content = msg_out.get("content", "").strip()

            usage = data.get("usage", {})
            inp_t = usage.get("prompt_tokens", 0)
            out_t = usage.get("completion_tokens", 0)
            cost = (inp_t * input_price_per_million + out_t * output_price_per_million) / 1_000_000
            logger.info(f"Get SF-result, Model={model_name}, thinking={enable_thinking}, time={elapsed}")
            return content, cost, (inp_t, out_t), elapsed

        except Exception as e:
            logger.info(f"Async request failed ({idx}): {e}, retrying in {sleep_time}s.")
            await asyncio.sleep(sleep_time)
            continue

    return "No Valid results from Agent", 0, (0, 0), 0.0

async def run_together_llm_async(model_dict, user_input, temperature=0, msg=None):
    #print('Together MODEL CALLED (async)')
    model_name = model_dict['Model_name']
    input_price_per_million, output_price_per_million = model_dict['token_cost']

    if msg is None:
        message = [{"role": "user", "content": user_input}]
    else:
        message = msg

    for idx, sleep_time in enumerate([1, 2] + [4] * 3 + [60] * 3 +[300]*2 + [600]*10 ):
        try:
            logger.info(f"Run together-LLM Async, Model={model_name}")
            t1 = time.time()
            response = await together_async_client.chat.completions.create(
                model=model_name,
                messages=message,
                temperature=temperature,
                max_tokens=4096,
                seed=42
            )
            running_time = time.time() - t1

            # Extract response content
            message_data = response.choices[0].message
            response_text = message_data.content.strip() if message_data else ""

            # Handle token usage and cost
            #print(response)
            usage = getattr(response, "usage", {})
            input_tokens = getattr(usage, "prompt_tokens", 0)
            output_tokens = getattr(usage, "completion_tokens", 0)
            
            prompt = "".join([item['content'] for item in msg])
            input_tokens0 = count_tokens(prompt)
            output_tokens0=count_tokens(response_text)

            cost = (input_tokens * input_price_per_million + output_tokens * output_price_per_million) / 1_000_000
            #1/0

            return response_text, cost, (input_tokens, output_tokens), running_time
        except Exception as e:
            logger.info(f"Async request failed in together ({idx}): {e}, retrying in {sleep_time}s.")
            await asyncio.sleep(sleep_time)
            continue

    return "No Valid results from Agent", 0, (0, 0), 0.0

async def run_vllm_async(model_dict, user_input, temperature=0, msg=None):
    model_name = model_dict["Model_name"]
    input_price_per_million, output_price_per_million = model_dict["token_cost"]
    enable_thinking = model_dict.get("enable_thinking", False)
    # Organize messages / prompt_completion
    if msg is None:
        messages = [{"role": "user", "content": user_input}]
    else:
        messages = msg
        
    prompt_completion = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "tokens": 8192,          
        "enable_thinking": enable_thinking,
    }

    for idx, sleep_time in enumerate([1, 2] + [4] * 3 + [60] * 3 +[120]*2):
        logger.info(f"Run vLLM Async, Model={model_name},  enable_thinking={enable_thinking}, try {idx}")
        try:
            t1 = time.time()

            # Execute synchronous requests.post in thread pool
            response = await asyncio.to_thread(
                requests.post,
                model_dict['access_url'],
                headers={"Content-Type": "application/json"},
                data=json.dumps(prompt_completion),
            )
            running_time = time.time() - t1

            # Parse response
            if response.headers.get("content-type", "").startswith("application/json"):
                data = response.json()
            else:
                data = {"text": response.text}

            # Extract text uniformly
            if isinstance(data, dict) and "text" in data:
                response_text = str(data["text"]).strip()
            elif isinstance(data, list):
                response_text = str(data[0]).strip()
            else:
                # Compatible with vLLM OpenAI compatible return {"choices":[{"message":{"content":...}}]}
                try:
                    response_text = data["choices"][0]["message"]["content"].strip()
                except Exception:
                    response_text = str(data).strip()

            # Token usage (local usually has no usage field)
            usage = data.get("usage", {}) if isinstance(data, dict) else {}
            input_tokens  = usage.get("prompt_tokens",  0)
            output_tokens = usage.get("completion_tokens", 0)

            cost = (input_tokens * input_price_per_million +
                    output_tokens * output_price_per_million) / 1_000_000
            logger.info(f"Get VLLM-result, Model={model_name}, thinking={enable_thinking}, time={running_time}")
            return response_text, cost, (input_tokens, output_tokens), running_time

        except Exception as e:
            logger.info(f"vLLM Async request failed ({idx}): {e}, retrying in {sleep_time}s.")
            await asyncio.sleep(sleep_time)

    # All retries failed
    return "No Valid results from Agent", 0, (0, 0), 0.0


# --- Async router wrapper ---
async def run_llm_async(model_dict, user_input, temperature=0, msg=None):
    index=model_dict['Name']+':'+str(model_dict['enable_thinking'])
    llm_call_count[index]=llm_call_count.get(index, 0) + 1
    api_type = model_dict.get('API_type', '').lower()
    if api_type == 'sf':
        res = await run_sf_llm_async(model_dict, user_input, temperature=temperature, msg=msg)
    elif api_type=='together':
        res = await run_together_llm_async(model_dict, user_input, temperature=temperature, msg=msg)
    elif api_type=='vllm':
        res = await run_vllm_async(model_dict, user_input, temperature=temperature, msg=msg)
        
    else:
        raise ValueError(f"Unknown API type: {api_type}")

    #logger.info(f"{model_dict['Name']} Get response text: {res[0]}")

    return res


# --- Async test_run function ---
async def test_run_async():
    user_input = (
        "Please select the correct answer for the following question and only answer with the option letter (A, B, C, or D), "
        "without showing any intermediate calculation process or explanation:\n\n"
        "Janet's ducks lay 16 eggs every day. She eats 3 eggs for breakfast every morning, "
        "and uses 4 more eggs to bake muffins for her friends. The remaining eggs she sells at the farmers market every day for $2 each. "
        "How much money can she make at the farmers market every day?\n\nA. $9\nB. $16\nC. $18\nD. $18.50"
    )

    num_trials = 1

    for model in profile_with_thinking_model[:5]:
        display_name = model['Name']
        print(f'\n=== Using model: {display_name} ({model["Model_name"]}) ===')

        latencies, responses, token_pairs, costs = [], [], [], []

        for i in range(num_trials):
            try:
                response_text, cost, (input_tokens, output_tokens), running_time = await run_llm_async(model, user_input)
                if response_text is None:
                    response_text = "NULL"
                    running_time = 0.0
                    cost = 0.0
                    input_tokens = 0
                    output_tokens = 0
            except Exception as e:
                response_text = f"ERROR: {e}"
                running_time = 0.0
                cost = 0.0
                input_tokens = 0
                output_tokens = 0

            latencies.append(running_time)
            costs.append(cost)
            responses.append(response_text)
            token_pairs.append((input_tokens, output_tokens))

            print(f'Trial {i+1} response: {response_text}')
            print(f'  ⏱️ Time: {running_time:.2f} seconds')
            print(f'  🧮 Tokens: input {input_tokens}, output {output_tokens}')
            print(f'  💰 Estimated cost: ¥{cost:.6f}')

        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        avg_cost = np.mean(costs)

        print(f'\n📊 Model: {display_name}')
        print(f'Average call time (excluding retry): {avg_latency:.2f} seconds')
        print(f'Time standard deviation: {std_latency:.2f} seconds')
        print(f'Average call cost: ¥{avg_cost:.6f}')
        print(f'All responses: {responses}')
        print('------------------------')


# If you want to run directly:
if __name__ == '__main__':
    set_sf_token(None)
    asyncio.run(test_run_async())