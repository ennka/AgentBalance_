#!/usr/bin/env python
# -*- coding: utf-8 -*-

import ast
import astunparse
from typing import List

from AgentBalance.tools.coding.executor_utils import function_with_timeout
from AgentBalance.tools.coding.executor_types import ExecuteResult, Executor


def get_call_str(assert_statement: str) -> str:
    ast_parsed = ast.parse(assert_statement)
    try:
        call_str = ast_parsed.body[0].test.left # type: ignore
    except:
        call_str = ast_parsed.body[0].test # type: ignore

    return astunparse.unparse(call_str).strip()

def get_output(func: str, assert_statement: str, timeout: int = 5) -> str:
    try:
        exec(f"from typing import *\n{func}", globals())
        func_call = get_call_str(assert_statement)
        output = function_with_timeout(eval, (func_call, globals()), timeout)
        return output
    except TimeoutError:
        return "TIMEOUT"
    except Exception as e:
        return str(e)
    
def execute_code_get_return_old(code: str):
    local_vars = {}
    print('start exec')
    try:
        print('In try start exec')
        exec(code, {}, local_vars)
        print("exec finish")
        if 'answer' in local_vars:
            return local_vars['answer']
        else:
            return None
    except Exception as e:
        return f"Error occurred: {e}"

import multiprocessing
def execute_code_get_return(code: str):
    """
    执行动态代码，限制最大执行时间。如果执行时间过长，将提前退出。
    """
    local_vars = {}
    #print('start exec')

    def exec_wrapper(result_dict):
        try:
            #print('In try start exec')
            exec(code, {}, local_vars)
            #print('exec finish')
            # 将结果写入共享的 result_dict
            result_dict["result"] = local_vars.get("answer", None)
        except Exception as e:
            # 捕获异常并写入 result_dict
            result_dict["error"] = str(e)

    # 创建 multiprocessing.Manager() 的共享字典，用于存储结果或错误
    manager = multiprocessing.Manager()
    result_dict = manager.dict()

    # 创建一个子进程来执行代码
    process = multiprocessing.Process(target=exec_wrapper, args=(result_dict,))
    process.start()

    # 设置最大执行时间（例如 5 秒）
    timeout = 60
    process.join(timeout)  # 等待子进程完成或超时

    if process.is_alive():
        # 如果超时，强制终止子进程
        print("Execution timed out, terminating process.")
        process.terminate()
        process.join()  # 确保子进程已完全退出
        return "Error: Execution timed out"

    # 如果子进程发生异常，返回异常信息
    if "error" in result_dict:
        return f"Error occurred: {result_dict['error']}"

    # 返回正常执行的结果
    return result_dict.get("result", None)

class PyExecutor(Executor):
    def execute(self, func: str, tests: List[str], timeout: int = 5, verbose: bool = True) -> ExecuteResult:
        # Combine function code and assert statement
        imports = 'from typing import *'
        func_test_list = [f'{imports}\n{func}\n{test}' for test in tests]

        # Run the tests and collect the results
        success_tests = []
        failed_tests = []
        is_passing = True
        num_tests = len(func_test_list)
        for i in range(num_tests):
            try:
                function_with_timeout(exec, (func_test_list[i], globals()), timeout)
                success_tests.append(tests[i])
            except Exception:
                output = get_output(func, tests[i], timeout=timeout)
                failed_tests.append(f"{tests[i]} # output: {output}")
                is_passing = False

        state = [test in success_tests for test in tests]

        feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:"
        feedback += "\n" + "\n".join(failed_tests)
        return is_passing, feedback, tuple(state)

    def evaluate(self, name: str, func: str, test: str, timeout: int = 5) -> bool:
        """
        Evaluates the implementation on Human-Eval Python.

        probably should be written in a dataset-agnostic way but not now
        """
        
        code = f"""{func}

{test}

check({name})
    """
        try:
            function_with_timeout(exec, (code, globals()), timeout)
            return True
        except Exception:
            return False
        