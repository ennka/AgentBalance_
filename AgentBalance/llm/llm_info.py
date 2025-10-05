import pandas as pd
import re
from AgentBalance.llm.process_info import select_pareto_models,build_llm_pools



LLM_info = [
    {
        "model": "Qwen3-235B-A22B",
        "enable_thinking": True,
        "token_cost": (2.5, 10),
        "GeneralTasks": {"MMLU-Redux": 92.7, "GPQA-Diamond": 71.1,
                         "C-Eval": 89.6, "LiveBench": 77.1},
        "MathTextReasoning": {"MATH-500": 98.0, "AIME24": 85.7,
                              "AIME25": 81.5, "ZebraLogic": 80.3, "AutoLogi": 89.0},
        "AgentCoding": {"BFCL v3": 70.8, "LiveCodeBench v5": 70.7,
                        "CodeForces": 2056}
    },
    {
        "model": "Qwen3-235B-A22B",
        "enable_thinking": False,
        "token_cost": (2.5, 10),
        "GeneralTasks": {"MMLU-Redux": 89.2, "GPQA-Diamond": 62.9,
                         "C-Eval": 86.1, "LiveBench": 62.5},
        "MathTextReasoning": {"MATH-500": 91.2, "AIME24": 40.1,
                              "AIME25": 24.7, "ZebraLogic": 37.7, "AutoLogi": 83.3},
        "AgentCoding": {"BFCL v3": 68.0, "LiveCodeBench v5": 35.3,
                        "CodeForces": 1387}
    },
    {
        "model": "Qwen3-32B",
        "enable_thinking": True,
        "token_cost": (1, 4),
        "GeneralTasks": {"MMLU-Redux": 90.9, "GPQA-Diamond": 68.4,
                         "C-Eval": 87.3, "LiveBench": 74.9},
        "MathTextReasoning": {"MATH-500": 97.2, "AIME24": 81.4,
                              "AIME25": 72.9, "ZebraLogic": 88.8, "AutoLogi": 87.3},
        "AgentCoding": {"BFCL v3": 70.3, "LiveCodeBench v5": 65.7,
                        "CodeForces": 1977}
    },
    {
        "model": "Qwen3-32B",
        "enable_thinking": False,
        "token_cost": (1, 4),
        "GeneralTasks": {"MMLU-Redux": 85.7, "GPQA-Diamond": 54.6,
                         "C-Eval": 83.3, "LiveBench": 59.8},
        "MathTextReasoning": {"MATH-500": 88.6, "AIME24": 31.0,
                              "AIME25": 20.2, "ZebraLogic": 29.2, "AutoLogi": 78.5},
        "AgentCoding": {"BFCL v3": 63.0, "LiveCodeBench v5": 31.3,
                        "CodeForces": 1353}
    },
    {
        "model": "Qwen3-14B",
        "enable_thinking": True,
        "token_cost": (0.5, 2),
        "GeneralTasks": {"MMLU-Redux": 88.6, "GPQA-Diamond": 64.0,
                         "C-Eval": 86.2, "LiveBench": 71.3},
        "MathTextReasoning": {"MATH-500": 96.8, "AIME24": 79.3,
                              "AIME25": 70.4, "ZebraLogic": 88.5, "AutoLogi": 89.2},
        "AgentCoding": {"BFCL v3": 70.4, "LiveCodeBench v5": 63.5,
                        "CodeForces": 1766}
    },
    {
        "model": "Qwen3-14B",
        "enable_thinking": False,
        "token_cost": (0.5, 2),
        "GeneralTasks": {"MMLU-Redux": 82.0, "GPQA-Diamond": 54.8,
                         "C-Eval": 81.0, "LiveBench": 59.6},
        "MathTextReasoning": {"MATH-500": 90.0, "AIME24": 31.7,
                              "AIME25": 23.3, "ZebraLogic": 33.0, "AutoLogi": 82.0},
        "AgentCoding": {"BFCL v3": 61.5, "LiveCodeBench v5": 29.0,
                        "CodeForces": 1200}
    },
    {
        "model": "Qwen3-8B",
        "enable_thinking": True,
        "token_cost": (0.25, 1),
        "GeneralTasks": {"MMLU-Redux": 87.5, "GPQA-Diamond": 62.0,
                         "C-Eval": 83.4, "LiveBench": 67.1},
        "MathTextReasoning": {"MATH-500": 97.4, "AIME24": 76.0,
                              "AIME25": 67.3, "ZebraLogic": 84.8, "AutoLogi": 89.1},
        "AgentCoding": {"BFCL v3": 68.1, "LiveCodeBench v5": 57.5,
                        "CodeForces": 1785}
    },
    {
        "model": "Qwen3-8B",
        "enable_thinking": False,
        "token_cost": (0.25, 1),
        "GeneralTasks": {"MMLU-Redux": 79.5, "GPQA-Diamond": 39.3,
                         "C-Eval": 77.9, "LiveBench": 53.5},
        "MathTextReasoning": {"MATH-500": 87.4, "AIME24": 29.1,
                              "AIME25": 20.9, "ZebraLogic": 26.7, "AutoLogi": 76.5},
        "AgentCoding": {"BFCL v3": 60.2, "LiveCodeBench v5": 22.8,
                        "CodeForces": 1110}
    },
    {
        "model": "Qwen3-1.7B",
        "enable_thinking": True,
        "token_cost": (0.1, 0.4),
        "GeneralTasks": {"MMLU-Redux": 73.9, "GPQA-Diamond": 40.1,
                         "C-Eval": 68.1, "LiveBench": 51.1},
        "MathTextReasoning": {"MATH-500": 93.4, "AIME24": 48.3,
                              "AIME25": 36.8, "ZebraLogic": 63.2, "AutoLogi": 83.2},
        "AgentCoding": {"BFCL v3": 56.6, "LiveCodeBench v5": 33.2,
                        "CodeForces": None}
    },
    {
        "model": "Qwen3-1.7B",
        "enable_thinking": False,
        "token_cost": (0.1, 0.4),
        "GeneralTasks": {"MMLU-Redux": 64.4, "GPQA-Diamond": 28.6,
                         "C-Eval": 61.0, "LiveBench": 35.6},
        "MathTextReasoning": {"MATH-500": 73.0, "AIME24": 13.4,
                              "AIME25": 9.8, "ZebraLogic": 12.8, "AutoLogi": 59.8},
        "AgentCoding": {"BFCL v3": 52.2, "LiveCodeBench v5": 11.6,
                        "CodeForces": None}
    },  
]

LLM_info3 = [
    {
        "model": "Qwen3-235B-A22B",
        "enable_thinking": False,
        "token_cost": (2.5, 10),
        "GeneralTasks": {"MMLU-Redux": 89.2, "GPQA-Diamond": 62.9,
                         "C-Eval": 86.1, "LiveBench": 62.5},
        "MathTextReasoning": {"MATH-500": 91.2, "AIME24": 40.1,
                              "AIME25": 24.7, "ZebraLogic": 37.7, "AutoLogi": 83.3},
        "AgentCoding": {"BFCL v3": 68.0, "LiveCodeBench v5": 35.3,
                        "CodeForces": 1387}
    },
    {
        "model": "Qwen3-14B",
        "enable_thinking": True,
        "token_cost": (0.5, 2),
        "GeneralTasks": {"MMLU-Redux": 88.6, "GPQA-Diamond": 64.0,
                         "C-Eval": 86.2, "LiveBench": 71.3},
        "MathTextReasoning": {"MATH-500": 96.8, "AIME24": 79.3,
                              "AIME25": 70.4, "ZebraLogic": 88.5, "AutoLogi": 89.2},
        "AgentCoding": {"BFCL v3": 70.4, "LiveCodeBench v5": 63.5,
                        "CodeForces": 1766}
    },
    {
        "model": "Qwen3-14B",
        "enable_thinking": False,
        "token_cost": (0.5, 2),
        "GeneralTasks": {"MMLU-Redux": 82.0, "GPQA-Diamond": 54.8,
                         "C-Eval": 81.0, "LiveBench": 59.6},
        "MathTextReasoning": {"MATH-500": 90.0, "AIME24": 31.7,
                              "AIME25": 23.3, "ZebraLogic": 33.0, "AutoLogi": 82.0},
        "AgentCoding": {"BFCL v3": 61.5, "LiveCodeBench v5": 29.0,
                        "CodeForces": 1200}
    },
    {
        "model": "Qwen3-8B",
        "enable_thinking": True,
        "token_cost": (0.25, 1),
        "GeneralTasks": {"MMLU-Redux": 87.5, "GPQA-Diamond": 62.0,
                         "C-Eval": 83.4, "LiveBench": 67.1},
        "MathTextReasoning": {"MATH-500": 97.4, "AIME24": 76.0,
                              "AIME25": 67.3, "ZebraLogic": 84.8, "AutoLogi": 89.1},
        "AgentCoding": {"BFCL v3": 68.1, "LiveCodeBench v5": 57.5,
                        "CodeForces": 1785}
    },
    {
        "model": "Qwen3-8B",
        "enable_thinking": False,
        "token_cost": (0.25, 1),
        "GeneralTasks": {"MMLU-Redux": 79.5, "GPQA-Diamond": 39.3,
                         "C-Eval": 77.9, "LiveBench": 53.5},
        "MathTextReasoning": {"MATH-500": 87.4, "AIME24": 29.1,
                              "AIME25": 20.9, "ZebraLogic": 26.7, "AutoLogi": 76.5},
        "AgentCoding": {"BFCL v3": 60.2, "LiveCodeBench v5": 22.8,
                        "CodeForces": 1110}
    },
    {
        "model": "Qwen3-1.7B",
        "enable_thinking": True,
        "token_cost": (0.1, 0.4),
        "GeneralTasks": {"MMLU-Redux": 73.9, "GPQA-Diamond": 40.1,
                         "C-Eval": 68.1, "LiveBench": 51.1},
        "MathTextReasoning": {"MATH-500": 93.4, "AIME24": 48.3,
                              "AIME25": 36.8, "ZebraLogic": 63.2, "AutoLogi": 83.2},
        "AgentCoding": {"BFCL v3": 56.6, "LiveCodeBench v5": 33.2,
                        "CodeForces": None}
    },
    {
        "model": "Qwen3-1.7B",
        "enable_thinking": False,
        "token_cost": (0.1, 0.4),
        "GeneralTasks": {"MMLU-Redux": 64.4, "GPQA-Diamond": 28.6,
                         "C-Eval": 61.0, "LiveBench": 35.6},
        "MathTextReasoning": {"MATH-500": 73.0, "AIME24": 13.4,
                              "AIME25": 9.8, "ZebraLogic": 12.8, "AutoLogi": 59.8},
        "AgentCoding": {"BFCL v3": 52.2, "LiveCodeBench v5": 11.6,
                        "CodeForces": None}
    },  
]

additional_info = [
    {   "model": "DeepSeek-V3",
        "enable_thinking": False,
        "token_cost": (2, 8),
        "GeneralTasks": {"MMLU-Redux": 89.1, "GPQA-Diamond": 59.1,
                         "C-Eval": 86.5, "LiveBench": 60.5},
        "MathTextReasoning": {"MATH-500": 90.2, "AIME24": 39.2,
                              "AIME25": 28.8, "ZebraLogic": 42.1, "AutoLogi": 76.1},
        "AgentCoding": {"BFCL v3": 57.6, "LiveCodeBench v5": 33.1,
                        "CodeForces": 1134}
    },
    {
        "model": "DeepSeek-R1",
        "enable_thinking": True,
        "token_cost": (4, 16),
        "GeneralTasks": {"MMLU-Redux": 92.9, "GPQA-Diamond": 71.5,
                         "C-Eval": 91.8, "LiveBench": 71.6},
        "MathTextReasoning": {"MATH-500": 97.3, "AIME24": 79.8,
                              "AIME25": 70.0, "ZebraLogic": 78.7, "AutoLogi": 86.1},
        "AgentCoding": {"BFCL v3": 56.9, "LiveCodeBench v5": 64.3,
                        "CodeForces": 2029}
    },
    {
        "model": "Qwen3-80B",
        "enable_thinking": False,
        "token_cost": (1,4),
        "GeneralTasks": {
            "MMLU-Redux": 90.9,
            "GPQA-Diamond": 72.9,
            "C-Eval": 89.8,
            "LiveBench": 75.8
        },
        "MathTextReasoning": {
            "AIME25": 69.5,
            "HMMT25": 54.1,
            "PolyMATH": 45.9
        },
        "AgentCoding": {
            "LiveCodeBench v6": 56.6,
            "MultiPL-E": 87.8,
            "Aider-Polyglot": 49.8,
            "BFCL v3": 70.3
        }
    }
]

LLM_info2=LLM_info+additional_info

activation_param_map = {
    "Qwen3-235B-A22B": 22,
    "Qwen3-32B": 32,
    "Qwen3-14B": 14,
    "Qwen3-8B": 8,
    "Qwen3-4B": 4,
    "Qwen3-1.7B": 1.7,
    "DeepSeek-R1": 37,
    "DeepSeek-V3": 37,
    "Qwen3-80B": 3,
}

local_test_runtime={
    "humaneval": [
        {"model": "Qwen3-235B-A22B", "enable_thinking": False, "cost": 0.0212,   "latency": 20.8},
        {"model": "Qwen3-235B-A22B", "enable_thinking": True,  "cost": 0.177,    "latency": 288},
        {"model": "Qwen3-32B",       "enable_thinking": False, "cost": 0.00684,  "latency": 16.7},
        {"model": "Qwen3-32B",       "enable_thinking": True,  "cost": 0.0519,   "latency": 286},
        {"model": "Qwen3-14B",       "enable_thinking": False, "cost": 0.00403,  "latency": 8.23},
        {"model": "Qwen3-14B",       "enable_thinking": True,  "cost": 0.0271,   "latency": 124},
        {"model": "Qwen3-8B",        "enable_thinking": False, "cost": 0.00208,  "latency": 7.49},
        {"model": "Qwen3-8B",        "enable_thinking": True,  "cost": 0.0139,   "latency": 102},
        {"model": "Qwen3-1.7B",      "enable_thinking": False, "cost": 0.000935, "latency": 3.75},
        {"model": "Qwen3-1.7B",      "enable_thinking": True,  "cost": 0.00671,  "latency": 61.7},
        {"model": "DeepSeek-V3",     "enable_thinking": False, "cost": 0.01981,  "latency": 24.901},
        {"model": "DeepSeek-R1",     "enable_thinking": True,  "cost": 0.421,    "latency": 506.907},
    ],

    "mmlu": [
        {"model": "Qwen3-235B-A22B", "enable_thinking": False, "cost": 0.1563063, "latency": 104.985569},
        {"model": "Qwen3-32B",       "enable_thinking": False, "cost": 0.0927758, "latency": 197.329368},
        {"model": "Qwen3-14B",       "enable_thinking": False, "cost": 0.0403868, "latency": 45.020093},
        {"model": "Qwen3-8B",        "enable_thinking": False, "cost": 0.0222924, "latency": 58.808960},
        {"model": "Qwen3-1.7B",      "enable_thinking": False, "cost": 0.0081142, "latency": 20.411306},

        {"model": "Qwen3-235B-A22B", "enable_thinking": True,  "cost": 0.3090369, "latency": 269.314460},
        {"model": "Qwen3-32B",       "enable_thinking": True,  "cost": 0.1281913, "latency": 319.992907},
        {"model": "Qwen3-14B",       "enable_thinking": True,  "cost": 0.0611647, "latency":  90.622331},
        {"model": "Qwen3-8B",        "enable_thinking": True,  "cost": 0.0323043, "latency": 100.466463},
        {"model": "Qwen3-1.7B",      "enable_thinking": True,  "cost": 0.0189063, "latency":  66.853432},

        {"model": "DeepSeek-V3",     "enable_thinking": False, "cost": 0.0558378, "latency": 64.9025948},
        {"model": "DeepSeek-R1",     "enable_thinking": True,  "cost": 0.3438708, "latency": 327.301827},
        {"model": "Qwen3-80B",       "enable_thinking": False, "cost": 0.0838771, "latency": 37.6693043},
    ],
    "math": [
        {"model": "Qwen3-235B-A22B", "enable_thinking": False, "cost": 0.2604458, "latency": 217.547239},
        {"model": "Qwen3-32B",       "enable_thinking": False, "cost": 0.1303904, "latency": 162.935498},
        {"model": "Qwen3-14B",       "enable_thinking": False, "cost": 0.0516069, "latency":  79.811158},
        {"model": "Qwen3-8B",        "enable_thinking": False, "cost": 0.0313005, "latency":  67.730303},
        {"model": "Qwen3-1.7B",      "enable_thinking": False, "cost": 0.0056746, "latency":   9.732504},

        {"model": "Qwen3-235B-A22B", "enable_thinking": True,  "cost": 0.8732108, "latency": 1124.463044},
        {"model": "Qwen3-32B",       "enable_thinking": True,  "cost": 0.3319557, "latency":  566.057979},
        {"model": "Qwen3-14B",       "enable_thinking": True,  "cost": 0.1616855, "latency":  329.903197},
        {"model": "Qwen3-8B",        "enable_thinking": True,  "cost": 0.055265,  "latency":  248.265400},
        {"model": "Qwen3-1.7B",      "enable_thinking": True,  "cost": 0.0328878, "latency":   98.344529},

        {"model": "DeepSeek-V3",     "enable_thinking": False, "cost": None,      "latency": None},
        {"model": "DeepSeek-R1",     "enable_thinking": True,  "cost": None,      "latency": None},
        {"model": "Qwen3-80B",       "enable_thinking": True,  "cost": None,      "latency": None},
    ],
}



local_test_runtime_old = {
    "humaneval": [
        {"model": "Qwen3-235B-A22B", "enable_thinking": False, "cost": 0.212,   "latency": 20.8},
        {"model": "Qwen3-235B-A22B", "enable_thinking": True,  "cost": 1.77,    "latency": 288},
        {"model": "Qwen3-32B",       "enable_thinking": False, "cost": 0.0684,  "latency": 16.7},
        {"model": "Qwen3-32B",       "enable_thinking": True,  "cost": 0.519,   "latency": 286},
        {"model": "Qwen3-14B",       "enable_thinking": False, "cost": 0.0403,  "latency": 8.23},
        {"model": "Qwen3-14B",       "enable_thinking": True,  "cost": 0.271,   "latency": 124},
        {"model": "Qwen3-8B",        "enable_thinking": False, "cost": 0.0208,  "latency": 7.49},
        {"model": "Qwen3-8B",        "enable_thinking": True,  "cost": 0.139,   "latency": 102},
        {"model": "Qwen3-1.7B",      "enable_thinking": False, "cost": 0.00935, "latency": 3.75},
        {"model": "Qwen3-1.7B",      "enable_thinking": True,  "cost": 0.0671,  "latency": 61.7},
        {"model": "DeepSeek-V3",     "enable_thinking": False, "cost": 0.1981,  "latency": 24.901},
        {"model": "DeepSeek-R1",     "enable_thinking": True,  "cost": 4.210,   "latency": 506.907},
    ],
    "mmlu": [
        {"model": "Qwen3-235B-A22B", "enable_thinking": False, "cost": 1.563063, "latency": 104.985569},
        {"model": "Qwen3-32B",       "enable_thinking": False, "cost": 0.927758, "latency": 197.329368},
        {"model": "Qwen3-14B",       "enable_thinking": False, "cost": 0.403868, "latency": 45.020093},
        {"model": "Qwen3-8B",        "enable_thinking": False, "cost": 0.222924, "latency": 58.808960},
        {"model": "Qwen3-1.7B",      "enable_thinking": False, "cost": 0.081142, "latency": 20.411306},

        {"model": "Qwen3-235B-A22B", "enable_thinking": True,  "cost": 3.090369, "latency": 269.314460},
        {"model": "Qwen3-32B",       "enable_thinking": True,  "cost": 1.281913, "latency": 319.992907},
        {"model": "Qwen3-14B",       "enable_thinking": True,  "cost": 0.611647, "latency":  90.622331},
        {"model": "Qwen3-8B",        "enable_thinking": True,  "cost": 0.323043, "latency": 100.466463},
        {"model": "Qwen3-1.7B",      "enable_thinking": True,  "cost": 0.189063, "latency":  66.853432},

        {"model": "DeepSeek-V3",     "enable_thinking": False, "cost": None,     "latency": None},
        {"model": "DeepSeek-R1",     "enable_thinking": True,  "cost": None,     "latency": None},
        {"model": "Qwen3-80B",     "enable_thinking": False,  "cost": None,   "latency": None},
    ],
    "math": [
        {"model": "Qwen3-235B-A22B", "enable_thinking": False, "cost": 2.604458, "latency": 217.547239},
        {"model": "Qwen3-32B",       "enable_thinking": False, "cost": 1.303904, "latency": 162.935498},
        {"model": "Qwen3-14B",       "enable_thinking": False, "cost": 0.516069, "latency":  79.811158},
        {"model": "Qwen3-8B",        "enable_thinking": False, "cost": 0.313005, "latency":  67.730303},
        {"model": "Qwen3-1.7B",      "enable_thinking": False, "cost": 0.056746, "latency":   9.732504},

        {"model": "Qwen3-235B-A22B", "enable_thinking": True,  "cost": 8.732108, "latency": 1124.463044},
        {"model": "Qwen3-32B",       "enable_thinking": True,  "cost": 3.319557, "latency":  566.057979},
        {"model": "Qwen3-14B",       "enable_thinking": True,  "cost": 1.616855, "latency":  329.903197},
        {"model": "Qwen3-8B",        "enable_thinking": True,  "cost": 0.552650, "latency":  248.265400},
        {"model": "Qwen3-1.7B",      "enable_thinking": True,  "cost": 0.328878, "latency":   98.344529},

        {"model": "DeepSeek-V3",     "enable_thinking": False, "cost": None,     "latency": None},
        {"model": "DeepSeek-R1",     "enable_thinking": True,  "cost": None,     "latency": None},
        {"model": "Qwen3-80B",     "enable_thinking": True,  "cost": None,   "latency": None},
    ],
}


thinking_vs_non = [
    {"model": "Qwen3-235B-A22B", "cost_multiplier": 8.36, "latency_multiplier": 13.85},
    {"model": "Qwen3-32B",       "cost_multiplier": 7.59, "latency_multiplier": 17.18},
    {"model": "Qwen3-14B",       "cost_multiplier": 6.72, "latency_multiplier": 15.04},
    {"model": "Qwen3-8B",        "cost_multiplier": 6.72, "latency_multiplier": 13.61},
    {"model": "Qwen3-1.7B",      "cost_multiplier": 7.18, "latency_multiplier": 16.47}
]

for item in LLM_info:
    model_name = item["model"]
    item["activated_parameter"] = activation_param_map.get(model_name, None)

for item in LLM_info2:
    model_name = item["model"]
    item["activated_parameter"] = activation_param_map.get(model_name, None)
    
for item in LLM_info3:
    model_name = item["model"]
    item["activated_parameter"] = activation_param_map.get(model_name, None)


def process_llm(
    llm_info: list,
    runtime_info: list | None = None,
    thinking_alpha: float = 7,
    thinking_beta: float = 15,
    apply_local_info: bool = False,
):
    """
    • llm_info      : Original LLM_info list (already contains token_cost / activated_parameter fields)
    • runtime_info  : Local test values list, each item contains at least
                      {"model": str, "enable_thinking": bool,
                       "cost": float | None, "latency": float | None}
    • thinking_alpha: Token cost multiplier for thinking mode
    • thinking_beta : Latency multiplier for thinking mode
    • apply_local_info: If True and runtime_info has corresponding records, use local cost/latency to override
    """
    # Preprocess runtime_info into dictionary for O(1) lookup
    runtime_map = {}
    if runtime_info:
        for r in runtime_info:
            key = (r["model"], r["enable_thinking"])
            runtime_map[key] = r

    for info in llm_info:
        # Calculate default cost_param & delay_param based on thinking mode
        if info["enable_thinking"]:
            info["cost_param"] = thinking_alpha * sum(info["token_cost"])          # Token cost
            info["delay_param"] = thinking_beta * info["activated_parameter"]      # Latency
        else:
            info["cost_param"] = sum(info["token_cost"])
            info["delay_param"] = info["activated_parameter"]

        # Override with local test values if needed
        if apply_local_info:
            key = (info["model"], info["enable_thinking"])
            if key in runtime_map:
                local_cost = runtime_map[key].get("cost")
                local_lat  = runtime_map[key].get("latency")
                # Only override when test values are not None
                if local_cost is not None:
                    info["cost_param"] = local_cost
                if local_lat is not None:
                    info["delay_param"] = local_lat
    return llm_info




def get_pools_and_info(task_type="AgentCoding",apply_local_info=True,LLM_info=LLM_info2, LLM_profile=None,task_name=None):
    if task_name is None:
        if task_type=='AgentCoding':
            task_name='humaneval'
        elif task_type=='GeneralTasks':
            task_name='mmlu'
        else:
            task_name='math'

    local_info=local_test_runtime[task_name]
    if apply_local_info:
        LLM_info=process_llm(LLM_info,runtime_info=local_info,apply_local_info=apply_local_info)
    else:
        LLM_info=process_llm(LLM_info)

    df = pd.json_normalize(LLM_info, sep="_")
    if LLM_profile is not None:
        LLM_info=filt_info(LLM_profile,LLM_info)
    
    pt_models=select_pareto_models(LLM_info,task_type=task_type,use_local_info=apply_local_info)
    pools=build_llm_pools(pt_models,LLM_info,task_type=task_type,use_local_info=apply_local_info)
    return pools,LLM_info

def filt_info(LLM_profile, LLM_info):
    # Collect allowed (model_name, thinking_flag) from profile
    def _norm_name(name: str) -> str:
        # strip trailing "-thinking" (case-insensitive) + whitespace
        return re.sub(r'-thinking$', '', str(name).strip(), flags=re.IGNORECASE)

    allowed = set()
    for p in LLM_profile:
        base_name = _norm_name(p.get('Name', ''))
        thinking  = bool(p.get('enable_thinking', False))
        if base_name:
            allowed.add((base_name, thinking))

    # Filter LLM_info
    filtered = [
        info for info in LLM_info
        if (info.get('model'), info.get('enable_thinking')) in allowed
    ]

    return filtered


if __name__=='__main__':
    task_type_list=["AgentCoding" , "MathTextReasoning", "GeneralTasks" ]
    task_type=task_type_list[1]
    pools,LLM_info=get_pools_and_info(task_type=task_type)