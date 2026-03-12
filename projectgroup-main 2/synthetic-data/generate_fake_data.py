import pandas as pd
import numpy as np

np.random.seed(42)

model_names = [
    "Llama 3.1 405B", "Llama 3.1 70B", "Llama 3.1 8B",
    "Llama 3 70B", "Llama 3 8B", "Llama 2 70B", "Llama 2 13B", "Llama 2 7B",
    "Mixtral 8x7B", "Mixtral 8x22B",
    "Mistral 7B", "Mistral Large",
    "Qwen 2.5 72B", "Qwen 2.5 32B", "Qwen 2.5 14B", "Qwen 2.5 7B",
    "DeepSeek V2", "DeepSeek Coder 33B",
    "Gemma 2 27B", "Gemma 2 9B", "Gemma 7B",
    "Yi 34B", "Yi 6B",
    "Falcon 180B", "Falcon 40B",
    "MPT 30B", "MPT 7B",
    "Phi-3 14B", "Phi-3 7B",
    "Vicuna 33B", "Vicuna 13B",
    "OPT 66B", "OPT 30B",
    "BLOOM 176B", "GPT-NeoX 20B"
]

data = {
    'model_name': model_names,
    'parameter_count': np.random.randint(1, 1001, size=35),
    'feature_1': np.random.uniform(0, 100, size=35),
    'feature_2': np.random.uniform(0, 100, size=35),
    'feature_3': np.random.uniform(0, 100, size=35),
    'feature_4': np.random.uniform(0, 100, size=35),
    'feature_5': np.random.uniform(0, 100, size=35),
    'feature_6': np.random.uniform(0, 100, size=35),
    'feature_7': np.random.uniform(0, 100, size=35),
    'feature_8': np.random.uniform(0, 100, size=35),
    'feature_9': np.random.uniform(0, 100, size=35)
}

df = pd.DataFrame(data)

df.to_csv('fake_data.csv', index=False)

print(df.head())
