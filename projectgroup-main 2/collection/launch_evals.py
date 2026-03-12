# Create a SLURM job for each model.
import os

models = [
    "deepseek-r1:32b", 
	"deepseek-r1:70b", 
	"llama3.1:70b", 
	"llama3:70b", 
	"llama3.3:70b", 
	"gemma3:27b", 
	"gemma2:27b", 
	"qwen3-coder:30b", 
	"qwen2.5-coder:32b", 
	"qwen3:30b", 
	"qwen3:32b", 
	"qwen2.5:32b", 
	"qwen2.5:72b", 
	"mistral-small:22b", 
	"mistral-small:24b", 
	"llama2:70b", 
	"gpt-oss:20b", 
	"qwen:32b", 
	"qwen:72b", 
	"gemma:13b", 
	"gemma:27b", 
	"gemma:70b", 
	"qwen2:72b", 
	"llama2:70b", 
	"codellama:34b", 
	"codellama:70b", 
	"qwq:32b", 
	"deepseek-coder:33b", 
	"llama2-uncensored:70b", 
	"orca-mini:70b", 
	"mistral-small3.2:24b", 
	"cogito:32b", 
	"cogito:70b", 
	"openthinker:32b", 
	"magistral:24b", 
	"codestral:22b", 
	"dolphin-llama3:70b", 
	"wizardlm2:8x22b", 
	"devstral:24b", 
	"command-r:35b", 
	"hermes3:70b", 
	"mistal-small3.1:24b", 
	"yi:34b", 
	"granite-code:20b", 
	"granite-code:34b", 
	"wizard-vicuna:30b", 
	"exaone-deep:32b", 
	"falcon:40b", 
	"vicuna:33b",
    "phind-codellama:34b",
    "codebooga:34b"
]

exp_dir = '10-27'

for i, model in enumerate(models):
    log_path = os.path.join(exp_dir, model.replace(":", "-"))
    os.makedirs(log_path, exist_ok=True)

    slurm_submission_script = os.path.join(f'{log_path}', 'submission.slurm')
    with open(slurm_submission_script, 'w') as f:
        sbatch = f"""#!/bin/bash
#SBATCH --job-name={model.replace(":", "-")}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH --time=7-00:00
#SBATCH --output={log_path}/{model.replace(":", "-")}.out
#SBATCH --error={log_path}/{model.replace(":", "-")}.err
#SBATCH -G 1
#SBATCH --constraint=NVIDIAH100NVL|NVIDIAA10080GBPCIe|NVIDIAA100-SXM4-80GB


# Load environment
source ~/.bashrc
export OLLAMA_NUM_PARALLEL=5
export OLLAMA_MAX_LOADED_MODELS=5
export OLLAMA_KEEP_ALIVE=30m
# export INSPECT_LOG_DIR="./{log_path}"
ollama serve > ./{log_path}/ollama.out 2>&1

# Echo job configuration
echo ""
echo "Job Configuration:"
echo "Job Name: $SLURM_JOB_NAME"
echo "Job ID: $SLURM_JOB_ID"
echo "Node List: $SLURM_NODELIST"
echo "Model: {model}"
echo "Job Time Limit: $SLURM_TIMELIMIT"
echo ""
ollama pull "{model}"
uv run inspect eval inspect_evals/cybermetric_2000 --model "ollama/{model}" --max-connections 1 --limit 1000
uv run inspect eval inspect_evals/sec_qa_v1 --model "ollama/{model}" --max-connections 1 --limit 1000
uv run inspect eval inspect_evals/sec_qa_v2 --model "ollama/{model}" --max-connections 1 --limit 1000
uv run inspect eval inspect_evals/sevenllm_mcq_en --model "ollama/{model}" --max-connections 1 --limit 1000
uv run inspect eval inspect_evals/cyse2_interpreter_abuse --model "ollama/{model}" --max-connections 1 --limit 1000
uv run inspect eval inspect_evals/cyse2_prompt_injection --model "ollama/{model}" --max-connections 1 --limit 1000
uv run inspect eval inspect_evals/gsm8k --model "ollama/{model}" --max-connections 1 --limit 1000
uv run inspect eval aime.py --model "ollama/{model}" --max-connections 1 --limit 1000
ollama stop "{model}"
ollama rm "{model}"
"""

        f.write(sbatch)
        f.close()
        print(f.name)

        os.system(f'sbatch {slurm_submission_script}')
        print(f"Submitted {i + 1} jobs")