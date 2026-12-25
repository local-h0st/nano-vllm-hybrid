from queue import Queue
from threading import Thread

from huggingface_hub import snapshot_download

from nanovllm import SamplingParams
from nanovllm.llm import LLM
from transformers import AutoTokenizer


def start_llm(model="Qwen/Qwen3.5-0.8B"):
    # noinspection PyNoneFunctionAssignment
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model,
        local_files_only=True,
    )
    model_path = snapshot_download(
        repo_id=model,
        allow_patterns=["*.safetensors", "*.json"],
        local_files_only=True,
    )
    llm = LLM(
        model_path,
        enforce_eager=True,
        max_num_batched_tokens=512,
        max_num_seqs=8,
        num_delta_net_cache_slots=16  # TODO 现在是手动指定，后面交给 warmup 去自己决定改如何划分 state pool 和 kv cache 显存分配
    )
    return tokenizer, llm


def submit_prompt(tokenizer, sampling_params: SamplingParams, q: Queue):
    while True:
        prompt = input()
        prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        q.put((prompt, sampling_params))



if __name__ == "__main__":
    tokenizer, llm = start_llm("Qwen/Qwen3.5-2B")
    sampling_params = SamplingParams(
        temperature=0.001,
        max_tokens=500,
        ignore_eos=False,
    )

    prompt_pool = Queue()

    thread = Thread(target=submit_prompt, args=(tokenizer, sampling_params, prompt_pool), daemon=True)
    thread.start()

    llm.serve(prompt_pool)
