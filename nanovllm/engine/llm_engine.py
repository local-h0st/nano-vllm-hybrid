import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def step_mixed(self):
        seqs = self.scheduler.schedule_mixed()
        num_prefill_tokens = sum(seq.num_scheduled_tokens for seq in seqs if seq.is_prefill)
        num_decode_tokens = sum(seq.num_scheduled_tokens for seq in seqs if not seq.is_prefill)
        token_ids = self.model_runner.call("run_mixed", seqs)
        self.scheduler.postprocess_mixed(seqs, token_ids)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_prefill_tokens, num_decode_tokens


    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_peak = decode_peak = total_peak = 0.
        step = 1
        print("\nstart generate()\n########")
        while not self.is_finished():
            print(f"step: {step}")
            t = perf_counter()

            import dbg
            if dbg._USE_MIXED_SCHEDULE:
                output, num_prefill_tokens, num_decode_tokens = self.step_mixed()
            else:
                output, num_tokens = self.step()
                num_prefill_tokens = max(num_tokens, 0)
                num_decode_tokens = max(-num_tokens, 0)

            elapsed = perf_counter() - t
            prefill_throughput = num_prefill_tokens / elapsed
            prefill_peak = prefill_throughput if prefill_throughput > prefill_peak else prefill_peak
            decode_throughput = num_decode_tokens / elapsed
            decode_peak = decode_throughput if decode_throughput > decode_peak else decode_peak
            total_throughput = prefill_throughput + decode_throughput
            total_peak = total_throughput if total_throughput > total_peak else total_peak
            print(f"Budget {num_prefill_tokens + num_decode_tokens} of budget {self.scheduler.max_num_batched_tokens} = (p){num_prefill_tokens} + (d){num_decode_tokens}\n")
            # pbar.set_postfix({
            #     "Step": f"{step}",
            #     "Budget": f"{num_prefill_tokens + num_decode_tokens} of budget {self.scheduler.max_num_batched_tokens} = (p){num_prefill_tokens} + (d){num_decode_tokens}",
            #     "Prefill": f"{int(prefill_throughput)}tok/s (Peak {int(prefill_peak)})",
            #     "Decode": f"{int(decode_throughput)}tok/s (Peak {int(decode_peak)})",
            #     "Total": f"{int(total_throughput)}tok/s (Peak {int(total_peak)})",
            # })
            step += 1

            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
