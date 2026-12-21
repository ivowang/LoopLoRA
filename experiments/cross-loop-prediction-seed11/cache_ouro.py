"""Native vLLM 0.18 Ouro with probe buffers installed before CUDA capture."""

from vllm.model_executor.models.ouro import OuroForCausalLM

from .cache import install


class CrossLoopOuroForCausalLM(OuroForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1 or self.quant_config:
            raise ValueError("Expected native, unquantized single-GPU Ouro.")
        install(self, "ouro")
