"""Custom Azure OpenAI LLM wrapper for OpenEvolve"""
import os
from openai import AzureOpenAI
from openevolve.llm.openai import OpenAILLM

class AzureLLM(OpenAILLM):
    """Azure OpenAI LLM that properly uses AzureOpenAI client"""

    def __init__(self, model_config):
        # Initialize all required attributes from model_config
        self.model = os.getenv('AZURE_OPENAI_DEPLOYMENT', 'gpt-5.4')
        self.system_message = model_config.system_message
        self.temperature = model_config.temperature
        self.top_p = model_config.top_p
        self.max_tokens = model_config.max_tokens
        self.timeout = model_config.timeout
        self.retries = model_config.retries
        self.retry_delay = model_config.retry_delay
        self.api_base = model_config.api_base
        self.api_key = os.getenv('AZURE_OPENAI_API_KEY')
        self.random_seed = getattr(model_config, "random_seed", None)
        self.reasoning_effort = getattr(model_config, "reasoning_effort", None)

        # Create Azure OpenAI client
        max_retries = self.retries if self.retries is not None else 0
        self.client = AzureOpenAI(
            api_key=self.api_key,
            api_version=os.getenv('AZURE_OPENAI_API_VERSION'),
            azure_endpoint=os.getenv('AZURE_OPENAI_ENDPOINT'),
            timeout=self.timeout,
            max_retries=max_retries
        )
