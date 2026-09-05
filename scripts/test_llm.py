from cisrag.pipeline.llm import OllamaLLM
from cisrag.utils.config import load_all

cfg = load_all()
llm = OllamaLLM(cfg["pipeline"])

response = llm.generate(
    system_prompt="You are a helpful assistant. Be concise.",
    user_prompt="What is 2+2?",
)
print(response)