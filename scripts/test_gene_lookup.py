from cisrag.sources.knowledge_base import KnowledgeBaseSource
from cisrag.utils.config import load_all

cfg = load_all()
kb = KnowledgeBaseSource(cfg["retrieval"])

r = kb.search_gene("Which organ is CFTR active in?")
print(r.score, r.content, r.metadata)