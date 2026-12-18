---
name: local-research
description: Research the local knowledge base methodically and cite the files that support an answer.
---
# Local research

Use this process for questions that may depend on local reference material:

1. If the user does not identify a file, call `list_knowledge_files` when you need to understand the available material.
2. Use `read_knowledge` to find relevant passages across the knowledge base.
3. Use `read_knowledge_file` when the user names a file, requests its complete contents, or needs more context from a matching source.
4. State which `SOURCE:` files support your answer. Clearly label any conclusion that is an inference rather than a directly stated fact.

Never claim that a file says something you did not retrieve. The knowledge tools are read-only.
