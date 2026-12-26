"""Answer generation as a LangChain (LCEL) chain:

    {"context": retriever | format_docs, "question": passthrough} | prompt | llm | StrOutputParser

LLM back-ends (pick with RAG_LLM):
  hf:<model>      a local Hugging Face instruct model run with transformers (default
                  Qwen/Qwen2.5-1.5B-Instruct). Free, no API key.
  openai:<model>  any OpenAI-compatible endpoint (OPENAI_BASE_URL, OPENAI_API_KEY), e.g. a local
                  Ollama server at http://localhost:11434/v1
  extractive      no LLM: returns the context sentence that best overlaps the question. A baseline,
                  and the fallback that keeps the API usable without a model.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnableParallel, RunnablePassthrough

from .text import tokens

SYSTEM = ("You answer questions using only the context. Reply with the shortest exact phrase from "
          "the context that answers the question, with no explanation. If the context does not "
          "contain the answer, reply exactly: I don't know")
CLOSED_BOOK_SYSTEM = ("Answer the question with the shortest possible phrase and no explanation. "
                      "If you are not sure, reply exactly: I don't know")

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "Context:\n{context}\n\nQuestion: {question}")])
CLOSED_BOOK_PROMPT = ChatPromptTemplate.from_messages([("system", CLOSED_BOOK_SYSTEM), ("human", "Question: {question}")])


def format_docs(docs) -> str:
    return "\n\n".join(f"[{i}] {d.metadata.get('title', '')}: {d.page_content}" for i, d in enumerate(docs, 1))


def _messages(pv) -> list[dict]:
    role = {"system": "system", "human": "user", "ai": "assistant"}
    msgs = pv.to_messages() if isinstance(pv, ChatPromptValue) else pv
    return [{"role": role.get(m.type, "user"), "content": m.content} for m in msgs]


@lru_cache(maxsize=2)
def _hf_pipeline(model: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    mdl = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32)
    mdl.eval()
    return tok, mdl


def hf_llm(model: str = "Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens: int = 32) -> Runnable:
    def run(pv) -> str:
        import torch
        tok, mdl = _hf_pipeline(model)
        enc = tok.apply_chat_template(_messages(pv), add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
        with torch.no_grad():
            out = mdl.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return RunnableLambda(run, name=f"hf:{model}")


def openai_llm(model: str) -> Runnable:
    import httpx
    base = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    key = os.environ.get("OPENAI_API_KEY", "ollama")

    def run(pv) -> str:
        r = httpx.post(f"{base}/chat/completions", timeout=120, headers={"Authorization": f"Bearer {key}"},
                       json={"model": model, "messages": _messages(pv), "temperature": 0, "max_tokens": 64})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    return RunnableLambda(run, name=f"openai:{model}")


SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def extractive_llm(min_overlap: float = 0.35) -> Runnable:
    """No-LLM baseline: the context sentence sharing the most content words with the question."""
    def run(pv) -> str:
        text = _messages(pv)[-1]["content"]
        context, _, question = text.rpartition("\n\nQuestion: ")
        q = set(tokens(question))
        best, best_score = "", 0.0
        for para in context.split("\n\n"):
            para = para.split(": ", 1)[-1]
            for sent in SENT_RE.split(para):
                score = len(q & set(tokens(sent))) / max(1, len(q))
                if score > best_score:
                    best, best_score = sent, score
        return best if best_score >= min_overlap else "I don't know"
    return RunnableLambda(run, name="extractive")


def make_llm(spec: str | None = None) -> Runnable:
    spec = spec or os.environ.get("RAG_LLM", "extractive")
    kind, _, model = spec.partition(":")
    if kind == "hf":
        return hf_llm(model or "Qwen/Qwen2.5-1.5B-Instruct")
    if kind == "openai":
        return openai_llm(model or "llama3.2")
    return extractive_llm()


def rag_chain(retriever, llm: Runnable, gate=None) -> Runnable:
    """Returns {"answer", "docs"} so the caller can show sources and score faithfulness.

    With a gate, the chain first checks whether the retrieved chunks can answer the question;
    when they can't, it returns "I don't know" without calling the LLM (RunnableBranch).
    """
    retrieve = RunnableParallel(docs=retriever, question=RunnablePassthrough())
    answer = ({"context": lambda x: format_docs(x["docs"]), "question": lambda x: x["question"]}
              | PROMPT | llm | StrOutputParser())
    with_answer = RunnablePassthrough.assign(answer=answer)
    if gate is None:
        return retrieve | with_answer

    def check(x):
        ok, score = gate.answerable(x["question"], x["docs"])
        return {**x, "answerable": ok, "gate_score": score}

    abstain = RunnableLambda(lambda x: {**x, "answer": "I don't know"})
    return retrieve | RunnableLambda(check) | RunnableBranch((lambda x: x["answerable"], with_answer), abstain)


def closed_book_chain(llm: Runnable) -> Runnable:
    """The same model with no retrieval, to measure what retrieval adds."""
    return ({"question": RunnablePassthrough()} | CLOSED_BOOK_PROMPT | llm | StrOutputParser())
