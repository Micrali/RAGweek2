import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
# from langchain_community.memory import ConversationBufferMemory, ConversationSummaryMemory
# from langchain.chains import ConversationChain
from langchain_classic.memory import (
    ConversationBufferMemory,
    ConversationSummaryMemory,
)
from langchain_classic.chains import ConversationChain

# ===================== 环境配置 =====================
load_dotenv()

assert os.getenv("DEEPSEEK_API_KEY")
assert os.getenv("DEEPSEEK_BASE_URL")
assert os.getenv("DEEPSEEK_MODEL")
assert os.getenv("LANGSMITH_API_KEY")

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "RAG-Agent-DeepSeek"

# ===================== 模型初始化 =====================
deepseek_llm = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
    model_name=os.getenv("DEEPSEEK_MODEL"),
    temperature=0.1,
)

buffer_memory = ConversationBufferMemory()
buffer_chain = ConversationChain(llm=deepseek_llm, memory=buffer_memory, verbose=True)

# 方式2：Summary Memory（将历史压缩为摘要）
summary_memory = ConversationSummaryMemory(llm=deepseek_llm)
summary_chain = ConversationChain(llm=deepseek_llm, memory=summary_memory, verbose=True)

###使用memory
# 进行多轮对话测试（建议至少10轮）
test_messages = [
    "你好，我叫小明，我是一名大三学生",
    "我的专业是计算机科学",
    "我最近在学习机器学习",
    "我对NLP方向特别感兴趣",
    "你能推荐一些NLP的学习资源吗？",
    "我之前学过Python和Java",
    "我想做一个文本分类的项目",
    "你还记得我叫什么名字吗？",
    "你还记得我的专业是什么吗？",
    "根据我之前告诉你的信息，你觉得我适合做什么方向的研究？",
]

print("=== Buffer Memory 测试 ===")
for msg in test_messages:
    response = buffer_chain.predict(input=msg)
    print(f"用户: {msg}")
    print(f"AI: {response}\n")

print("=== Summary Memory 测试 ===")
for msg in test_messages:
    response = summary_chain.predict(input=msg)
    print(f"用户: {msg}")
    print(f"AI: {response}\n")
