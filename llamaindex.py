import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llama_index.core import PromptTemplate
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.retrievers import AutoMergingRetriever, QueryFusionRetriever
from llama_index.postprocessor.dashscope_rerank import DashScopeRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core import (
    VectorStoreIndex,
    KeywordTableIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings,
    load_index_from_storage,
)
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.query_engine import TransformQueryEngine
from llama_index.core.evaluation import RetrieverEvaluator, get_retrieval_results_df

from langchain_community.chat_models import ChatTongyi
from llama_index.embeddings.dashscope import (
    DashScopeEmbedding,
    DashScopeTextEmbeddingModels,
    DashScopeTextEmbeddingType,
)
from pydantic import SecretStr
from key_load.key_get import load_key
from llama_index.core import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer

# ========== 1. 全局配置 ==========
Settings.embed_model = DashScopeEmbedding(
    model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V2,
    text_type=DashScopeTextEmbeddingType.TEXT_TYPE_DOCUMENT,
    api_key=load_key("BAILIAN_API_KEY"),
)
Settings.llm = ChatTongyi(
    model="qwen-plus",
    api_key=load_key("BAILIAN_API_KEY"),
)

# ========== 2. 构建/加载索引（持久化） ==========
PERSIST_DIR = "./storage"
if not os.path.exists(PERSIST_DIR):
    documents = SimpleDirectoryReader("resource").load_data()
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[2048, 512, 128])
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)

    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)

    vector_index = VectorStoreIndex(
        leaf_nodes,
        storage_context=storage_context,
        index_id="vector_index"
    )
    keyword_index = KeywordTableIndex(
        leaf_nodes,
        storage_context=storage_context,
        index_id="keyword_index"
    )

    storage_context.persist(persist_dir=PERSIST_DIR)
else:
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    vector_index = load_index_from_storage(storage_context, index_id="vector_index")
    keyword_index = load_index_from_storage(storage_context, index_id="keyword_index")

# ========== 3. 创建检索器 ==========
vector_retriever = vector_index.as_retriever(similarity_top_k=5)
keyword_retriever = keyword_index.as_retriever(similarity_top_k=5)

fusion_retriever = QueryFusionRetriever(
    retrievers=[vector_retriever, keyword_retriever],
    similarity_top_k=10,  # 每个检索器最多返回10个片段
    # 合并所有片段后，取前10个
    num_queries=1,  # 生成1个查询，每个查询最多检索10个片段
    use_async=False,
    verbose=True
)

auto_merging_retriever = AutoMergingRetriever(
    fusion_retriever,
    storage_context=storage_context,
    simple_ratio_thresh=0.5,# 简单合并阈值，用于判断是否需要合并
    verbose=True
)

# ========== 4. 创建查询引擎（含重排序） ==========
dashscope_rerank = DashScopeRerank(
    top_n=5,
    model="gte-rerank",
    api_key=load_key("BAILIAN_API_KEY"),
)

base_query_engine = RetrieverQueryEngine.from_args(
    retriever=auto_merging_retriever,
    node_postprocessors=[dashscope_rerank]
)


# ========== 5. 添加 HYDE 查询转换 ==========
hyde = HyDEQueryTransform(include_original=True)  # include_original 同时保留原查询
query_engine = TransformQueryEngine(base_query_engine, hyde)

#测试HYDE查询转换是否生效
# test_query = "SeaDroneSee Object v2的测试集有多少张"
# transformed_result = hyde(test_query)  # 必须调用并赋值
# print("原始查询:", transformed_result.original_query)
# print("假设文档内容:", transformed_result.hypothetical_document)

#
custom_qa_prompt = PromptTemplate(
    "上下文信息如下：\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "请根据上述上下文（而非先验知识）回答用户的问题。\n"
    "如果上下文中没有相关信息，请明确回答“无法从提供的论文中找到相关信息”。\n"
    "回答时请使用学术风格，尽量引用原文中的表述。\n"
    "用户问题：{query_str}\n"
    "回答："
)

response_synthesizer = get_response_synthesizer(
    text_qa_template=custom_qa_prompt,
    llm=Settings.llm,
)

custom_query_engine = RetrieverQueryEngine(
    retriever=auto_merging_retriever,
    response_synthesizer=response_synthesizer,
    node_postprocessors=[dashscope_rerank],
)

if hyde:
    from llama_index.core.query_engine import TransformQueryEngine
    final_query_engine = TransformQueryEngine(custom_query_engine, hyde)
else:
    final_query_engine = custom_query_engine

# 执行查询
response = final_query_engine.query("YOLOv8在对比实验与各个模型表现如何？")
contexts = [node.get_content() for node in response.source_nodes]
print("检索到的片段：")
for i, ctx in enumerate(contexts):
    print(f"--- 片段 {i+1} ---\n{ctx}\n")
print(response)



