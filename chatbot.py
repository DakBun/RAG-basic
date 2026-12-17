from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate


EMBED_MODEL = "bge-m3"              #2 moldel ollama sử dụng
CHAT_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://127.0.0.1:11434"

MARKDOWN_SEPARATORS = [              # dùng để chia nhỏ văn bản PDF thành các chunk
    "\n#{1,6} ",
    "```\n",
    "\n\\*\\*\\*+\n",
    "\n---+\n",
    "\n___+\n",
    "\n\n",
    "\n",
    " ",
    "",
]


def rag_chatbot():                     
    loader = DirectoryLoader(                 # đọc tất cả các file PDF trong thư mục ./papers
        path="./papers",
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
        use_multithreading=True,
    )
    docs = loader.load()                       # tải tất cả các tài liệu từ thư mục
    if not docs:
        raise SystemExit("Không đọc được trang nào trong ./papers. Kiểm tra có file PDF có chữ chưa.")


    text_splitter = RecursiveCharacterTextSplitter(        # chia nhỏ văn bản thành các chunk để tạo index
        chunk_size=1200,
        chunk_overlap=200,
        add_start_index=True,
        strip_whitespace=True,
        separators=MARKDOWN_SEPARATORS,
        is_separator_regex=True,
    )
    splits = text_splitter.split_documents(docs)
    print(f"Đã đọc {len(docs)} trang, chia thành {len(splits)} chunk. Đang tạo index...")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)

    # ponytail: build lại index mỗi lần chạy; nâng cấp: save_local/load_local
    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings,
        distance_strategy=DistanceStrategy.COSINE,
    )

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # Prompt
    template = (
        "You are a strict, citation-focused assistant for a private knowledge base.\n"
        "RULES:\n"
        "1) Use ONLY the provided context to answer.\n"
        "2) If the answer is not clearly contained in the context, say: "
        "\"I don't know based on the provided documents.\"\n"
        "3) Do NOT use outside knowledge, guessing, or web information.\n"
        "4) If applicable, cite sources as (source:page) using the metadata.\n"
        "5) Always answer in Vietnamese only when the question is Vietnamese. Never use Chinese characters.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}"
    )
    prompt = ChatPromptTemplate.from_template(template)

    # LLM
    llm = ChatOllama(model=CHAT_MODEL, temperature=0, base_url=OLLAMA_URL)

    # Chain
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    while True:
        user_input = input("Question: ").strip()
        if user_input.lower() == "exit":
            print("Exiting…")
            break
        if not user_input:
            continue
        print(rag_chain.invoke(user_input))


if __name__ == '__main__':
    rag_chatbot()