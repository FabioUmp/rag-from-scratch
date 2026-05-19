from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA
from langchain_openai import OpenAIEmbeddings
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
import os

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")

document_paths = [
    "paracetamol.txt",
    "dipirona.txt",
]

documents = []

for path in document_paths:
    loader = TextLoader(path)
    docs = loader.load()

    for doc in docs:
        doc.metadata["medicamento"] = (
            path.split("/")[-1].replace(".txt", "")
        )

    documents.extend(docs)

print(f"Total de paginas carregadas: {len(documents)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Total de chunks gerados: {len(chunks)}")

for chunk in chunks:
    texto = chunk.page_content.lower()

    if (
        "identificação do medicamento" in texto
        or "composição" in texto
    ):
        chunk.metadata["categoria"] = "identificacao"

    elif (
        "indicação" in texto
        or "para que este medicamento é indicado" in texto
    ):
        chunk.metadata["categoria"] = "indicacao"

    elif (
        "como este medicamento funciona" in texto
        or "ação" in texto
    ):
        chunk.metadata["categoria"] = "como_funciona"

    elif (
        "contraindicação" in texto
        or "quando não devo usar" in texto
    ):
        chunk.metadata["categoria"] = "contraindicacao"

    elif (
        "advertência" in texto
        or "precaução" in texto
        or "o que devo saber antes de usar" in texto
    ):
        chunk.metadata["categoria"] = (
            "advertencias_precaucoes"
        )

    elif (
        "interação" in texto
        or "interações medicamentosas" in texto
    ):
        chunk.metadata["categoria"] = "interacoes"

    elif (
        "dose" in texto
        or "posologia" in texto
        or "como devo usar" in texto
    ):
        chunk.metadata["categoria"] = (
            "posologia_modo_uso"
        )

    elif (
        "reações adversas" in texto
        or "quais os males" in texto
    ):
        chunk.metadata["categoria"] = (
            "reacoes_adversas"
        )

    else:
        chunk.metadata["categoria"] = "outros"

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=openai_api_key
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_bulas",
)

print("Vector store criado e persistido em ./chroma_bulas")

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query: str, docs: list, top_k: int = 4) -> list:
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked[:top_k]]

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 20}
)


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=groq_api_key
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
)

print("RAG farmacêutico inicializado com sucesso")

def perguntar(pergunta: str) -> None:
    pergunta = "Um jogador pode usar a mão para marcar um gol?"

    print("Pergunta:")
    print(pergunta)

    print("\nResposta do Agente:")
    resposta = qa_chain.invoke(pergunta)
    print(resposta)

    print("\nTrechos utilizados como contexto:\n")
    docs = retriever.invoke(pergunta)
    for i, doc in enumerate(docs, start=1):
        print(f"--- Trecho {i} ---")
        print(f"Fonte: {doc.metadata.get('source', 'Documento desconhecido')}")
        print(f"Página: {doc.metadata.get('page', 'N/A')}")
        print("Conteúdo:")
        print(doc.page_content)
        print()


if __name__ == "__main__":
 
    perguntar("Qual é a posologia recomendada do paracetamol para adultos?")

    print("=" * 60)
    
    perguntar("Quais são as contraindicações da dipirona?")

