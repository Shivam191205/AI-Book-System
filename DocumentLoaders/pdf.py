from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    
)

data = PyPDFLoader(r"C:\RAG\DocumentLoaders\GRU.pdf")
docs=data.load()

template= ChatPromptTemplate.from_messages(
    [("system","You are an AI that summarizes the text"),
        ("human","{data}")]
)

prompt=template.format_messages(data=docs[0].page_content)
result=model.invoke(prompt)

print(result.content)
