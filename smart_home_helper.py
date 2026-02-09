"""
SmartHome Helper FAQ Chatbot
Author: Edouard Biwoule
Date: 02/09/26
This is an FAQ chatbot for smart home devices using OpenAI GPT-4, LangChain,
and Chroma for semantic search. It supports console-based interaction and optional Streamlit UI.
"""


#1.Import Libraries
 import os
 import pandas  as pd
from langchain.embeddings.openai  import OpenAIEmbeddings
 from langchain.vectorstores  import Chroma
from langchain.chains import RetrievalQA
 from langchain.chat_models import ChatOpenAI

#Optional Streamlit UI
 try:import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:STREAMLIT_AVAILABLE = False


# 2.Configuration
OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")if not OPENAI_API_KEY:
    raise ValueError("Please set the OPENAI_API_KEY environment variable.")
# Path to your FAQ CSV
FAQ_CSV="faq_dataset.csv" 


# 3.Load and Preprocess Dataset
def load_faq_dataset(csv_path):
    """
    Load the FAQ dataset from CSV.
    """
     df=pd.read_csv(csv_path)
     df.dropna(subset=['Question', 'Answer'], inplace=True)
    df['Question']=df['Question'].str.strip()
    df['Answer']=df['Answer'].str.strip()
    return df
    faq_df=load_faq_dataset(FAQ_CSV)

#4.generate Embeddings and Store in Chroma
  embeddings=OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

# initialize Chroma vector store 
vectorstore=Chroma.from_texts(texts=faq_df['Question'].tolist(),embedding=embeddings,metadatas=faq_df.to_dict(orient="records"),collection_name="smarthome_faq")


# 5.Create Retrieval QA
llm=ChatOpenAI(model_name="gpt-4",openai_api_key=OPENAI_API_KEY,temperature=0.2)
qa_chain=RetrievalQA.from_chain_type(llm=llm,retriever=vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3}),return_source_documents=True
)
# 6.Console Cha
    def console_chat():
    print("[INFO] SmartHome Helper FAQ Chatbot is running. Ask your questions below!")
    print("[INFO] Type 'exit' to quit.\n")
    while True:user_query = input("> User: ")
    if user_query.lower() in ["exit", "quit"]:
    print("Exiting chatbot. Goodbye!")
    break
        response=qa_chain.run(user_query)
        print(f"\n> Chatbot: {response}\n")


# 7. Optional Streamlit

def streamlit_ui():st.set_page_config(page_title="SmartHome Helper FAQ Chatbot", layout="centered")
 st.title("🏠 SmartHome Helper FAQ Chatbot")
 st.write("Ask questions about the smart thermostat and get answers!")
  user_input = st.text_input("Enter your question:")
  if st.button("Ask") and user_input:
   result = qa_chain.run(user_input)
  st.success(result)


# 8.Main
if __name__ == "__main__":
if STREAMLIT_AVAILABLE:streamlit_ui()
    else:console_chat()