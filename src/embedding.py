from pydoc import text
from typing import List,Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from torch import chunk
from src.data_loader import load_all_documents


class Embedding_Pipline:
    def __init__(self,model_name:str='all-MiniLM-L6-v2',chunk_size:int=1000,chunk_overlap:int=200) :
        self.chunk_size=chunk_size
        self.chunk_overlap=chunk_overlap
        self.model=SentenceTransformer(model_name)
        print(f"INFO laoded embedding model info {model_name}")

    def Chunking_docus(self,document: List[Any]) -> List[Any]:
        splitter=RecursiveCharacterTextSplitter(
        chunk_size=self.chunk_size,
        chunk_overlap=self.chunk_overlap,
        length_function=len,
        separators=["\n\n","\n"," ",""]
        )
        chunks=splitter.split_documents(document)
        return chunks 
    def Embedding_chunks(self,chunks : List[Any]) -> np.ndarray :
        texts=[chunk.page_content for chunk in chunks] 
        print(f"generating embeding for {len(texts)}")
        embeddings=self.model.encode(texts,show_progress_bar=True,convert_to_numpy=True)
        print(f"info embedding shape {embeddings.shape}")
        return embeddings