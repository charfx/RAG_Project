from langchain_community import docstore

import main
from src.data_loader import load_all_documents
from src.embedding import Embedding_Pipline

if __name__=='__main__':
    ## loading documents:
    docs=load_all_documents("data/Pdf_files")
    ##chunking them :
    chunks=Embedding_Pipline().Chunking_docus(docs)
    ##vectorizing them : 
    Vectors=Embedding_Pipline().Embedding_chunks(chunks)
    print(docs)
