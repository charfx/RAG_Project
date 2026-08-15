from langchain_community.document_loaders import PyPDFLoader,TextLoader,CSVLoader,Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader
from pathlib import Path
from typing import List,Any


def load_all_documents(data_dir:str) -> List[Any]:

    """
    load all supported files from the data director and convert to langchain
    documents structrued : PDF , TXT ,CSV , WORD EXCEL JSON :
    """
    data_path=Path(data_dir).resolve()
    print(f"Debut data path {data_path}")
    documents = []
    pdffiles=list(data_path.glob('**/*.pdf'))
    print(f"debug found {len(pdffiles)}")
    for pdffile in pdffiles:
        print(f"DEBUG loading pdf {pdffile}")
        try:
            loader=PyPDFLoader(str(pdffile))
            loaded=loader.load()
            print(f"loaded {len(loaded)}")
            documents.extend(loaded)
        except Exception as e:
            raise
    return documents