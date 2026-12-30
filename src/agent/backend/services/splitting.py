"""Split documents into chunks that know where they came from."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PositionedTextSplitter(RecursiveCharacterTextSplitter):
    """Record the `start_index` of each chunk, so that the text can be rebuilt from its overlapping chunks.

    The `add_start_index` of LangChain takes the first match in the overlap. A short paragraph that repeats the end of the
    previous chunk is then placed inside that chunk and gets lost when the text is rebuilt.
    """

    def create_documents(self, texts: list[str], metadatas: list[dict] | None = None) -> list[Document]:
        """Split the texts and add the position of each chunk to its metadata."""
        documents = []
        for text, metadata in zip(texts, metadatas or [{} for _ in texts], strict=True):
            end = 0
            for chunk in self.split_text(text):
                # Between two chunks there can only be whitespace. The last match that leaves no other gap loses no text.
                latest = end
                while text[latest : latest + 1].isspace():
                    latest += 1
                start = text.rfind(chunk, 0, latest + len(chunk))
                end = max(end, start + len(chunk))
                documents.append(Document(page_content=chunk, metadata={**metadata, "start_index": start}))
        return documents


def document_splitter() -> PositionedTextSplitter:
    """Return the splitter used for all uploads."""
    return PositionedTextSplitter(chunk_size=750, chunk_overlap=200, length_function=len, separators=["\n\n", "\n", ".", "!"])
