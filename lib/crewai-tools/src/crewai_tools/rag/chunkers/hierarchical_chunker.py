from typing import Optional

from crewai_tools.rag.chunkers.base_chunker import BaseChunker


class HierarchicalChunker(BaseChunker):
    def __init__(
        self,
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        separators: list[str] | None = None,
        keep_separator: bool = True,
        parent_chunk_size: int = 4000,
        max_levels: int = 2,
    ):
        if separators is None:
            separators = [
                "\n\n\n",  # Major sections
                "\n\n",  # Paragraph breaks
                "\n",  # Line breaks
                ". ",  # Sentence endings
                "! ",  # Exclamation endings
                "? ",  # Question endings
                "; ",  # Semicolon breaks
                ", ",  # Comma breaks
                " ",  # Word breaks
                "",  # Character level
            ]
        super().__init__(chunk_size, chunk_overlap, separators, keep_separator)
        self._parent_chunk_size = parent_chunk_size
        self._max_levels = max_levels

    def chunk(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []

        leaf_chunks = self._splitter.split_text(text)

        if self._max_levels <= 1 or len(leaf_chunks) <= 1:
            return leaf_chunks

        all_chunks = leaf_chunks.copy()

        current_level_chunks = leaf_chunks
        parent_overlap = self._chunk_overlap * 2

        for level in range(1, self._max_levels):
            parent_chunks = self._create_parent_chunks(
                current_level_chunks,
                self._parent_chunk_size * (level + 1),
                parent_overlap,
            )

            if not parent_chunks or len(parent_chunks) >= len(current_level_chunks):
                break

            all_chunks.extend(parent_chunks)
            current_level_chunks = parent_chunks
            parent_overlap *= 2

        return all_chunks

    def _create_parent_chunks(
        self,
        child_chunks: list[str],
        parent_chunk_size: int,
        overlap: int,
    ) -> list[str]:
        if not child_chunks:
            return []

        parent_chunks = []
        current_parent = []
        current_size = 0

        for i, child in enumerate(child_chunks):
            child_size = len(child)

            if current_size + child_size > parent_chunk_size and current_parent:
                parent_text = "\n\n".join(current_parent)
                parent_chunks.append(parent_text)

                if overlap > 0 and current_parent:
                    overlap_text = "\n\n".join(current_parent[-2:])
                    overlap_size = len(overlap_text)
                    if overlap_size <= overlap:
                        current_parent = [overlap_text]
                        current_size = overlap_size
                    else:
                        current_parent = [child]
                        current_size = child_size
                else:
                    current_parent = [child]
                    current_size = child_size
            else:
                current_parent.append(child)
                current_size += child_size + 2

        if current_parent:
            parent_text = "\n\n".join(current_parent)
            parent_chunks.append(parent_text)

        return parent_chunks

