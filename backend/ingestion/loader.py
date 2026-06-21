"""Load Vendora knowledge-base markdown docs with YAML frontmatter."""

from __future__ import annotations

from pathlib import Path

import frontmatter

from backend.models import Document


def load_documents(docs_dir: str | Path) -> list[Document]:
    """Read every ``*.md`` file in ``docs_dir`` into a :class:`Document`.

    Each file must carry frontmatter with ``doc_id``, ``title``, and
    ``category``. Missing fields fall back to sensible defaults derived from the
    filename so a malformed doc degrades gracefully rather than crashing ingest.
    """
    root = Path(docs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Docs directory not found: {root.resolve()}")

    documents: list[Document] = []
    for path in sorted(root.glob("*.md")):
        post = frontmatter.load(path)
        meta = post.metadata
        doc_id = str(meta.get("doc_id") or path.stem)
        title = str(meta.get("title") or path.stem.replace("-", " ").title())
        category = str(meta.get("category") or "Uncategorized")
        body = post.content.strip()
        if not body:
            continue
        documents.append(
            Document(
                doc_id=doc_id,
                title=title,
                category=category,
                source_path=str(path.as_posix()),
                body=body,
            )
        )

    if not documents:
        raise ValueError(f"No markdown documents found in {root.resolve()}")
    return documents
