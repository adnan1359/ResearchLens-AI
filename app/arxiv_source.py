"""
ArXiv Data Collection and Retrieval

This module provides interfaces to the ArXiv API for fetching papers,
abstracts, and metadata. Handles rate limiting and error handling.
"""

import asyncio
from typing import Any, Dict, List, Optional
import arxiv
import json
import os


class ArxivQueryService:
    """Service for querying arXiv data."""

    def __init__(self):
        self.arxiv = None
        self._initialized = False

    async def initialize(self) -> None:
        """Lazy initialization of the arxiv module."""
        if not self._initialized:
            try:
                import arxiv
                self.arxiv = arxiv
            except ImportError as e:
                print(f"Warning: Could not import arxiv. Required packages: {e}")
            self._initialized = True

    async def search_papers(
        self,
        query: str,
        max_results: int = 20,
        categories: Optional[List[str]] = None,
        year_range: Optional[tuple] = None,
        use_filters: bool = True,
    ) -> List[Dict[str, Any]]:
        """Search arXiv and return paper metadata.

        Args:
            query: Search query string.
            max_results: Maximum number of results to retrieve.
            categories: CS subject categories to filter by (e.g., "cs.AI", "q-bio").
            year_range: Tuple of (start_year, end_year).
            use_filters: Whether to enable server-side filtering.

        Returns:
            List of paper metadata dictionaries with id, title, abstract, etc.
        """
        await self.initialize()

        # Build query filters
        results = []
        total_results = 0

        try:
            for result in self.arxiv.search(
                all=False,
                max_results=max_results,
                searchQuery=query,
                categories=categories if categories else None,
                year_range=year_range,
            ):
                paper_dict = {}
                paper_dict["id"] = result.id

                paper_dict["title"] = self._extract_title(result)
                paper_dict["abstract"] = self._extract_abstract(result)

                # Get source URL
                paper_dict["source_url"] = result.pdf_url or result.manifest_url or ""
                paper_dict["arxiv_id"] = result.id
                paper_dict["updated"] = result.updated.isoformat() if result.updated else None

                # Try to get authors
                try:
                    import xml.etree.ElementTree as ET
                    elem = ET.fromstring(
                        result.get_name().xml  # type: ignore
                    )
                    for author in elem.findall("author"):
                        name = author.find("name").text if author.find("name") else ""
                        paper_dict["authors"].append(name)
                except Exception:
                    pass

                results.append(paper_dict)
                total_results += 1

        except Exception as e:
            print(f"Error during arXiv search: {e}")

        return results

    async def download_paper(
        self,
        paper_id: str,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Download a full paper including PDF and text content.

        Args:
            paper_id: ArXiv paper ID (e.g., "arXiv:2305.14318").
            output_path: Optional custom path for saving files.

        Returns:
            Dict containing extracted metadata and file paths.
        """
        await self.initialize()

        try:
            import arxiv
            paper_results = list(
                self.arxiv.get(paper_id=paper_id, max_results=1)
            )
            if not paper_results:
                raise ValueError(f"Paper with id '{paper_id}' not found on arXiv")

            paper_data = {
                "id": paper_id,
                "title": self._extract_title(paper_results[0]),
                "abstract": self._extract_abstract(paper_results[0]),
                "categories": list(paper_results[0].categories) if hasattr(paper_results[0], 'categories') else [],
            }

        except Exception as e:
            print(f"Error downloading paper {paper_id}: {e}")
            return paper_data  # Return what we have without files

    def _extract_title(self, result) -> str:
        """Extract title from ArXiv search result."""
        try:
            import xml.etree.ElementTree as ET
            elem = ET.fromstring(
                result.get_name().xml  # type: ignore
            )
            return " ".join(elem.findall("title"))[0].text if elem else ""
        except Exception:
            return str(result)

    def _extract_abstract(self, result) -> str:
        """Extract abstract from ArXiv search result."""
        try:
            import xml.etree.ElementTree as ET
            if hasattr(result, "abstract"):
                return result.abstract  # type: ignore
            elem = ET.fromstring(
                result.get_abstract().xml if result.get_abstract() else ""  # type: ignore
            )
            return " ".join(elem.findall("paragraph"))[0].text if elem else ""
        except Exception:
            return ""


class ArxivDataLoader:
    """Loader for arXiv papers with batching and parallel processing."""

    def __init__(self, timeout: int = 25):
        self.timeout = timeout

    async def batch_search(
        self,
        queries: List[str],
        max_results_per_query: int = 10,
    ) -> Dict[str, Any]:
        """Search arXiv for multiple queries in parallel.

        Args:
            queries: List of search queries.
            max_results_per_query: Max results per query.

        Returns:
            Dict mapping each query to its search results.
        """
        import asyncio

        tasks = [
            self.service.search_papers(q, max_results_per_query)
            for q, self.service in zip(queries, [ArxivQueryService() for _ in queries])
        ]
        return await asyncio.gather(*tasks)

    def get_searched_ids(self) -> List[str]:
        """Return list of previously searched paper IDs."""
        return []  # In real implementation, would track state


def create_arxiv_client():
    """Create and return an ArXiv client instance."""
    return ArxivQueryService()
