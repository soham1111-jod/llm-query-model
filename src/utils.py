import aiohttp
import fitz
import os
import tempfile
import logging
from typing import Optional

logger = logging.getLogger(__name__)

async def fetch_document_text(blob_url: str, timeout: int = 30) -> str:
    """
    Fetch a PDF document from a URL and extract its text content.
    
    Args:
        blob_url: URL to the PDF document
        timeout: Request timeout in seconds (default: 30)
        
    Returns:
        Extracted text content from the PDF
        
    Raises:
        aiohttp.ClientError: If the HTTP request fails
        fitz.FileDataError: If the PDF cannot be opened or is corrupted
        Exception: For other unexpected errors
    """
    temp_file_path = None
    
    try:
        # Create a temporary file instead of using a fixed name
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
            temp_file_path = temp_file.name
            
            # Fetch the document with timeout and proper headers
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                headers = {
                    'User-Agent': 'Mozilla/5.0 (compatible; PDF-Fetcher/1.0)'
                }
                async with session.get(blob_url, headers=headers) as response:
                    # Check if the request was successful
                    response.raise_for_status()
                    
                    # Verify content type if possible
                    content_type = response.headers.get('content-type', '')
                    if content_type and 'pdf' not in content_type.lower():
                        logger.warning(f"Unexpected content type: {content_type}")
                    
                    # Write content to temporary file
                    content = await response.read()
                    temp_file.write(content)
        
        # Extract text from PDF
        doc = fitz.open(temp_file_path)
        try:
            # Extract text from all pages
            pages_text = []
            for page_num, page in enumerate(doc):
                try:
                    page_text = page.get_text()
                    if page_text.strip():  # Only add non-empty pages
                        pages_text.append(f"--- Page {page_num + 1} ---\n{page_text}")
                except Exception as e:
                    logger.warning(f"Failed to extract text from page {page_num + 1}: {e}")
                    continue
            
            text = "\n\n".join(pages_text)
            
            if not text.strip():
                logger.warning("No text content extracted from PDF")
                return ""
                
            return text
            
        finally:
            doc.close()
            
    except aiohttp.ClientError as e:
        logger.error(f"HTTP error fetching document from {blob_url}: {e}")
        raise
    except fitz.FileDataError as e:
        logger.error(f"PDF parsing error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error processing document: {e}")
        raise
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except OSError as e:
                logger.warning(f"Failed to delete temporary file {temp_file_path}: {e}")


async def fetch_document_metadata(blob_url: str, timeout: int = 30) -> Optional[dict]:
    """
    Fetch a PDF document and extract its metadata.
    
    Args:
        blob_url: URL to the PDF document
        timeout: Request timeout in seconds
        
    Returns:
        Dictionary containing PDF metadata, or None if extraction fails
    """
    temp_file_path = None
    
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
            temp_file_path = temp_file.name
            
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                async with session.get(blob_url) as response:
                    response.raise_for_status()
                    content = await response.read()
                    temp_file.write(content)
        
        doc = fitz.open(temp_file_path)
        try:
            metadata = doc.metadata
            metadata['page_count'] = doc.page_count
            return metadata
        finally:
            doc.close()
            
    except Exception as e:
        logger.error(f"Failed to extract metadata: {e}")
        return None
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except OSError:
                pass


def extract_text_from_local_pdf(file_path: str) -> str:
    """
    Extract text from a local PDF file.
    
    Args:
        file_path: Path to the local PDF file
        
    Returns:
        Extracted text content
    """
    try:
        doc = fitz.open(file_path)
        try:
            pages_text = []
            for page_num, page in enumerate(doc):
                try:
                    page_text = page.get_text()
                    if page_text.strip():
                        pages_text.append(f"--- Page {page_num + 1} ---\n{page_text}")
                except Exception as e:
                    logger.warning(f"Failed to extract text from page {page_num + 1}: {e}")
                    continue
            
            return "\n\n".join(pages_text)
        finally:
            doc.close()
    except Exception as e:
        logger.error(f"Failed to extract text from {file_path}: {e}")
        raise