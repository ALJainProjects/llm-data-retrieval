"""XML parser for LiverTox documents.

Parses NLM BITS Book Interchange DTD format XML files and extracts
relevant sections for LLM processing.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from lxml import etree


@dataclass
class ParsedSection:
    """A parsed section from the XML document."""
    title: str
    content: str
    subsections: dict[str, str] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    """Complete parsed LiverTox document."""
    drug_name: str
    file_path: str

    # Main sections
    overview: Optional[str] = None
    hepatotoxicity: Optional[str] = None
    mechanism_of_injury: Optional[str] = None
    outcome_and_management: Optional[str] = None
    product_information: Optional[str] = None
    chemical_structure: Optional[str] = None
    annotated_bibliography: Optional[str] = None

    # Raw full text for fallback
    full_text: str = ""

    # Metadata
    publication_date: Optional[str] = None
    last_updated: Optional[str] = None

    def get_extraction_context(self, max_chars: int = 50000) -> str:
        """Get concatenated text optimized for LLM extraction.

        Prioritizes the most relevant sections for hepatotoxicity extraction.
        """
        sections = []

        # Priority order for extraction
        if self.hepatotoxicity:
            sections.append(f"## Hepatotoxicity\n{self.hepatotoxicity}")

        if self.overview:
            sections.append(f"## Overview\n{self.overview}")

        if self.mechanism_of_injury:
            sections.append(f"## Mechanism of Injury\n{self.mechanism_of_injury}")

        if self.outcome_and_management:
            sections.append(f"## Outcome and Management\n{self.outcome_and_management}")

        if self.product_information:
            sections.append(f"## Product Information\n{self.product_information}")

        # Bibliography is large; only include if space permits
        if self.annotated_bibliography and len("\n\n".join(sections)) < max_chars * 0.7:
            sections.append(f"## Annotated Bibliography\n{self.annotated_bibliography}")

        result = "\n\n".join(sections)

        # Truncate if still too long
        if len(result) > max_chars:
            result = result[:max_chars] + "\n\n[TRUNCATED]"

        return result

    def get_full_context(self) -> str:
        """Get all available text without truncation."""
        return self.full_text


class LiverToxParser:
    """Parser for LiverTox XML documents."""

    # Namespaces used in LiverTox XML
    NAMESPACES = {
        'xlink': 'http://www.w3.org/1999/xlink',
    }

    def __init__(self):
        self._section_patterns = {
            'hepatotoxicity': re.compile(r'hepatotoxicity', re.IGNORECASE),
            'mechanism': re.compile(r'mechanism\s*(of\s*)?injury', re.IGNORECASE),
            'outcome': re.compile(r'outcome|management', re.IGNORECASE),
            'overview': re.compile(r'overview|introduction|background', re.IGNORECASE),
            'product': re.compile(r'product\s*information', re.IGNORECASE),
            'bibliography': re.compile(r'bibliography|references', re.IGNORECASE),
        }

    def parse_file(self, file_path: str | Path) -> ParsedDocument:
        """Parse a LiverTox XML file.

        Args:
            file_path: Path to the XML file

        Returns:
            ParsedDocument with extracted content

        Raises:
            FileNotFoundError: If file doesn't exist
            etree.XMLSyntaxError: If XML is malformed
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"XML file not found: {file_path}")

        # Extract drug name from filename
        drug_name = file_path.stem

        # Parse XML
        tree = etree.parse(str(file_path))
        root = tree.getroot()

        # Create document
        doc = ParsedDocument(
            drug_name=drug_name,
            file_path=str(file_path),
        )

        # Extract full text first
        doc.full_text = self._extract_all_text(root)

        # Extract publication date
        doc.publication_date = self._extract_publication_date(root)

        # Extract specific sections
        sections = self._extract_sections(root)

        doc.overview = sections.get('overview')
        doc.hepatotoxicity = sections.get('hepatotoxicity')
        doc.mechanism_of_injury = sections.get('mechanism')
        doc.outcome_and_management = sections.get('outcome')
        doc.product_information = sections.get('product')
        doc.annotated_bibliography = sections.get('bibliography')

        return doc

    def parse_directory(self, dir_path: str | Path) -> list[ParsedDocument]:
        """Parse all XML files in a directory.

        Args:
            dir_path: Path to directory containing XML files

        Returns:
            List of ParsedDocument objects
        """
        dir_path = Path(dir_path)
        documents = []

        for xml_file in sorted(dir_path.glob("*.xml")):
            try:
                doc = self.parse_file(xml_file)
                documents.append(doc)
            except Exception as e:
                # Log error but continue with other files
                print(f"Error parsing {xml_file}: {e}")

        return documents

    def _extract_all_text(self, root: etree._Element) -> str:
        """Extract all text content from the document."""
        # Get all text, joining with spaces
        text_parts = []
        for elem in root.iter():
            if elem.text:
                text_parts.append(elem.text.strip())
            if elem.tail:
                text_parts.append(elem.tail.strip())

        text = " ".join(filter(None, text_parts))
        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text)
        return text

    def _extract_publication_date(self, root: etree._Element) -> Optional[str]:
        """Extract publication date from metadata."""
        # Try various date elements
        for tag in ['pub-date', 'date']:
            date_elem = root.find(f".//{tag}")
            if date_elem is not None:
                year = date_elem.find("year")
                month = date_elem.find("month")
                day = date_elem.find("day")

                parts = []
                if year is not None and year.text:
                    parts.append(year.text)
                if month is not None and month.text:
                    parts.append(month.text.zfill(2))
                if day is not None and day.text:
                    parts.append(day.text.zfill(2))

                if parts:
                    return "-".join(parts)

        return None

    def _extract_sections(self, root: etree._Element) -> dict[str, str]:
        """Extract named sections from the document."""
        sections = {}

        # Find all sec elements (sections)
        for sec in root.iter('sec'):
            sec_id = sec.get('id', '')
            title_elem = sec.find('title')
            title = title_elem.text if title_elem is not None and title_elem.text else sec_id

            # Match section to known types
            section_type = self._classify_section(sec_id, title)

            if section_type:
                content = self._extract_section_text(sec)
                if content:
                    # Append if we already have content for this section type
                    if section_type in sections:
                        sections[section_type] += "\n\n" + content
                    else:
                        sections[section_type] = content

        return sections

    def _classify_section(self, sec_id: str, title: str) -> Optional[str]:
        """Classify a section based on its ID and title."""
        combined = f"{sec_id} {title}".lower()

        # Check patterns in priority order
        if self._section_patterns['hepatotoxicity'].search(combined):
            return 'hepatotoxicity'
        if self._section_patterns['mechanism'].search(combined):
            return 'mechanism'
        if self._section_patterns['outcome'].search(combined):
            return 'outcome'
        if self._section_patterns['product'].search(combined):
            return 'product'
        if self._section_patterns['bibliography'].search(combined):
            return 'bibliography'
        if self._section_patterns['overview'].search(combined):
            return 'overview'

        return None

    def _extract_section_text(self, section: etree._Element) -> str:
        """Extract cleaned text from a section element."""
        text_parts = []

        for elem in section.iter():
            # Skip certain elements
            if elem.tag in ('xref', 'ext-link', 'graphic'):
                continue

            if elem.text:
                text_parts.append(elem.text.strip())
            if elem.tail:
                text_parts.append(elem.tail.strip())

        text = " ".join(filter(None, text_parts))

        # Clean up
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text

    def _get_element_text(self, element: etree._Element, tag: str) -> Optional[str]:
        """Safely get text from a child element."""
        child = element.find(tag)
        if child is not None and child.text:
            return child.text.strip()
        return None
