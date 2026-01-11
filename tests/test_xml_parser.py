"""Tests for XML parser."""

import pytest
from pathlib import Path

from src.parsers.xml_parser import LiverToxParser, ParsedDocument


class TestLiverToxParser:
    """Tests for the LiverTox XML parser."""

    @pytest.fixture
    def parser(self):
        """Create parser instance."""
        return LiverToxParser()

    @pytest.fixture
    def sample_xml_dir(self):
        """Get path to sample XML directory."""
        return Path(__file__).parent.parent / "livertox"

    def test_parser_initialization(self, parser):
        """Test parser initializes correctly."""
        assert parser is not None
        assert parser._section_patterns is not None

    def test_parse_single_file(self, parser, sample_xml_dir):
        """Test parsing a single XML file."""
        acetaminophen_path = sample_xml_dir / "Acetaminophen.xml"
        if not acetaminophen_path.exists():
            pytest.skip("Sample XML file not found")

        doc = parser.parse_file(acetaminophen_path)

        assert doc.drug_name == "Acetaminophen"
        assert doc.file_path == str(acetaminophen_path)
        assert doc.full_text is not None
        assert len(doc.full_text) > 0

    def test_parse_extracts_hepatotoxicity(self, parser, sample_xml_dir):
        """Test that hepatotoxicity section is extracted."""
        acetaminophen_path = sample_xml_dir / "Acetaminophen.xml"
        if not acetaminophen_path.exists():
            pytest.skip("Sample XML file not found")

        doc = parser.parse_file(acetaminophen_path)

        # Acetaminophen should have hepatotoxicity section
        assert doc.hepatotoxicity is not None
        assert "Likelihood score" in doc.hepatotoxicity or "likelihood" in doc.hepatotoxicity.lower()

    def test_parse_directory(self, parser, sample_xml_dir):
        """Test parsing entire directory."""
        if not sample_xml_dir.exists():
            pytest.skip("Sample XML directory not found")

        documents = parser.parse_directory(sample_xml_dir)

        assert len(documents) > 0
        assert all(isinstance(d, ParsedDocument) for d in documents)

    def test_file_not_found(self, parser):
        """Test handling of missing file."""
        with pytest.raises(FileNotFoundError):
            parser.parse_file("/nonexistent/file.xml")

    def test_get_extraction_context(self, parser, sample_xml_dir):
        """Test context extraction for LLM."""
        acetaminophen_path = sample_xml_dir / "Acetaminophen.xml"
        if not acetaminophen_path.exists():
            pytest.skip("Sample XML file not found")

        doc = parser.parse_file(acetaminophen_path)
        context = doc.get_extraction_context(max_chars=10000)

        assert len(context) <= 10000 + 20  # Allow for truncation message
        assert "Hepatotoxicity" in context or "hepatotoxicity" in context.lower()


class TestParsedDocument:
    """Tests for ParsedDocument dataclass."""

    def test_document_creation(self):
        """Test creating a parsed document."""
        doc = ParsedDocument(
            drug_name="TestDrug",
            file_path="/test/path.xml",
            overview="Test overview",
            hepatotoxicity="Test hepatotoxicity",
            full_text="Full text content",
        )

        assert doc.drug_name == "TestDrug"
        assert doc.overview == "Test overview"

    def test_get_extraction_context_priority(self):
        """Test that hepatotoxicity section has priority in context."""
        doc = ParsedDocument(
            drug_name="TestDrug",
            file_path="/test/path.xml",
            hepatotoxicity="Important hepatotoxicity info",
            overview="General overview",
            full_text="All text",
        )

        context = doc.get_extraction_context()

        # Hepatotoxicity should come first
        hepato_pos = context.find("Hepatotoxicity")
        overview_pos = context.find("Overview")

        assert hepato_pos < overview_pos

    def test_context_truncation(self):
        """Test that context is truncated at max length."""
        doc = ParsedDocument(
            drug_name="TestDrug",
            file_path="/test/path.xml",
            overview="A" * 100000,  # Very long text
            full_text="A" * 100000,
        )

        context = doc.get_extraction_context(max_chars=1000)

        assert len(context) <= 1020  # Allow for truncation message
