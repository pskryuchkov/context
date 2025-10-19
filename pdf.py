from pymupdf import open as open_pdf
import glob
import string

DOCS_DIR = "docs/*.pdf"


def parse_pdf(fn, min_len=100):
    doc = open_pdf(fn)
    blocks = [page.get_text("blocks") for page in doc]
    for block in blocks:
        for sub_block in block:
            text = sub_block[4].strip()
            text = "".join(char for char in text if char in string.printable)
            if len(text) >= min_len:
                yield text


def parse_docs(dir):
    text = []
    for fn in glob.glob(dir):
        text += parse_pdf(fn)
    return text


if __name__ == "__main__":
    for x in parse_docs(DOCS_DIR):
        print(x)
