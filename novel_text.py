"""TXT 和 EPUB 语料的文件发现、正文提取及大小统计。"""
import posixpath
import re
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile
from zlib import error as DecompressionError


NOVEL_EXTENSIONS = {".txt", ".epub"}
_BLOCK_TAGS = set("address article aside blockquote br div dl dt dd figcaption figure "
                  "footer h1 h2 h3 h4 h5 h6 header hr li main ol p pre section tr ul".split())
_SKIP_TAGS = {"nav", "script", "style", "svg", "template", "rt", "rp"}
_SPACES = re.compile(r"[ \t\r\n\f]+")
_TXT_SPACES = re.compile(r"\s+")
_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f\U00030000-\U000323af"
_CHINESE_SPACES = re.compile(
    rf"(?<=[{_HAN}]) (?=[{_HAN}，。！？、；：）】》”’」』])"
    rf"|(?<=[（【《“‘「『，、；：]) (?=[{_HAN}])"
)
_WRAP_BOUNDARY = re.compile(rf"[{_HAN}，、][{_HAN}，、。！？；：）】》”’」』]")
_CHAPTER_LINE = re.compile(
    r"第[0-9０-９〇零一二两三四五六七八九十百千万 ]+[章节回卷部篇].*"
    r"|(?:序章|序言|楔子|尾声|后记|番外)(?:[ ：:].*)?"
)


class EpubError(ValueError):
    """无法从 EPUB 中读取正文。"""


def novel_files(data_dir):
    directory = Path(data_dir)
    if not directory.is_dir():
        return []
    return [p for p in directory.iterdir() if p.suffix.lower() in NOVEL_EXTENSIONS and p.is_file()]


class _ChapterText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.in_body = False
        self.in_pre = False
        self.skipped = None
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.rsplit(":", 1)[-1]
        if self.skipped:
            if tag == self.skipped:
                self.skip_depth += 1
        elif tag == "body":
            self.in_body = True
        elif self.in_body:
            if tag in _SKIP_TAGS:
                self.skipped = tag
                self.skip_depth = 1
            elif tag in _BLOCK_TAGS:
                self.parts.append("\n")
                if tag == "pre":
                    self.in_pre = True

    def handle_endtag(self, tag):
        tag = tag.rsplit(":", 1)[-1]
        if self.skipped:
            if tag == self.skipped:
                self.skip_depth -= 1
                if not self.skip_depth:
                    self.skipped = None
        elif tag == "body":
            self.in_body = False
        elif self.in_body and tag in _BLOCK_TAGS:
            self.parts.append("\n")
            if tag == "pre":
                self.in_pre = False

    def handle_data(self, data):
        if self.in_body and not self.skipped:
            self.parts.append(data if self.in_pre else _SPACES.sub(" ", data))

    def text(self):
        return "\n".join(line.strip() for line in "".join(self.parts).splitlines() if line.strip())


def _member_path(base, href):
    url = urlsplit(href)
    path = unquote(url.path)
    if url.scheme or url.netloc or not path or path.startswith("/"):
        raise EpubError(f"无效的 EPUB 内容路径：{href}")
    path = posixpath.normpath(posixpath.join(base, path))
    if path == ".." or path.startswith("../"):
        raise EpubError(f"无效的 EPUB 内容路径：{href}")
    return path


def _read_chapters(book):
    container = ET.fromstring(book.read("META-INF/container.xml"))
    rootfile = container.find("./{*}rootfiles/{*}rootfile")
    if rootfile is None:
        raise EpubError("缺少 EPUB 书籍索引")
    opf_path = _member_path("", rootfile.attrib["full-path"])
    package = ET.fromstring(book.read(opf_path))
    base = posixpath.dirname(opf_path)
    manifest = {item.attrib["id"]: item for item in package.findall("./{*}manifest/{*}item")}
    toc_paths = {_member_path(base, ref.attrib["href"])
                 for ref in package.findall("./{*}guide/{*}reference") if ref.get("type") == "toc"}
    for entry in package.findall("./{*}spine/{*}itemref"):
        if entry.get("linear") == "no":
            continue
        item = manifest[entry.attrib["idref"]]
        if item.get("media-type") not in {"application/xhtml+xml", "text/html"}:
            continue
        if "nav" in item.get("properties", "").split():
            continue
        path = _member_path(base, item.attrib["href"])
        if path in toc_paths:
            continue
        content = book.read(path)
        if content.startswith((b"\xff\xfe", b"\xfe\xff")):
            encoding = "utf-16"
        elif content.startswith(b"<\x00"):
            encoding = "utf-16-le"
        elif content.startswith(b"\x00<"):
            encoding = "utf-16-be"
        else:
            encoding = "utf-8-sig"
        chapter = _ChapterText()
        chapter.feed(content.decode(encoding))
        chapter.close()
        if text := chapter.text():
            yield text


def read_epub(source):
    """从 EPUB 路径或二进制文件流读取正文，按书内阅读顺序合并章节。"""
    try:
        with ZipFile(source) as book:
            text = "\n\n".join(_read_chapters(book))
    except EpubError:
        raise
    except (BadZipFile, DecompressionError, ET.ParseError, KeyError, OSError,
            RuntimeError, ValueError) as exc:
        raise EpubError(f"无法读取 EPUB，请检查文件是否完整且可读取（{exc}）") from exc
    if not text:
        raise EpubError("EPUB 中没有可提取的正文")
    return text


def clean_txt(text):
    """清理中文小说的行内空白和疑似硬换行，保留段落边界。"""
    parts = []
    previous_line = ""
    previous_heading = False
    for raw_line in text.removeprefix("\ufeff").splitlines():
        content = raw_line.lstrip()
        if not content:
            if previous_line:
                parts.append("\n")
                previous_line = ""
            continue

        indent = raw_line[:len(raw_line) - len(content)]
        if indent == " ":
            indent = ""
        content = _TXT_SPACES.sub(" ", content.rstrip())
        heading = _CHAPTER_LINE.fullmatch(content) is not None
        line = content if heading else _CHINESE_SPACES.sub("", content)

        # 空行、缩进和章节标题是段落边界。其余只接回中文句中可能的硬折行。
        wrapped = (previous_line and not indent
                   and not previous_heading and not heading
                   and _WRAP_BOUNDARY.fullmatch(previous_line[-1] + line[0]))
        if parts and not wrapped:
            parts.append("\n")
        parts.append(indent + line)
        previous_line = line
        previous_heading = heading

    if parts and parts[-1] == "\n":
        parts.pop()
    return "".join(parts)


def read_novel(path, *, encoding="utf-8", errors="ignore"):
    if path.suffix.lower() == ".epub":
        try:
            return read_epub(path)
        except EpubError as exc:
            raise EpubError(f"{path}：{exc}") from exc
    return clean_txt(path.read_text(encoding=encoding, errors=errors))


@lru_cache(maxsize=512)
def _epub_text_size(path, mtime_ns, file_size):
    # 用修改时间和文件大小区分版本，面板轮询时复用统计结果。
    try:
        return len(read_epub(path).encode("utf-8"))
    except EpubError:
        return 0  # 手动放入的无效 EPUB 仍显示在文件列表，处理时会报告原因。


def corpus_size(path):
    stat = path.stat()
    if path.suffix.lower() == ".epub":
        return _epub_text_size(path, stat.st_mtime_ns, stat.st_size)
    return stat.st_size
