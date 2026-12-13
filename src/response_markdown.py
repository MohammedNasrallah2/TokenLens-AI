"""Render generated Markdown without raw HTML or external resource embeds."""

from markdown_it import MarkdownIt


_MARKDOWN = MarkdownIt("commonmark", {"html": False}).disable(
    ["image", "link", "autolink"]
)


def render_response(text):
    return _MARKDOWN.render(text)
