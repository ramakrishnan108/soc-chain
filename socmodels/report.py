"""Write report.md and report.html (figures embedded) from the saved steps."""

import base64
import datetime

from .results import RESULTS, read_table

CSS = (
    "body{font-family:Arial,sans-serif;max-width:980px;margin:24px auto;line-height:1.45}"
    "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #999;padding:3px 8px}"
)


def byline(repo):
    today = datetime.date.today().isoformat()
    return "P Ramakrishnan · working report, %s · repository `%s`" % (today, repo)


def section(heading, step, figure, text):
    """Markdown for one step: heading, figure, table and a short text."""
    return [
        "## " + heading,
        "",
        "![%s](results/%s/%s.png)" % (figure, step, figure),
        "",
        read_table(step),
        "",
        text,
        "",
    ]


def write(lines):
    """Write report.md in the repository root and report.html next to it."""
    md = "\n".join(lines)
    root = RESULTS.parent
    (root / "report.md").write_text(md)
    try:
        import markdown

        body = markdown.markdown(md, extensions=["tables"])
    except ImportError:
        body = "<pre>" + md + "</pre>"
    # embed the figures so that the html file stands alone
    for png in RESULTS.glob("*/*.png"):
        src = 'src="results/%s/%s"' % (png.parent.name, png.name)
        if src in body:
            data = base64.b64encode(png.read_bytes()).decode()
            body = body.replace(src, 'src="data:image/png;base64,%s" style="max-width:100%%"' % data)
    html = '<html><head><meta charset="utf-8"><style>%s</style></head><body>%s</body></html>'
    (root / "report.html").write_text(html % (CSS, body))
    print("written: report.md, report.html")
