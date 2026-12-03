"""Package the Good Run demo for opening directly in a browser."""

import argparse
import base64
import re
from pathlib import Path

DEMO = Path(__file__).resolve().parent


def build(output: Path, rounds: Path) -> None:
    # Each module stays isolated and the application uses exactly the same CSV
    # parser as the hosted version. Base64 keeps the CSV out of HTML parsing.
    data_module = (DEMO / "data.js").read_bytes()
    data_url = "data:text/javascript;base64," + base64.b64encode(data_module).decode("ascii")
    app = (DEMO / "app.js").read_text(encoding="utf-8")
    module_ref = "'./data.js'"
    if app.count(module_ref) != 1:
        raise ValueError("Expected one data.js import in app.js")
    app = app.replace(module_ref, repr(data_url))
    csv64 = base64.b64encode(rounds.read_bytes()).decode("ascii")
    init = f'globalThis.embeddedRoundsCSV = new TextDecoder().decode(Uint8Array.from(atob("{csv64}"), c => c.charCodeAt(0)));'
    html = (DEMO / "index.html").read_text(encoding="utf-8")
    css = (DEMO / "styles.css").read_text(encoding="utf-8")

    # Keep locally hosted matchup stills and chart art available in a standalone export.
    def asset_data_url(filename: str) -> str:
        image = (DEMO / "assets" / filename).read_bytes()
        encoded = base64.b64encode(image).decode("ascii")
        return f"data:image/webp;base64,{encoded}"

    def inline_css_asset(match: re.Match[str]) -> str:
        return f'url("{asset_data_url(match[1])}")'

    css = re.sub(r'url\("\./assets/([\w-]+\.webp)"\)', inline_css_asset, css)
    app = re.sub(
        r"'\./assets/([\w-]+\.webp)'",
        lambda match: repr(asset_data_url(match[1])),
        app,
    )
    assets = {
        '<link rel="stylesheet" href="./styles.css">': f'<style>{css}</style>',
        '<script type="module" src="./app.js"></script>': f'<script type="module">{init}\n{app}</script>',
    }
    for tag, replacement in assets.items():
        if html.count(tag) != 1:
            raise ValueError(f"Expected one asset reference in index.html: {tag}")
        html = html.replace(tag, replacement)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=Path, default=DEMO / "goodrun.csv")
    parser.add_argument("--output", type=Path, default=DEMO / "build" / "goodrun.html")
    args = parser.parse_args()
    build(args.output, args.rounds)
