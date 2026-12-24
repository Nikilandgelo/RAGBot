import asyncio
import re
from pathlib import Path
import json

from httpx import AsyncClient
from bs4 import BeautifulSoup


class TextReplacer:
    CASE_SENSITIVE_TERMS = {"stark", "bran", "snow"}

    def __init__(self, replacements: dict[str, str]) -> None:
        self.replacements = {
            key.lower(): value
            for key, value in replacements.items()
        }
        self.pattern = re.compile(
            r"\b"
            + f"(?:{'|'.join(re.escape(key) for key in sorted(self.replacements, key=len, reverse=True))})"
            + r"\b",
            flags=re.IGNORECASE
        )

    def _replace_match(self, match: re.Match[str]) -> str:
        original = match.group()
        key = original.lower()

        if key in self.CASE_SENSITIVE_TERMS and original.islower():
            return original

        return self.replacements[key]

    def replace(self, text: str) -> str:
        return self.pattern.sub(
            string=text,
            repl=self._replace_match,
        )


def extract_text(html_text: str, replacer: TextReplacer) -> str:
    soup = BeautifulSoup(markup=html_text, features="html.parser")
    for noisy_elements in soup.select(
            ".portable-infobox, .thumb, figure, table, .mw-editsection, .reference, sup"
    ):
        noisy_elements.decompose()

    paragraphs = []
    for paragraph in soup.find_all("p"):
        text = paragraph.get_text()
        text = text.replace("\u200b", "").replace("’", "'")
        text = " ".join(text.split())
        if text:
            paragraphs.append(text)

    return replacer.replace("\n\n".join(paragraphs))


async def main(http_client: AsyncClient, file_replacements: dict[str, dict]):
    main_replacements: dict[str, str] = file_replacements.get("main", {})
    additional_replacements: dict[str, str] = file_replacements.get("additional", {})
    replacer = TextReplacer(replacements=main_replacements | additional_replacements)

    for name_before, name_after in main_replacements.items():
        response = await http_client.get(
            url="/api.php",
            params={
                "action": "parse",
                "page": name_before,
                "redirects": 1,
                "prop": "text",
                "disableeditsection": 1,
                "disabletoc": 1,

                "format": "json",
                "formatversion": 2
            }
        )
        html_text = response.json().get("parse", {}).get("text", "")
        with open(
                file=(Path.cwd() / "knowledge_base" / "texts" / f"{name_after}.md"),
                mode="w"
        ) as file:
            new_text: str = extract_text(html_text=html_text, replacer=replacer)
            file.write(new_text)


if __name__ == "__main__":
    client = AsyncClient(
        base_url="https://gameofthrones.fandom.com",
        timeout=30
    )
    file_replacements = {}

    for path in (Path.cwd() / "knowledge_base").iterdir():
        if not path.name == "terms_map.json":
            continue

        with path.open() as file:
            file_replacements = json.load(file)

    asyncio.run(main(http_client=client, file_replacements=file_replacements))
