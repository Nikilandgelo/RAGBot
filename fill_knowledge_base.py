from httpx import AsyncClient
import re
from pathlib import Path
import json
import asyncio
from bs4 import BeautifulSoup


class TextReplacer:
    def __init__(self, replacements: dict[str, str]) -> None:
        self._replacements = replacements.copy()
        print(f"{self._replacements=}")
        self._pattern = re.compile(
            r"\b(?:"
            + "|".join(re.escape(key) for key in sorted(replacements, key=len, reverse=True))
            + r")\b"
        )

    def replace(self, text: str) -> str:
        text = text.replace("\n", "")
        text = text.replace("[]", "")
        text = text.replace("\xa0", "")
        return self._pattern.sub(
            repl=lambda match: self._replacements[match.group()],
            string=text,
        )


async def main(http_client: AsyncClient, file_replacements: dict[str, dict]):
    main_replacements: dict = file_replacements.get("main", {})
    additional_replacements: dict = file_replacements.get("additional", {})

    replacer = TextReplacer(replacements=main_replacements | additional_replacements)
    for name_before, name_after in main_replacements.items():
        response = await client.get(
            url="/api.php",
            params={
                "action": "parse",
                "format": "json",
                "page": name_before,
                "redirects": 1,
                "prop": "text",
                "formatversion": 2
            }
        )
        html_text = response.json().get("parse", {}).get("text", "")
        soup = BeautifulSoup(markup=html_text, features="html.parser")
        replaced_text = replacer.replace(text=soup.get_text())
        with open(
                file=(Path.cwd() / "knowledge_base" / "texts" / f"{name_after}.txt"),
                mode="w+"
        ) as file:
            file.write(replaced_text)


if __name__ == "__main__":
    client = AsyncClient(
        base_url="https://gameofthrones.fandom.com",
        timeout=30
    )
    file_replacements = {}

    for path in (Path.cwd() / "knowledge_base").iterdir():
        if path.suffix == ".json":
            with path.open() as file:
                file_replacements = json.load(file)

    asyncio.run(main(http_client=client, file_replacements=file_replacements))
