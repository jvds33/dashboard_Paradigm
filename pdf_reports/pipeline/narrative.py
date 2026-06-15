"""AI-gegenereerde narratieve tekst per pagina via Azure OpenAI.

Gebruikt config.py uit de repo-root (Azure OpenAI credentials). Failure-mode:
returns None bij elke fout — de pipeline faalt nooit door narrative issues.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional


def _load_config():
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import config  # noqa: WPS433  # imported lazily on purpose

    return config


def generate(page_id: str, page_data: dict) -> Optional[str]:
    """Genereer een korte (max 3 zinnen) Nederlandse duiding voor deze pagina.

    Returns ``None`` wanneer Azure OpenAI niet bereikbaar is, geen credentials
    beschikbaar zijn, of als er ook maar iets fout gaat. De pipeline mag nooit
    crashen op narrative-issues.
    """
    try:
        config = _load_config()

        api_key = getattr(config, "AZURE_OPENAI_API_KEY", None)
        endpoint = getattr(config, "AZURE_OPENAI_ENDPOINT", None)
        deployment = getattr(config, "AZURE_OPENAI_DEPLOYMENT", None)
        api_version = getattr(config, "AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

        if not (api_key and endpoint and deployment):
            return None

        from openai import AzureOpenAI  # local import: openai is optional

        client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )

        prompt = (
            f"Schrijf in maximaal 3 korte zinnen in het Nederlands een neutrale, "
            f"zakelijke duiding voor de pagina '{page_id}' van een tevredenheidsrapport. "
            f"Gebruik alleen de volgende data en verzin geen cijfers:\n\n"
            f"{json.dumps(page_data, ensure_ascii=False)}"
        )

        resp = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=180,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return None
